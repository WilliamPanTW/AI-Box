import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
sys.stdout.reconfigure(encoding="utf-8")

import queue
import threading

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly
from silero_vad import load_silero_vad, VADIterator
from transformers import MarianMTModel, MarianTokenizer
from kokoro import KPipeline
from huggingface_hub import hf_hub_download

# --- microphone capture ---
DEVICE_ID = 17
DEVICE_SAMPLE_RATE = 48000
VAD_SAMPLE_RATE = 16000
BLOCK_SIZE = 1536  # 32ms at 48kHz -> 512 samples at 16kHz
TTS_SAMPLE_RATE = 24000

# --- voice activity detection ---
vad_model = load_silero_vad()
vad_iterator = VADIterator(vad_model, sampling_rate=VAD_SAMPLE_RATE)

# --- text to speech, one Kokoro pipeline per output language ---
# must load before WhisperModel: faster-whisper's ctranslate2 backend loads a
# bundled cuDNN that conflicts with torch's, crashing Kokoro's RNN init if it
# loads second (Error code 127 / cudnnGetLibConfig). Kokoro/Marian (both plain
# torch) first, ctranslate2 last avoids the conflict.
EN_VOICE = "am_eric"
en_pipeline = KPipeline(lang_code="a")

ZH_REPO = "hexgrad/Kokoro-82M-v1.1-zh"
ZH_VOICE = "zf_003"
zh_pipeline = KPipeline(lang_code="z", repo_id=ZH_REPO)
zh_voice_path = hf_hub_download(ZH_REPO, f"voices/{ZH_VOICE}.pt")

# --- translation, one MarianMT model per direction ---
en_zh_tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
en_zh_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-zh").to("cuda")

zh_en_tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-zh-en")
zh_en_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-zh-en").to("cuda")

# --- speech to text (multilingual, needed to detect en vs zh) ---
# imported here, not at the top: importing ctranslate2 (faster-whisper's backend)
# before torch has initialized cuDNN loads a conflicting bundled cuDNN and
# crashes Kokoro's RNN init later (Error code 127 / cudnnGetLibConfig).
from faster_whisper import WhisperModel

whisper_model = WhisperModel("medium", device="cuda", compute_type="int8")

speech_buffer = []
utterance_queue = queue.Queue()


def translate(text, source_lang):
    if source_lang == "en":
        tagged = [">>cmn_Hant<< " + text]
        batch = en_zh_tokenizer(tagged, return_tensors="pt", padding=True)
        batch = {k: v.to("cuda") for k, v in batch.items()}
        generated = en_zh_model.generate(**batch, max_new_tokens=256)
        return en_zh_tokenizer.batch_decode(generated, skip_special_tokens=True)[0]

    batch = zh_en_tokenizer([text], return_tensors="pt", padding=True)
    batch = {k: v.to("cuda") for k, v in batch.items()}
    generated = zh_en_model.generate(**batch, max_new_tokens=256)
    return zh_en_tokenizer.batch_decode(generated, skip_special_tokens=True)[0]


def speak(text, source_lang):
    # output voice is the opposite language from what was spoken
    if source_lang == "en":
        pipeline, voice = zh_pipeline, zh_voice_path
    else:
        pipeline, voice = en_pipeline, EN_VOICE

    chunks = [audio for _, _, audio in pipeline(text, voice=voice, speed=1, split_pattern=r"\n+")]
    if not chunks:
        return
    audio = np.concatenate(chunks)
    sd.play(audio, TTS_SAMPLE_RATE)
    sd.wait()


def process_utterance(audio):
    segments, info = whisper_model.transcribe(audio, beam_size=5)
    text = "".join(seg.text for seg in segments).strip()
    if not text:
        return

    lang = info.language
    if lang not in ("en", "zh"):
        print(f"[skip] unsupported language '{lang}' ({info.language_probability:.2f}): {text}")
        return

    print(f"[{lang}] {text}")
    translated = translate(text, lang)
    target_lang = "zh" if lang == "en" else "en"
    print(f"[{target_lang}] {translated}")

    speak(translated, lang)


def transcribe_worker():
    # runs on its own thread so whisper/translate/tts latency never blocks the mic callback
    while True:
        audio = utterance_queue.get()
        if audio is None:
            break
        process_utterance(audio)


def callback(indata, frames, time, status):
    audio_16k = resample_poly(indata[:, 0], VAD_SAMPLE_RATE, DEVICE_SAMPLE_RATE).astype(np.float32)

    was_speaking = vad_iterator.triggered
    event = vad_iterator(audio_16k, return_seconds=True)

    if event and "start" in event:
        print("speaking")
        speech_buffer.clear()
        speech_buffer.append(audio_16k)
    elif was_speaking:
        speech_buffer.append(audio_16k)

    if event and "end" in event:
        utterance = np.concatenate(speech_buffer)
        speech_buffer.clear()
        utterance_queue.put(utterance)


worker = threading.Thread(target=transcribe_worker, daemon=True)
worker.start()

with sd.InputStream(
    device=DEVICE_ID,
    channels=1,
    samplerate=DEVICE_SAMPLE_RATE,
    dtype="float32",
    blocksize=BLOCK_SIZE,
    callback=callback,
):
    print("Listening... press Ctrl+C to stop.")
    try:
        while True:
            sd.sleep(100)
    except KeyboardInterrupt:
        pass

utterance_queue.put(None)
worker.join()
