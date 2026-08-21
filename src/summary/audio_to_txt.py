import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
sys.stdout.reconfigure(encoding="utf-8")

import queue
import threading
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sounddevice as sd
from scipy.signal import resample_poly
from silero_vad import load_silero_vad, VADIterator
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, WhisperFeatureExtractor
from kokoro import KPipeline
from huggingface_hub import hf_hub_download

DEVICE_ID = 1
DEVICE_SAMPLE_RATE = 48000
VAD_SAMPLE_RATE = 16000
BLOCK_SIZE = 1536  # 32ms at 48kHz -> 512 samples at 16kHz
TTS_SAMPLE_RATE = 24000

# Smart Turn: decides whether a VAD-detected pause is the real end of the
# utterance or just a mid-sentence/filler-word pause. See D:/AI-Box/turn/.
SMART_TURN_REPO_ID = "pipecat-ai/smart-turn-v3"
SMART_TURN_ONNX_FILENAME = "smart-turn-v3.2-cpu.onnx"
SMART_TURN_CHUNK_SECONDS = 8

# NLLB-200 (distilled 600M): a single multilingual model replaces the two
# Helsinki-NLP MarianMT models, with noticeably better en<->zh accuracy.
TRANSLATE_MODEL_ID = "facebook/nllb-200-distilled-600M"
NLLB_LANG_CODE = {"en": "eng_Latn", "zh": "zho_Hant"}

# Every Whisper transcript gets appended here, one utterance per line.
TRANSCRIPT_PATH = Path(__file__).parent / "transcript.txt"


def build_smart_turn_session(onnx_path):
    so = ort.SessionOptions()
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(onnx_path, sess_options=so)


def truncate_or_pad(audio_array, n_seconds=SMART_TURN_CHUNK_SECONDS, sample_rate=VAD_SAMPLE_RATE):
    """Keep the last n_seconds; left-pad with zeros if shorter."""
    max_samples = n_seconds * sample_rate
    if len(audio_array) > max_samples:
        return audio_array[-max_samples:]
    if len(audio_array) < max_samples:
        return np.pad(audio_array, (max_samples - len(audio_array), 0))
    return audio_array


def is_turn_complete(feature_extractor, session, audio_array):
    """True if Smart Turn thinks this is the real end of the utterance,
    False if it looks like a mid-sentence/filler-word pause."""
    windowed = truncate_or_pad(audio_array)
    inputs = feature_extractor(
        windowed,
        sampling_rate=VAD_SAMPLE_RATE,
        return_tensors="np",
        padding="max_length",
        max_length=SMART_TURN_CHUNK_SECONDS * VAD_SAMPLE_RATE,
        truncation=True,
        do_normalize=True,
    )
    input_features = inputs.input_features.squeeze(0).astype(np.float32)
    input_features = np.expand_dims(input_features, axis=0)

    probability = session.run(None, {"input_features": input_features})[0][0].item()
    print(f"[DEBUG smart_turn] probability={probability:.4f} buffered={len(audio_array) / VAD_SAMPLE_RATE:.2f}s")
    return probability > 0.5


def append_transcript(original, translated):
    """Append one dialogue turn (original + translation) to TRANSCRIPT_PATH."""
    with open(TRANSCRIPT_PATH, "a", encoding="utf-8") as f:
        f.write(f"[original] {original}\n")
        f.write(f"[Translate] {translated}\n")
        f.write("\n")


def audio_worker(stop_event=None):
    """Mic capture -> Silero VAD -> Whisper (en/zh) -> NLLB-200 -> Kokoro TTS,
    same pipeline as better_translate_gui.py but console-only (no Tkinter):
    every dialogue turn (original + translation) is appended to TRANSCRIPT_PATH
    as it's produced. Runs until stop_event is set (or forever if omitted)."""
    vad_model = load_silero_vad()
    vad_iterator = VADIterator(
        vad_model,
        sampling_rate=VAD_SAMPLE_RATE,
        min_silence_duration_ms=800,    # continuous silence time to end
        speech_pad_ms=500               # prevent cutting off
    )

    smart_turn_onnx_path = hf_hub_download(repo_id=SMART_TURN_REPO_ID, filename=SMART_TURN_ONNX_FILENAME)
    smart_turn_feature_extractor = WhisperFeatureExtractor(chunk_length=SMART_TURN_CHUNK_SECONDS)
    smart_turn_session = build_smart_turn_session(smart_turn_onnx_path)

    # Kokoro/NLLB (both plain torch) must load before WhisperModel:
    # faster-whisper's ctranslate2 backend loads a bundled cuDNN that conflicts
    # with torch's, crashing Kokoro's RNN init if it loads second (Error code
    # 127 / cudnnGetLibConfig).
    EN_VOICE = "am_eric"
    en_pipeline = KPipeline(lang_code="a")

    ZH_REPO = "hexgrad/Kokoro-82M-v1.1-zh"
    ZH_VOICE = "zf_003"
    zh_pipeline = KPipeline(lang_code="z", repo_id=ZH_REPO)
    zh_voice_path = hf_hub_download(ZH_REPO, f"voices/{ZH_VOICE}.pt")

    translate_tokenizer = AutoTokenizer.from_pretrained(TRANSLATE_MODEL_ID)
    translate_model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATE_MODEL_ID).to("cuda")

    # imported here, not at the top: importing ctranslate2 (faster-whisper's
    # backend) before torch has initialized cuDNN loads a conflicting bundled
    # cuDNN and crashes Kokoro's RNN init later (Error code 127 / cudnnGetLibConfig).
    from faster_whisper import WhisperModel

    whisper_model = WhisperModel("medium", device="cuda", compute_type="int8")

    speech_buffer = []
    utterance_queue = queue.Queue()

    def translate(text, source_lang):
        target_lang = "zh" if source_lang == "en" else "en"
        print(f"[DEBUG translate] in  ({source_lang}): {text!r}")

        translate_tokenizer.src_lang = NLLB_LANG_CODE[source_lang]
        batch = translate_tokenizer([text], return_tensors="pt", padding=True)
        batch = {k: v.to("cuda") for k, v in batch.items()}
        forced_bos_token_id = translate_tokenizer.convert_tokens_to_ids(NLLB_LANG_CODE[target_lang])
        generated = translate_model.generate(
            **batch, forced_bos_token_id=forced_bos_token_id, max_new_tokens=256, num_beams=5
        )
        result = translate_tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        print(f"[DEBUG translate] out ({target_lang}): {result!r}")
        return result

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
        segments = list(segments)
        print(f"[DEBUG whisper] segments: {[s.text for s in segments]!r}")
        text = "".join(seg.text for seg in segments).strip()
        if not text:
            return

        lang = info.language
        if lang not in ("en", "zh"):
            return

        print(f"[TRANSCRIPT] ({lang}) {text}")

        translated = translate(text, lang)
        print(f"[TRANSLATION] {translated}")

        append_transcript(text, translated)

        speak(translated, lang)

    def transcribe_worker():
        # runs on its own thread so whisper/translate/tts latency never blocks the mic callback
        while True:
            audio = utterance_queue.get()
            if audio is None:
                break
            process_utterance(audio)

    # True while Smart Turn has ruled a VAD pause "incomplete" (e.g. a filler
    # word or mid-sentence hesitation) - the next speech burst continues the
    # same buffered utterance instead of starting a fresh one.
    awaiting_continuation = False

    def callback(indata, frames, time, status):
        nonlocal awaiting_continuation

        audio_16k = resample_poly(indata[:, 0], VAD_SAMPLE_RATE, DEVICE_SAMPLE_RATE).astype(np.float32)

        was_speaking = vad_iterator.triggered
        event = vad_iterator(audio_16k, return_seconds=True)

        if event and "start" in event:
            print("[STATUS] Speaking")
            if not awaiting_continuation:
                speech_buffer.clear()
            speech_buffer.append(audio_16k)
        elif was_speaking:
            speech_buffer.append(audio_16k)

        if event and "end" in event:
            utterance = np.concatenate(speech_buffer) if speech_buffer else np.zeros(0, dtype=np.float32)

            if is_turn_complete(smart_turn_feature_extractor, smart_turn_session, utterance):
                print("[STATUS] Silence")
                speech_buffer.clear()
                awaiting_continuation = False
                utterance_queue.put(utterance)
            else:
                print("[STATUS] Pause")
                awaiting_continuation = True

    threading.Thread(target=transcribe_worker, daemon=True).start()

    with sd.InputStream(
        device=DEVICE_ID,
        channels=1,
        samplerate=DEVICE_SAMPLE_RATE,
        dtype="float32",
        blocksize=BLOCK_SIZE,
        callback=callback,
    ):
        while stop_event is None or not stop_event.is_set():
            sd.sleep(100)


if __name__ == "__main__":
    print(f"Appending transcript to: {TRANSCRIPT_PATH}")
    audio_worker()
