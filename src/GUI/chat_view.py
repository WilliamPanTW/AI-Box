import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# All models (Kokoro, MarianMT, Whisper) are already in the local HF cache.
# Without this, huggingface_hub/transformers still try a network HEAD request
# per file to check for updates, and hang through retries when there's no
# internet route to huggingface.co. Offline mode skips straight to cache.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
sys.stdout.reconfigure(encoding="utf-8")

import itertools
import queue
import threading

import numpy as np
import onnxruntime as ort
import pythoncom
import sounddevice as sd
import customtkinter as ctk
from scipy.signal import resample_poly
from silero_vad import load_silero_vad, VADIterator
from transformers import MarianMTModel, MarianTokenizer, WhisperFeatureExtractor
from kokoro import KPipeline
from huggingface_hub import hf_hub_download

DEVICE_ID = 17
DEVICE_SAMPLE_RATE = 48000
VAD_SAMPLE_RATE = 16000
BLOCK_SIZE = 1536  # 32ms at 48kHz -> 512 samples at 16kHz
TTS_SAMPLE_RATE = 24000

# Smart Turn: decides whether a VAD-detected pause is the real end of the
# utterance or just a mid-sentence/filler-word pause. See D:/AI-Box/turn/.
SMART_TURN_REPO_ID = "pipecat-ai/smart-turn-v3"
SMART_TURN_ONNX_FILENAME = "smart-turn-v3.2-cpu.onnx"
SMART_TURN_CHUNK_SECONDS = 8

TYPE_INTERVAL_MS = 15  # per-character delay for the left-to-right typing reveal
POLL_INTERVAL_MS = 50  # how often the GUI checks for new pipeline events

CARD_COLOR = "#2b2b2f"
CARD_BORDER_COLOR = "#55555c"
ORIGINAL_COLOR = "#f5f5f5"
TRANSLATED_COLOR = "#9a9a9a"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class PipelineEvent:
    __slots__ = ("kind", "utterance_id", "lang", "text")

    def __init__(self, kind, utterance_id=None, lang=None, text=None):
        self.kind = kind
        self.utterance_id = utterance_id
        self.lang = lang
        self.text = text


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


def audio_worker(event_queue):
    """Mic capture -> Silero VAD -> Whisper (en/zh) -> MarianMT -> Kokoro TTS,
    same pipeline as industry_tape.py, pushing events into a queue for the GUI
    thread instead of printing/blocking on speak()."""
    # CTk's window init leaves COM in STA mode on the main thread; WASAPI stream
    # activation from this thread needs its own (multithreaded) apartment or it
    # fails with PaErrorCode -9999 as soon as the Tk window exists.
    pythoncom.CoInitializeEx(pythoncom.COINIT_MULTITHREADED)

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

    # Kokoro/Marian (both plain torch) must load before WhisperModel:
    # faster-whisper's ctranslate2 backend loads a bundled cuDNN that conflicts
    # with torch's, crashing Kokoro's RNN init if it loads second (Error code
    # 127 / cudnnGetLibConfig).
    EN_VOICE = "am_eric"
    en_pipeline = KPipeline(lang_code="a")

    ZH_REPO = "hexgrad/Kokoro-82M-v1.1-zh"
    ZH_VOICE = "zf_003"
    zh_pipeline = KPipeline(lang_code="z", repo_id=ZH_REPO)
    zh_voice_path = hf_hub_download(ZH_REPO, f"voices/{ZH_VOICE}.pt")

    en_zh_tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
    en_zh_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-zh").to("cuda")

    zh_en_tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-zh-en")
    zh_en_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-zh-en").to("cuda")

    # imported here, not at the top: importing ctranslate2 (faster-whisper's
    # backend) before torch has initialized cuDNN loads a conflicting bundled
    # cuDNN and crashes Kokoro's RNN init later (Error code 127 / cudnnGetLibConfig).
    from faster_whisper import WhisperModel

    whisper_model = WhisperModel("medium", device="cuda", compute_type="int8")

    speech_buffer = []
    utterance_queue = queue.Queue()
    utterance_ids = itertools.count(1)

    def translate(text, source_lang):
        print(f"[DEBUG translate] in  ({source_lang}): {text!r}")
        if source_lang == "en":
            tagged = [">>cmn_Hant<< " + text]
            batch = en_zh_tokenizer(tagged, return_tensors="pt", padding=True)
            batch = {k: v.to("cuda") for k, v in batch.items()}
            generated = en_zh_model.generate(**batch, max_new_tokens=256)
            result = en_zh_tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
            print(f"[DEBUG translate] out (zh): {result!r}")
            return result

        batch = zh_en_tokenizer([text], return_tensors="pt", padding=True)
        batch = {k: v.to("cuda") for k, v in batch.items()}
        generated = zh_en_model.generate(**batch, max_new_tokens=256)
        result = zh_en_tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        print(f"[DEBUG translate] out (en): {result!r}")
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

        utterance_id = next(utterance_ids)
        event_queue.put(PipelineEvent("transcript", utterance_id, lang, text))

        translated = translate(text, lang)
        target_lang = "zh" if lang == "en" else "en"
        event_queue.put(PipelineEvent("translation", utterance_id, target_lang, translated))

        event_queue.put(PipelineEvent("tts_start", utterance_id))
        speak(translated, lang)
        event_queue.put(PipelineEvent("tts_end", utterance_id))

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
            event_queue.put(PipelineEvent("speaking"))
            if not awaiting_continuation:
                speech_buffer.clear()
            speech_buffer.append(audio_16k)
        elif was_speaking:
            speech_buffer.append(audio_16k)

        if event and "end" in event:
            utterance = np.concatenate(speech_buffer) if speech_buffer else np.zeros(0, dtype=np.float32)

            if is_turn_complete(smart_turn_feature_extractor, smart_turn_session, utterance):
                event_queue.put(PipelineEvent("silence"))
                speech_buffer.clear()
                awaiting_continuation = False
                utterance_queue.put(utterance)
            else:
                event_queue.put(PipelineEvent("pause"))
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
        while True:
            sd.sleep(100)


class ChatWindow(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("AI Box")
        self.geometry("460x760")
        self.minsize(360, 520)

        # the "cube": a tall scrollable log, message bubbles stack downward
        self.scroll_frame = ctk.CTkScrollableFrame(self, label_text="Meeting Transcript")
        self.scroll_frame.pack(side="top", fill="both", expand=True, padx=10, pady=(10, 0))
        self.scroll_frame.grid_columnconfigure(0, weight=1)
        self._row = 0
        self._messages = {}

        # mic speaking/silence indicator pinned at the bottom of the cube
        self.status_bar = ctk.CTkFrame(self, height=36)
        self.status_bar.pack(side="bottom", fill="x", padx=10, pady=10)
        self.status_dot = ctk.CTkLabel(self.status_bar, text="●", text_color="gray", font=("Segoe UI", 16))
        self.status_dot.pack(side="left", padx=(10, 6), pady=6)
        self.status_label = ctk.CTkLabel(self.status_bar, text="Silence", font=("Segoe UI", 13))
        self.status_label.pack(side="left", pady=6)

        self.event_queue = queue.Queue()
        threading.Thread(target=audio_worker, args=(self.event_queue,), daemon=True).start()
        self.after(POLL_INTERVAL_MS, self._poll_events)

    def _poll_events(self):
        try:
            while True:
                evt = self.event_queue.get_nowait()
                if evt.kind == "speaking":
                    self._set_status("speaking")
                elif evt.kind == "pause":
                    self._set_status("pause")
                elif evt.kind == "silence":
                    self._set_status("silence")
                elif evt.kind == "transcript":
                    self._add_transcript(evt.utterance_id, evt.lang, evt.text)
                elif evt.kind == "translation":
                    self._add_translation(evt.utterance_id, evt.lang, evt.text)
                elif evt.kind == "tts_start":
                    self._set_tts_playing(evt.utterance_id, True)
                elif evt.kind == "tts_end":
                    self._set_tts_playing(evt.utterance_id, False)
        except queue.Empty:
            pass
        self.after(POLL_INTERVAL_MS, self._poll_events)

    def _set_status(self, state):
        if state == "speaking":
            self.status_dot.configure(text_color="#3ddc61")
            self.status_label.configure(text="Speaking")
        elif state == "pause":
            self.status_dot.configure(text_color="#e0b23d")
            self.status_label.configure(text="Pause")
        else:
            self.status_dot.configure(text_color="gray")
            self.status_label.configure(text="Silence")

    def _add_transcript(self, utterance_id, lang, text):
        card = ctk.CTkFrame(
            self.scroll_frame,
            fg_color=CARD_COLOR,
            corner_radius=14,
            border_width=2,
            border_color=CARD_BORDER_COLOR,
        )
        card.grid(row=self._row, column=0, sticky="ew", padx=6, pady=8)
        card.grid_columnconfigure(0, weight=1)
        self._row += 1

        # translated text (what the TTS speaks) is the headline, top and bold
        trans_row = ctk.CTkFrame(card, fg_color="transparent")
        trans_row.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 4))
        trans_row.grid_columnconfigure(0, weight=1)
        trans_label = ctk.CTkLabel(
            trans_row,
            text="",
            font=("Segoe UI", 17, "bold"),
            text_color=ORIGINAL_COLOR,
            justify="left",
            anchor="w",
            wraplength=340,
        )
        trans_label.grid(row=0, column=0, sticky="ew")
        speaker_label = ctk.CTkLabel(trans_row, text="", font=("Segoe UI", 17), width=20)
        speaker_label.grid(row=0, column=1, sticky="e", padx=(4, 0))

        # original transcribed text (STT) is the caption, smaller and muted below
        orig_label = ctk.CTkLabel(
            card,
            text="",
            font=("Segoe UI", 13),
            text_color=TRANSLATED_COLOR,
            justify="left",
            anchor="w",
            wraplength=360,
        )
        orig_label.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 12))

        self._messages[utterance_id] = {
            "trans_label": trans_label,
            "speaker_label": speaker_label,
            "orig_done": False,
            "pending_translation": None,
        }
        self._type_out(orig_label, text, 0, on_done=lambda: self._on_orig_done(utterance_id))

    def _on_orig_done(self, utterance_id):
        msg = self._messages.get(utterance_id)
        if msg is None:
            return
        msg["orig_done"] = True
        if msg["pending_translation"] is not None:
            lang, text = msg["pending_translation"]
            self._start_translation_typing(utterance_id, lang, text)

    def _add_translation(self, utterance_id, lang, text):
        msg = self._messages.get(utterance_id)
        if msg is None:
            return
        if msg["orig_done"]:
            self._start_translation_typing(utterance_id, lang, text)
        else:
            msg["pending_translation"] = (lang, text)

    def _start_translation_typing(self, utterance_id, lang, text):
        msg = self._messages[utterance_id]
        self._type_out(msg["trans_label"], text, 0)

    def _set_tts_playing(self, utterance_id, playing):
        msg = self._messages.get(utterance_id)
        if msg is None:
            return
        msg["speaker_label"].configure(text="\U0001f50a" if playing else "")

    def _type_out(self, label, text, index, on_done=None):
        if index <= len(text):
            label.configure(text=text[:index])
            self._scroll_to_bottom()
            self.after(TYPE_INTERVAL_MS, self._type_out, label, text, index + 1, on_done)
        elif on_done is not None:
            on_done()

    def _scroll_to_bottom(self):
        canvas = self.scroll_frame._parent_canvas
        canvas.update_idletasks()
        canvas.yview_moveto(1.0)


if __name__ == "__main__":
    app = ChatWindow()
    app.mainloop()
