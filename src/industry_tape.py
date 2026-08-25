import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
sys.stdout.reconfigure(encoding="utf-8")

import itertools
import queue
import threading
from pathlib import Path

import numpy as np
import onnxruntime as ort
import requests
import sounddevice as sd
import customtkinter as ctk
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
SMART_TURN_ONNX_FILENAME = "smart-turn-v3.2-gpu.onnx"
SMART_TURN_CHUNK_SECONDS = 8

# NLLB-200 (distilled 600M): a single multilingual model replaces the two
# Helsinki-NLP MarianMT models, with noticeably better en<->zh accuracy.
TRANSLATE_MODEL_ID = "facebook/nllb-200-distilled-600M"
NLLB_LANG_CODE = {"en": "eng_Latn", "zh": "zho_Hant"}

# Local Ollama server: "End Meeting" sends the full transcript to generate
# an action-item list.
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "gemma4:e4b"
OLLAMA_TIMEOUT_S = 120

# Every dialogue turn (original + translation) is appended here as it's
# produced - kept for human review.
TRANSCRIPT_PATH = Path(__file__).resolve().parent / "summary" / "transcript.txt"

# Whisper's plain STT text only, no translations - this is what gets fed to
# Ollama for chat/action items, since it's roughly half the tokens of
# TRANSCRIPT_PATH for the same meeting.
STT_TRANSCRIPT_PATH = Path(__file__).resolve().parent / "summary" / "stt_only.txt"

# "End Meeting" writes the generated action items here.
ACTION_ITEMS_PATH = Path(__file__).resolve().parent / "summary" / "action_items.txt"

TYPE_INTERVAL_MS = 15  # per-character delay for the left-to-right typing reveal
POLL_INTERVAL_MS = 50  # how often the GUI checks for new pipeline events

CARD_COLOR = "#2b2b2f"
CARD_BORDER_COLOR = "#55555c"
ORIGINAL_COLOR = "#f5f5f5"
TRANSLATED_COLOR = "#9a9a9a"

CHAT_BOX_BORDER_COLOR = "#4d6fe0"
CHAT_USER_COLOR = "#f5f5f5"
CHAT_ANSWER_COLOR = "#8fb8ff"
CHAT_SYSTEM_COLOR = "#e07070"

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

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session = ort.InferenceSession(onnx_path, sess_options=so, providers=providers)

    active = session.get_providers()[0]
    if active != "CUDAExecutionProvider":
        print(f"[DEBUG smart_turn] Warning: requested CUDA but session fell back to {active}")
    return session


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


def append_stt_text(text):
    """Append one utterance's plain Whisper STT text to STT_TRANSCRIPT_PATH."""
    with open(STT_TRANSCRIPT_PATH, "a", encoding="utf-8") as f:
        f.write(text + "\n")


def call_ollama(messages, label="ollama"):
    """POST messages to Ollama with thinking enabled; print the thinking trace
    and final answer to the terminal, and return (thinking, content)."""
    response = requests.post(
        f"{OLLAMA_HOST}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "think": True,
        },
        timeout=OLLAMA_TIMEOUT_S,
    )
    response.raise_for_status()
    message = response.json()["message"]
    thinking = (message.get("thinking") or "").strip()
    content = message["content"].strip()

    if thinking:
        print(f"[THINKING {label}] {thinking}")
    print(f"[ANSWER {label}] {content}")
    return thinking, content


def generate_action_items(transcript_text):
    """Ask the local Ollama model to extract action items from a meeting transcript.
    Returns (thinking, content)."""
    system_prompt = (
        "You are a meeting assistant. Read the meeting transcript below and "
        "extract a concise list of action items: concrete tasks, owners (if "
        "mentioned), and deadlines (if mentioned). Reply with a bullet list "
        "only. If there are no clear action items, say so plainly."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": transcript_text},
    ]
    return call_ollama(messages, label="action_items")


def ask_ai(question, chat_history, transcript_text):
    """Ask Ollama a question about the meeting so far, with running chat
    history and the live transcript as context. Returns (thinking, content)."""
    system_prompt = (
        "You are a meeting assistant answering questions about an ongoing or "
        "finished meeting. Use the transcript below as context. Answer "
        "concisely.\n\nTranscript so far:\n" + transcript_text
    )
    messages = [{"role": "system", "content": system_prompt}] + chat_history + [
        {"role": "user", "content": question}
    ]
    return call_ollama(messages, label="chat")


def audio_worker(event_queue, stop_event):
    """Mic capture -> Silero VAD -> Whisper (en/zh) -> NLLB-200 -> Kokoro TTS,
    same pipeline as better_translate_gui.py, plus appending every dialogue
    turn to TRANSCRIPT_PATH for the "End Meeting" action-item summary. Runs
    until stop_event is set."""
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
    utterance_ids = itertools.count(1)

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

        utterance_id = next(utterance_ids)
        event_queue.put(PipelineEvent("transcript", utterance_id, lang, text))
        append_stt_text(text)

        translated = translate(text, lang)
        target_lang = "zh" if lang == "en" else "en"
        event_queue.put(PipelineEvent("translation", utterance_id, target_lang, translated))

        append_transcript(text, translated)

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
        while not stop_event.is_set():
            sd.sleep(100)


class ChatWindow(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Industry Tape")
        self.geometry("460x900")
        self.minsize(360, 640)

        # the "cube": a tall scrollable log, message bubbles stack downward.
        # This is the only side="top" + expand widget - everything below it
        # is packed side="bottom" (in reverse visual order: last packed =
        # topmost of the bottom group) so it can't get squeezed to zero height
        # by the expanding frame above it.
        self.scroll_frame = ctk.CTkScrollableFrame(self, label_text="Meeting Transcript")
        self.scroll_frame.pack(side="top", fill="both", expand=True, padx=10, pady=(10, 0))
        self.scroll_frame.grid_columnconfigure(0, weight=1)
        self._row = 0
        self._messages = {}

        self.end_meeting_button = ctk.CTkButton(self, text="End Meeting", command=self._on_end_meeting)
        self.end_meeting_button.pack(side="bottom", fill="x", padx=10, pady=10)

        input_row = ctk.CTkFrame(self, fg_color="transparent")
        input_row.pack(side="bottom", fill="x", padx=10, pady=(0, 6))
        self.question_entry = ctk.CTkEntry(input_row, placeholder_text="Ask about this meeting...")
        self.question_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.question_entry.bind("<Return>", lambda _evt: self._on_send())
        self.send_button = ctk.CTkButton(input_row, text="Send", width=70, command=self._on_send)
        self.send_button.pack(side="right")

        self.chat_box = ctk.CTkTextbox(
            self, height=220, wrap="word", border_width=2, border_color=CHAT_BOX_BORDER_COLOR, state="disabled"
        )
        self.chat_box.pack(side="bottom", fill="x", padx=10, pady=(0, 6))
        self.chat_box.tag_config("user", foreground=CHAT_USER_COLOR)
        self.chat_box.tag_config("answer", foreground=CHAT_ANSWER_COLOR)
        self.chat_box.tag_config("system", foreground=CHAT_SYSTEM_COLOR)

        ctk.CTkLabel(self, text="Ask AI", font=("Segoe UI", 13, "bold")).pack(
            side="bottom", anchor="w", padx=10, pady=(6, 0)
        )

        # mic speaking/silence indicator, directly under the transcript log
        self.status_bar = ctk.CTkFrame(self, height=36)
        self.status_bar.pack(side="bottom", fill="x", padx=10, pady=10)
        self.status_dot = ctk.CTkLabel(self.status_bar, text="●", text_color="gray", font=("Segoe UI", 16))
        self.status_dot.pack(side="left", padx=(10, 6), pady=6)
        self.status_label = ctk.CTkLabel(self.status_bar, text="Recording", font=("Segoe UI", 13))
        self.status_label.pack(side="left", pady=6)

        self._append_chat("system", 'Ask a question about the meeting, or press "End Meeting" for action items.')

        # fresh transcripts for this meeting: audio_worker appends to both as it transcribes
        TRANSCRIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        TRANSCRIPT_PATH.write_text("", encoding="utf-8")
        STT_TRANSCRIPT_PATH.write_text("", encoding="utf-8")

        self.event_queue = queue.Queue()
        self.chat_result_queue = queue.Queue()
        self.chat_history = []  # running [{"role": "user"/"assistant", "content": ...}, ...]
        self._meeting_ended = False
        self._stop_event = threading.Event()
        threading.Thread(
            target=audio_worker, args=(self.event_queue, self._stop_event), daemon=True
        ).start()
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

        try:
            kind, content = self.chat_result_queue.get_nowait()
        except queue.Empty:
            pass
        else:
            self.send_button.configure(state="normal", text="Send")
            if kind == "action_items":
                self._append_chat("answer", f"Action Items:\n{content}")
                self._append_chat("system", f"(saved to {ACTION_ITEMS_PATH.name})")
                self.end_meeting_button.configure(state="disabled", text="Meeting Ended")
            else:
                self._append_chat("answer", content)
                if not self._meeting_ended:
                    self.end_meeting_button.configure(state="normal")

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

    def _append_chat(self, tag, text):
        self.chat_box.configure(state="normal")
        self.chat_box.insert("end", text + "\n\n", tag)
        self.chat_box.configure(state="disabled")
        self.chat_box.see("end")

    def _on_send(self):
        question = self.question_entry.get().strip()
        if not question or self.send_button.cget("state") == "disabled":
            return
        self.question_entry.delete(0, "end")
        self._append_chat("user", f"You: {question}")
        self.send_button.configure(state="disabled", text="...")
        self.end_meeting_button.configure(state="disabled")
        threading.Thread(target=self._run_ask_ai, args=(question,), daemon=True).start()

    def _run_ask_ai(self, question):
        transcript_text = STT_TRANSCRIPT_PATH.read_text(encoding="utf-8").strip()
        try:
            _thinking, content = ask_ai(question, self.chat_history, transcript_text)
        except requests.exceptions.RequestException as exc:
            self.chat_result_queue.put(("chat", f"Ollama request failed: {exc}"))
            return
        self.chat_history.append({"role": "user", "content": question})
        self.chat_history.append({"role": "assistant", "content": content})
        self.chat_result_queue.put(("chat", content))

    def _on_end_meeting(self):
        self._meeting_ended = True
        self._stop_event.set()
        self._set_status("silence")
        self.end_meeting_button.configure(state="disabled", text="Generating...")
        self.send_button.configure(state="disabled")
        self._append_chat("system", "Meeting ended - generating action items...")
        threading.Thread(target=self._run_action_items, daemon=True).start()

    def _run_action_items(self):
        transcript_text = STT_TRANSCRIPT_PATH.read_text(encoding="utf-8").strip()
        if not transcript_text:
            self.chat_result_queue.put(("action_items", "Transcript is empty - nothing to summarize."))
            return
        try:
            _thinking, content = generate_action_items(transcript_text)
        except requests.exceptions.RequestException as exc:
            self.chat_result_queue.put(("action_items", f"Ollama request failed: {exc}"))
            return
        ACTION_ITEMS_PATH.write_text(content, encoding="utf-8")
        self.chat_history.append({"role": "assistant", "content": f"[Action Items]\n{content}"})
        self.chat_result_queue.put(("action_items", content))


if __name__ == "__main__":
    app = ChatWindow()
    app.mainloop()
