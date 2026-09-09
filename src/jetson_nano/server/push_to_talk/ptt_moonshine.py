#pip install moonshine-voice
import argparse
import queue
import threading
import time

import numpy as np
import sounddevice as sd
from moonshine_voice import ModelArch, Transcriber, get_model_for_language
from pynput import keyboard
from scipy.signal import resample_poly

from ptt_common import (
    BLOCK_SECONDS,
    MAX_UTTERANCE_SECONDS,
    MODEL_SAMPLE_RATE,
    find_input_device,
    list_input_devices,
)

# Keyboard hotkey -> Moonshine language code. `run()` below preloads every
# value here at startup, so adding a language is just adding an entry.
LANGUAGE_KEYS = {"f": "en", "v": "zh"}


def load_model(language):
    print(f"Loading Moonshine ({language})...")
    model_path, model_arch = get_model_for_language(wanted_language=language, wanted_model_arch=ModelArch.BASE)
    transcriber = Transcriber(model_path=model_path, model_arch=model_arch)

    print(f"Warming up ({language})...")
    started = time.monotonic()
    transcriber.transcribe_without_streaming([0.0] * (2 * MODEL_SAMPLE_RATE), sample_rate=MODEL_SAMPLE_RATE)
    print(f"Moonshine '{language}' ready ({time.monotonic() - started:.1f}s warm-up).")
    return transcriber


def transcribe(transcriber, audio):
    transcript = transcriber.transcribe_without_streaming(audio.tolist(), sample_rate=MODEL_SAMPLE_RATE)
    return " ".join(line.text for line in transcript.lines)


def _transcribe_worker(transcribers, utterance_queue, device_rate, stop_event):
    # Same as ptt_common._transcribe_worker, off the mic-callback thread --
    # but each queued item also carries which language's model to use.
    while not stop_event.is_set():
        try:
            item = utterance_queue.get(timeout=0.2)
        except queue.Empty:
            continue
        if item is None:
            break
        language, audio = item
        if audio.size == 0:
            print("[skip] Empty recording, nothing to transcribe.")
            continue
        try:
            if device_rate != MODEL_SAMPLE_RATE:
                audio = resample_poly(audio, MODEL_SAMPLE_RATE, device_rate).astype(np.float32)
            text = transcribe(transcribers[language], audio).strip()
            print(f"> [{language}] {text}" if text else f"[skip:{language}] No speech detected.")
        except Exception as exc:
            print(f"[error] Transcription failed: {exc}")


def run(preferred_device_id=None):
    # Owns the single mic InputStream and the F/V toggle state machine;
    # actual transcription runs in _transcribe_worker, on its own thread.
    try:
        device_id, device_info = find_input_device(preferred_id=preferred_device_id)
    except Exception as exc:
        print(f"[error] {exc}")
        return
    device_rate = int(device_info["default_samplerate"])
    print(f"Using device [{device_id}] {device_info['name']} @ {device_rate}Hz")

    transcribers = {language: load_model(language) for language in LANGUAGE_KEYS.values()}

    utterance_queue = queue.Queue()
    stop_event = threading.Event()
    worker = threading.Thread(
        target=_transcribe_worker,
        args=(transcribers, utterance_queue, device_rate, stop_event),
        daemon=True,
    )
    worker.start()

    # One buffer tagged by active language (not two PushToTalkRecorders).
    # lock is a plain Lock: start()/stop() acquire it too, so callers must
    # exit `with lock:` before calling either, or it self-deadlocks.
    lock = threading.Lock()
    active = {"language": None, "buffer": None, "frames": 0}
    max_frames = int(MAX_UTTERANCE_SECONDS * device_rate)

    def start(language):
        with lock:
            if active["language"] is not None:
                print(f"[busy] Already recording ({active['language']}); "
                      f"press its key again to stop first.")
                return
            active["language"] = language
            active["buffer"] = []
            active["frames"] = 0
        print(f"\n[recording:{language}] Speak now... press the same key again to stop.")

    def stop():
        with lock:
            language = active["language"]
            buffer = active["buffer"]
            active["language"] = None
            active["buffer"] = None
            active["frames"] = 0
        if language is None:
            return
        # Only concatenate here; resample + transcribe happen in the worker
        # thread, off the audio callback thread that may call this too.
        audio = np.concatenate(buffer) if buffer else np.zeros(0, dtype=np.float32)
        utterance_queue.put((language, audio))
        print("[stopped] Processing...")

    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"[audio warning] {status}")
        with lock:
            if active["language"] is None:
                return
            active["buffer"].append(indata[:, 0].copy())
            active["frames"] += frames
            hit_max = active["frames"] >= max_frames
        if hit_max:
            print(f"\n[!] Reached max recording length ({MAX_UTTERANCE_SECONDS}s), auto-stopping.")
            stop()

    try:
        mic_stream = sd.InputStream(
            device=device_id,
            channels=1,
            samplerate=device_rate,
            dtype="float32",
            blocksize=int(BLOCK_SECONDS * device_rate),
            callback=audio_callback,
        )
        mic_stream.start()
    except Exception as exc:
        print(f"[error] Could not open input stream: {exc}")
        return

    def on_press(key):
        try:
            if not (hasattr(key, "char") and key.char):
                return
            language = LANGUAGE_KEYS.get(key.char.lower())
            if language is None:
                return
            with lock:
                already_active = active["language"] == language
            if already_active:
                stop()
            else:
                start(language)
        except Exception as exc:
            print(f"[error] Key handling failed: {exc}")

    print("Ready. Press 'F' for English, 'V' for Chinese; press the same key again to stop. Ctrl+C to quit.")
    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    try:
        while listener.is_alive():
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        listener.stop()
        stop()
        mic_stream.stop()
        mic_stream.close()
        stop_event.set()
        utterance_queue.put(None)
        worker.join(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Press F to record+transcribe English, V for Chinese, via Moonshine (Jetson Nano)."
    )
    parser.add_argument("--list-devices", action="store_true", help="List input devices and exit.")
    parser.add_argument("--device", type=int, default=None, help="Input device id override (see --list-devices).")
    args = parser.parse_args()

    if args.list_devices:
        list_input_devices()
    else:
        run(preferred_device_id=args.device)
