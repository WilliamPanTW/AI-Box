import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import queue
import threading
import time

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
from pynput import keyboard

VAD_SAMPLE_RATE = 16000
BLOCK_SECONDS = 0.05          # audio callback granularity
MAX_UTTERANCE_SECONDS = 120   # safety cap so a stuck key can't grow the buffer forever
PUSH_TO_TALK_KEY = "f"


def list_input_devices():
    print("Available microphone devices:")
    for index, device in enumerate(sd.query_devices()):
        if device["max_input_channels"] > 0:
            print(f"  [{index}] {device['name']} (inputs: {device['max_input_channels']}, "
                  f"default rate: {device['default_samplerate']:.0f}Hz)")


def pick_hardware_device(preferred_id=None):
    devices = sd.query_devices()
    if preferred_id is not None:
        return preferred_id, devices[preferred_id]

    # "default"/"pulse"/"sysdefault"/... are software routing entries, not physical
    # mics -- skip them so we land on an actual hardware capture device first.
    skip_names = ("default", "pulse", "sysdefault", "dmix", "null")
    for index, device in enumerate(devices):
        name = device["name"].lower()
        if device["max_input_channels"] > 0 and not any(skip in name for skip in skip_names):
            return index, device

    index = sd.default.device[0]
    if index is None or index < 0:
        raise RuntimeError("No input microphone device found. Run --list-devices to inspect.")
    return index, devices[index]


class PushToTalkRecorder:
    """Buffers mic audio into a queue while F is held down (toggled on/off)."""

    def __init__(self, device_id, device_rate, max_seconds=MAX_UTTERANCE_SECONDS):
        self.device_id = device_id
        self.device_rate = device_rate
        self.max_frames = int(max_seconds * device_rate)

        self._buffer = []
        self._frame_count = 0
        self._recording = False
        self._lock = threading.Lock()
        self._stream = None
        self.utterance_queue = queue.Queue()

    def _callback(self, indata, frames, time_info, status):
        if status:
            print(f"[audio warning] {status}")
        with self._lock:
            if not self._recording:
                return
            self._buffer.append(indata[:, 0].copy())
            self._frame_count += frames
            if self._frame_count >= self.max_frames:
                print(f"\n[!] Reached max recording length ({self.max_frames / self.device_rate:.0f}s), auto-stopping.")
                self._stop_locked()

    def start(self):
        with self._lock:
            if self._recording:
                return
            self._buffer = []
            self._frame_count = 0
            self._recording = True
        print("\n[recording] Speak now... press F again to stop.")

    def _stop_locked(self):
        self._recording = False
        if self._buffer:
            utterance = np.concatenate(self._buffer)
            self.utterance_queue.put(utterance)
        self._buffer = []
        self._frame_count = 0

    def stop(self):
        with self._lock:
            if not self._recording:
                return
            self._stop_locked()
        print("[stopped] Transcribing...")

    def toggle(self):
        with self._lock:
            is_recording = self._recording
        if is_recording:
            self.stop()
        else:
            self.start()

    def open(self):
        self._stream = sd.InputStream(
            device=self.device_id,
            channels=1,
            samplerate=self.device_rate,
            dtype="float32",
            blocksize=int(BLOCK_SECONDS * self.device_rate),
            callback=self._callback,
        )
        self._stream.start()

    def close(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()


def transcribe_worker(model, utterance_queue, device_rate, stop_event):
    while not stop_event.is_set():
        try:
            audio = utterance_queue.get(timeout=0.2)
        except queue.Empty:
            continue
        if audio is None:
            break

        if audio.size == 0:
            print("[skip] Empty recording, nothing to transcribe.")
            continue

        try:
            if device_rate != VAD_SAMPLE_RATE:
                audio = resample_poly(audio, VAD_SAMPLE_RATE, device_rate).astype(np.float32)
            segments, _ = model.transcribe(audio, beam_size=5, vad_filter=True)
            text = "".join(seg.text for seg in segments).strip()
            if text:
                print(f"> {text}")
            else:
                print("[skip] No speech detected.")
        except Exception as exc:
            print(f"[error] Transcription failed: {exc}")


def main():
    parser = argparse.ArgumentParser(
        description="Push-to-talk: hold/toggle F to record, press again to stop and transcribe (Jetson, CPU/int8)."
    )
    parser.add_argument("--list-devices", action="store_true", help="List input devices and exit.")
    parser.add_argument("--device", type=int, default=None, help="Input device id (see --list-devices).")
    parser.add_argument("--model", default="base", help="faster-whisper model size, e.g. tiny, base, small.")
    args = parser.parse_args()

    if args.list_devices:
        list_input_devices()
        return

    try:
        device_id, device_info = pick_hardware_device(args.device)
    except Exception as exc:
        print(f"[error] {exc}")
        return
    device_rate = int(device_info["default_samplerate"])
    print(f"Using device [{device_id}] {device_info['name']} @ {device_rate}Hz")

    print("Loading model...")
    model = WhisperModel(args.model, device="cpu", compute_type="int8")

    recorder = PushToTalkRecorder(device_id, device_rate)
    stop_event = threading.Event()

    worker = threading.Thread(
        target=transcribe_worker,
        args=(model, recorder.utterance_queue, device_rate, stop_event),
        daemon=True,
    )
    worker.start()

    try:
        recorder.open()
    except Exception as exc:
        print(f"[error] Could not open input stream: {exc}")
        return

    def on_press(key):
        try:
            if hasattr(key, "char") and key.char and key.char.lower() == PUSH_TO_TALK_KEY:
                recorder.toggle()
        except Exception as exc:
            print(f"[error] Key handling failed: {exc}")

    print(f"Ready. Press '{PUSH_TO_TALK_KEY.upper()}' to start recording, press again to stop. Ctrl+C to quit.")
    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    try:
        while listener.is_alive():
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        listener.stop()
        recorder.stop()
        recorder.close()
        stop_event.set()
        recorder.utterance_queue.put(None)
        worker.join(timeout=5)


if __name__ == "__main__":
    main()
