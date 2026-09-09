import argparse
import queue
import threading
import time

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly
from pynput import keyboard

# All three ASR models expect 16kHz mono.
MODEL_SAMPLE_RATE = 16000
# Small enough a keypress lands in the block it toggles, not one late.
BLOCK_SECONDS = 0.05
# Safety cap so a stuck key can't grow the buffer forever.
MAX_UTTERANCE_SECONDS = 120
PUSH_TO_TALK_KEY = "f"
# Logi Rally Bar conferencing mic.
RALLY_BAR_NAME = "rally bar"


def list_input_devices():
    # Print every input-capable device and its id, for --list-devices.
    print("Available microphone devices:")
    for index, device in enumerate(sd.query_devices()):
        if device["max_input_channels"] > 0:
            print(f"  [{index}] {device['name']} (inputs: {device['max_input_channels']}, "
                  f"default rate: {device['default_samplerate']:.0f}Hz)")


def find_input_device(name_substring=RALLY_BAR_NAME, preferred_id=None):
    # Resolves an input device id on Linux: match Rally Bar by name, else
    # first real hardware mic, else system default (ids shift on reboot).
    devices = sd.query_devices()
    if preferred_id is not None:
        return preferred_id, devices[preferred_id]

    needle = name_substring.lower()
    for index, device in enumerate(devices):
        if device["max_input_channels"] > 0 and needle in device["name"].lower():
            return index, device

    print(f"[warn] No input device matching '{name_substring}' found - falling back to a hardware default.")
    # "default"/"pulse"/etc. are software routing, not real mics --
    # skip them to land on an actual hardware capture device.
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
    # Buffers audio while F is toggled on; queues the utterance on the
    # second press. Same shape as src/STT/jetson_RL_whisper.py's recorder.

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
            # TODO: mono only -- stereo devices are downmixed by just
            # dropping channels 1+, not averaged. Revisit if needed.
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
        # Assumes `_lock` is already held (true for _callback's auto-stop).
        # stop() takes the lock itself, then calls this.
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
        print("[stopped] Processing...")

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


def _transcribe_worker(transcribe_fn, model, utterance_queue, device_rate, stop_event):
    # Runs on its own thread so transcribe_fn (the slow model call) never
    # blocks the PortAudio callback thread PushToTalkRecorder records on.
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
            if device_rate != MODEL_SAMPLE_RATE:
                audio = resample_poly(audio, MODEL_SAMPLE_RATE, device_rate).astype(np.float32)
            text = transcribe_fn(model, audio).strip()
            print(f"> {text}" if text else "[skip] No speech detected.")
        except Exception as exc:
            print(f"[error] Transcription failed: {exc}")


def run_ptt_pipeline(description, load_model, transcribe, model_arg_default=None, model_arg_help=None):
    # Wires up device selection, press-F recording, and a transcription
    # worker around load_model()/transcribe(). load_model must warm the
    # model up before returning, so the first utterance isn't slow.
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--list-devices", action="store_true", help="List input devices and exit.")
    parser.add_argument("--device", type=int, default=None, help="Input device id override (see --list-devices).")
    if model_arg_default is not None:
        parser.add_argument("--model", default=model_arg_default, help=model_arg_help)
    args = parser.parse_args()

    if args.list_devices:
        list_input_devices()
        return

    try:
        device_id, device_info = find_input_device(preferred_id=args.device)
    except Exception as exc:
        print(f"[error] {exc}")
        return
    device_rate = int(device_info["default_samplerate"])
    print(f"Using device [{device_id}] {device_info['name']} @ {device_rate}Hz")

    # Arity must match the --model arg declared above: pipelines with no
    # --model knob (e.g. qwen3) call load_model() with no arguments.
    model = load_model(args.model) if model_arg_default is not None else load_model()

    recorder = PushToTalkRecorder(device_id, device_rate)
    stop_event = threading.Event()
    worker = threading.Thread(
        target=_transcribe_worker,
        args=(transcribe, model, recorder.utterance_queue, device_rate, stop_event),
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
