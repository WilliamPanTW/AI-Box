import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly
from faster_whisper import WhisperModel

VAD_SAMPLE_RATE = 16000
CHUNK_SECONDS = 4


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


def record_chunk(device_id, device_rate, seconds):
    frames = int(seconds * device_rate)
    audio = sd.rec(frames, samplerate=device_rate, channels=1, dtype="float32", device=device_id)
    sd.wait()
    return audio[:, 0]


def main():
    parser = argparse.ArgumentParser(
        description="Walkthrough: hardware mic -> base whisper transcription (Jetson, CPU/int8)."
    )
    parser.add_argument("--list-devices", action="store_true", help="List input devices and exit.")
    parser.add_argument("--device", type=int, default=None, help="Input device id (see --list-devices).")
    parser.add_argument("--seconds", type=float, default=CHUNK_SECONDS, help="Seconds of audio per chunk.")
    parser.add_argument("--model", default="base", help="faster-whisper model size, e.g. tiny, base, small.")
    args = parser.parse_args()

    if args.list_devices:
        list_input_devices()
        return

    device_id, device_info = pick_hardware_device(args.device)
    device_rate = int(device_info["default_samplerate"])
    print(f"Using device [{device_id}] {device_info['name']} @ {device_rate}Hz")

    model = WhisperModel(args.model, device="cpu", compute_type="int8")

    print("Listening... press Ctrl+C to stop.")
    try:
        while True:
            audio = record_chunk(device_id, device_rate, args.seconds)
            if device_rate != VAD_SAMPLE_RATE:
                audio = resample_poly(audio, VAD_SAMPLE_RATE, device_rate).astype(np.float32)
            segments, _ = model.transcribe(audio, beam_size=5, vad_filter=True)
            text = "".join(seg.text for seg in segments).strip()
            if text:
                print(f"> {text}")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
