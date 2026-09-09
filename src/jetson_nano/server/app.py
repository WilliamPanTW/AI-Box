import sys
sys.stdout.reconfigure(encoding="utf-8")  # translated text may be CJK; Windows consoles default to cp1252

import queue
import threading
import time

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly
from silero_vad import VADIterator

from silero_vad_offline import load_vad_model
from pipecat_turn import is_turn_complete
from qwen_asr import transcribe
from gemma4_e2b import translate

# same physical mic can appear under several host APIs with an identical
# name (DirectSound/WASAPI/WDM-KS on Windows); this picks among them
PREFERRED_HOST_APIS = ["Windows WDM-KS", "Windows WASAPI", "Windows DirectSound", "MME"]
DEVICE_NAME = "rally bar"


def find_device_id(name_substring, preferred_host_apis=PREFERRED_HOST_APIS):
    hostapis = sd.query_hostapis()
    needle = name_substring.lower()
    matches = [
        (idx, hostapis[dev["hostapi"]]["name"])
        for idx, dev in enumerate(sd.query_devices())
        if dev["max_input_channels"] > 0 and needle in dev["name"].lower()
    ]
    if not matches:
        print(f"[warn] No input device matching '{name_substring}' found - falling back to system default.")
        return None
    for api_name in preferred_host_apis:
        for idx, hostapi in matches:
            if hostapi == api_name:
                return idx
    return matches[0][0]


DEVICE_ID = find_device_id(DEVICE_NAME)
DEVICE_SAMPLE_RATE = 48000
VAD_SAMPLE_RATE = 16000
BLOCK_SIZE = 1536

MAX_TURN_SECONDS = 10  # avoid smart turn not release (make it better)

STATUS_LISTENING = "Listening..."
STATUS_TRANSLATING = "Translating..."
STATUS_NO_SPEECH = "No speech detected."


def set_status(status):
    print(f"[status] {status}")


def process_utterance(audio):
    set_status(STATUS_TRANSLATING)
    text = transcribe(audio)

    if not text.strip():
        set_status(STATUS_NO_SPEECH)
        set_status(STATUS_LISTENING)
        return

    print(f"[transcript] {text}")
    response = translate(text)
    print(f"[llm] {response}")
    set_status(STATUS_LISTENING)


def turn_worker(utterance_queue):
    while True:
        audio = utterance_queue.get()
        if audio is None:
            break
        if len(audio) == 0:
            continue
        process_utterance(audio)


def warm_up_asr():
    set_status("Warming up ASR model...")
    started = time.monotonic()
    transcribe(np.zeros(int(2 * VAD_SAMPLE_RATE), dtype=np.float32))
    print(f"[status] ASR model ready ({time.monotonic() - started:.1f}s warm-up).")


def warm_up_translator():
    set_status("Warming up translation model...")
    started = time.monotonic()
    translate("Warm-up.")
    print(f"[status] Translation model ready ({time.monotonic() - started:.1f}s warm-up).")


def run_pipeline():
    vad_model = load_vad_model()
    vad_iterator = VADIterator(vad_model, sampling_rate=VAD_SAMPLE_RATE)

    utterance_queue = queue.Queue()
    speech_buffer = []
    turn_start_time = None
    awaiting_continuation = False

    def callback(indata, frames, time_info, status):
        nonlocal turn_start_time, awaiting_continuation

        audio_16k = resample_poly(indata[:, 0], VAD_SAMPLE_RATE, DEVICE_SAMPLE_RATE).astype(np.float32)
        was_speaking = vad_iterator.triggered
        event = vad_iterator(audio_16k, return_seconds=True)

        if event and "start" in event:
            if not awaiting_continuation:
                speech_buffer.clear()
                turn_start_time = time.monotonic()
            speech_buffer.append(audio_16k)
        elif was_speaking:
            speech_buffer.append(audio_16k)

        if event and "end" in event and speech_buffer:
            utterance = np.concatenate(speech_buffer)
            elapsed = time.monotonic() - turn_start_time

            if elapsed >= MAX_TURN_SECONDS or is_turn_complete(utterance):
                speech_buffer.clear()
                turn_start_time = None
                awaiting_continuation = False
                utterance_queue.put(utterance)
            else:
                awaiting_continuation = True

    worker = threading.Thread(target=turn_worker, args=(utterance_queue,), daemon=True)
    worker.start()

    warm_up_asr()
    warm_up_translator()

    set_status(STATUS_LISTENING)
    with sd.InputStream(
        device=DEVICE_ID,
        channels=1,
        samplerate=DEVICE_SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        callback=callback,
    ):
        try:
            while True:
                time.sleep(0.1)
        except KeyboardInterrupt:
            utterance_queue.put(None)


if __name__ == "__main__":
    run_pipeline()
