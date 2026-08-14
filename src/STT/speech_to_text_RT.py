import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import queue
import threading

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
from silero_vad import load_silero_vad, VADIterator

DEVICE_ID = 17
DEVICE_SAMPLE_RATE = 48000
VAD_SAMPLE_RATE = 16000
BLOCK_SIZE = 1536  # 32ms at 48kHz -> 512 samples at 16kHz

whisper_model = WhisperModel("small.en", device="cuda", compute_type="int8")
vad_model = load_silero_vad()
vad_iterator = VADIterator(vad_model, sampling_rate=VAD_SAMPLE_RATE)

speech_buffer = []
utterance_queue = queue.Queue()


def transcribe_worker():
    # Runs on its own thread so a slow whisper pass never blocks the mic callback.
    while True:
        audio = utterance_queue.get()
        if audio is None:
            break
        segments, _ = whisper_model.transcribe(audio, beam_size=5)
        text = "".join(seg.text for seg in segments).strip()
        if text:
            print(f"> {text}")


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
