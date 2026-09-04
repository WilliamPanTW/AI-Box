import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly
from silero_vad import load_silero_vad, VADIterator
import torch


DEVICE_ID = 1
DEVICE_SAMPLE_RATE = 48000
VAD_SAMPLE_RATE = 16000
BLOCK_SIZE = 1536  # 32ms at 48kHz to 512 samples at 16kHz
torch.set_num_threads(1);
torch.set_num_interop_threads(1);

model = load_silero_vad()
vad_iterator = VADIterator(model, sampling_rate=VAD_SAMPLE_RATE)

speaking = False

def callback(indata, frames, time, status):
    global speaking

    audio_16k = resample_poly(indata[:, 0], VAD_SAMPLE_RATE, DEVICE_SAMPLE_RATE)
    event = vad_iterator(audio_16k, return_seconds=True)

    if event and "start" in event:
        speaking = True
        print("speaking")
    elif event and "end" in event:
        speaking = False


with sd.InputStream(
    device=DEVICE_ID,
    channels=1,
    samplerate=DEVICE_SAMPLE_RATE,
    dtype="float32",
    blocksize=BLOCK_SIZE,
    callback=callback,
):
    print("Listening... press Ctrl+C to stop.")
    while True:
        sd.sleep(100)
