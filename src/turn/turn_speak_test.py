"""
Live mic -> Silero VAD -> Smart Turn prediction.

Same mic setup as src/VAD/speak_test.py (device 17, 48kHz resampled to 16kHz).
While speech is detected, audio is buffered. When Silero VAD signals the end
of a speech segment, the buffered turn audio is run through the Smart Turn
ONNX model (test_smart_turn.py) to predict whether the turn is complete or
the user is likely still speaking.

Usage:
    python turn_speak_test.py
"""

import numpy as np
import sounddevice as sd
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly
from silero_vad import VADIterator, load_silero_vad
from transformers import WhisperFeatureExtractor

from test_smart_turn import CHUNK_SECONDS, ONNX_FILENAME, REPO_ID, build_session, predict_endpoint

DEVICE_ID = 17
DEVICE_SAMPLE_RATE = 48000
VAD_SAMPLE_RATE = 16000
BLOCK_SIZE = 1536  # 32ms at 48kHz to 512 samples at 16kHz

print(f"Downloading {ONNX_FILENAME} from {REPO_ID} (cached after first run)...")
onnx_path = hf_hub_download(repo_id=REPO_ID, filename=ONNX_FILENAME)
feature_extractor = WhisperFeatureExtractor(chunk_length=CHUNK_SECONDS)
session = build_session(onnx_path)

vad_model = load_silero_vad()
vad_iterator = VADIterator(vad_model, sampling_rate=VAD_SAMPLE_RATE)

speaking = False
turn_audio = []


def callback(indata, frames, time, status):
    global speaking, turn_audio

    audio_16k = resample_poly(indata[:, 0], VAD_SAMPLE_RATE, DEVICE_SAMPLE_RATE).astype(np.float32)
    event = vad_iterator(audio_16k, return_seconds=True)

    if event and "start" in event:
        speaking = True
        if turn_audio:
            print("speaking (resuming same turn - previous chunk was Incomplete)")
        else:
            print("speaking (new turn)")

    if speaking:
        turn_audio.append(audio_16k)

    if event and "end" in event:
        # VAD silence just means "check with Smart Turn" - it does NOT mean the
        # turn is actually over. Filler-word pauses (e.g. "um...") are often
        # longer than VAD's min_silence_duration_ms and would otherwise chop
        # the sentence here. We only clear the buffer once Smart Turn agrees
        # the turn is Complete; on Incomplete we keep buffering across the
        # next VAD start/end cycle instead of resetting.
        speaking = False
        audio = np.concatenate(turn_audio) if turn_audio else np.zeros(0, dtype=np.float32)

        result = predict_endpoint(feature_extractor, session, audio)
        label = "Complete (turn ended)" if result["prediction"] == 1 else "Incomplete (still speaking)"
        print(f"  VAD paused -> Smart Turn says {label}  probability={result['probability']:.4f}  buffered={len(audio) / VAD_SAMPLE_RATE:.2f}s")

        if result["prediction"] == 1:
            turn_audio = []
        else:
            print("     -> keeping buffer, waiting for more speech (likely filler word / mid-sentence pause)")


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
