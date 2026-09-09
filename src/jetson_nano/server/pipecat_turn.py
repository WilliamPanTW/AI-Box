import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import WhisperFeatureExtractor

# https://huggingface.co/pipecat-ai/smart-turn-v3 (ported from src/industry_tape.py)
REPO_ID = "pipecat-ai/smart-turn-v3"
ONNX_FILENAME = "smart-turn-v3.2-cpu.onnx"
SAMPLE_RATE = 16000
CHUNK_SECONDS = 8

_feature_extractor = None
_session = None


def load_turn_model():
    global _feature_extractor, _session
    if _session is None:
        _feature_extractor = WhisperFeatureExtractor(chunk_length=CHUNK_SECONDS)
        model_path = hf_hub_download(repo_id=REPO_ID, filename=ONNX_FILENAME)
        _session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return _feature_extractor, _session


def _truncate_or_pad(audio, n_seconds=CHUNK_SECONDS, sample_rate=SAMPLE_RATE):
    max_samples = n_seconds * sample_rate
    if len(audio) > max_samples:
        return audio[-max_samples:]
    if len(audio) < max_samples:
        return np.pad(audio, (max_samples - len(audio), 0))
    return audio


def is_turn_complete(audio):
    feature_extractor, session = load_turn_model()
    windowed = _truncate_or_pad(audio)
    inputs = feature_extractor(
        windowed,
        sampling_rate=SAMPLE_RATE,
        return_tensors="np",
        padding="max_length",
        max_length=CHUNK_SECONDS * SAMPLE_RATE,
        truncation=True,
        do_normalize=True,
    )
    input_features = np.expand_dims(inputs.input_features.squeeze(0).astype(np.float32), axis=0)
    probability = session.run(None, {"input_features": input_features})[0][0].item()
    return probability > 0.5


if __name__ == "__main__":
    silence = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    print(is_turn_complete(silence))
