"""
Local smoke test for pipecat-ai/smart-turn (v3.2 ONNX model).

Downloads the ONNX model + benchmarks nothing else - just checks the
model loads and runs on an audio/video file, printing whether the
utterance sounds "complete" (turn ended) or "incomplete".

Usage:
    python test_smart_turn.py path/to/audio_or_video.file
    python test_smart_turn.py            # defaults to DEFAULT_AUDIO_PATH below
"""

import math
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import onnxruntime as ort
import soundfile as sf
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly
from transformers import WhisperFeatureExtractor

REPO_ID = "pipecat-ai/smart-turn-v3"
ONNX_FILENAME = "smart-turn-v3.2-cpu.onnx"  # int8 CPU build; use *-gpu.onnx on CUDA machines
SAMPLE_RATE = 16000
CHUNK_SECONDS = 8
SCRIPT_DIR = Path(__file__).parent
DEFAULT_AUDIO_PATH = SCRIPT_DIR / "debug_window.wav"


def build_session(onnx_path):
    so = ort.SessionOptions()
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(onnx_path, sess_options=so)


def truncate_or_pad(audio_array, n_seconds=CHUNK_SECONDS, sample_rate=SAMPLE_RATE):
    """Keep the last n_seconds; left-pad with zeros if shorter."""
    max_samples = n_seconds * sample_rate
    original_seconds = len(audio_array) / sample_rate

    if len(audio_array) > max_samples:
        cut_seconds = original_seconds - n_seconds
        print(f"  Truncating: {original_seconds:.2f}s -> {n_seconds}s (dropped first {cut_seconds:.2f}s)")
        return audio_array[-max_samples:]
    if len(audio_array) < max_samples:
        pad_seconds = n_seconds - original_seconds
        print(f"  Padding: {original_seconds:.2f}s -> {n_seconds}s (added {pad_seconds:.2f}s of silence at start)")
        return np.pad(audio_array, (max_samples - len(audio_array), 0))
    print(f"  No change: audio already exactly {n_seconds}s")
    return audio_array


def load_audio(file_path):
    """Load mono 16kHz float32 audio. .wav files are read directly (no ffmpeg);
    everything else (mp4, mp3, ...) is decoded via bundled ffmpeg."""
    file_path = Path(file_path)

    if file_path.suffix.lower() == ".wav":
        audio, sr = sf.read(file_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1).astype(np.float32)
        if sr != SAMPLE_RATE:
            g = math.gcd(sr, SAMPLE_RATE)
            audio = resample_poly(audio, SAMPLE_RATE // g, sr // g).astype(np.float32)
    else:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe, "-v", "error", "-i", str(file_path),
            "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-",
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed to decode {file_path}: {proc.stderr.decode(errors='replace')}")
        audio = np.frombuffer(proc.stdout, dtype=np.float32)

    peak = np.max(np.abs(audio)) if len(audio) else 0.0
    if peak > 1.0:
        audio = audio / peak
    return audio


def find_speech_segments(audio, sample_rate=SAMPLE_RATE, frame_ms=30, min_silence_ms=300, threshold_ratio=0.03):
    """Rough energy-based VAD: returns (start_sec, end_sec) for each speech chunk in audio.

    Chunks separated by less than min_silence_ms of quiet are merged into one segment.
    More than one segment coming back means the window likely contains more than
    one utterance/sentence.
    """
    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    n_frames = len(audio) // frame_len
    if n_frames == 0:
        return []

    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    energy = np.sqrt((frames ** 2).mean(axis=1))
    threshold = energy.max() * threshold_ratio
    is_speech = energy > threshold

    # merge speech runs separated by short silence gaps
    min_gap_frames = int(min_silence_ms / frame_ms)
    gap_start = None
    for i, speech in enumerate(is_speech):
        if not speech:
            if gap_start is None:
                gap_start = i
        else:
            if gap_start is not None and (i - gap_start) < min_gap_frames:
                is_speech[gap_start:i] = True
            gap_start = None

    segments = []
    start = None
    for i, speech in enumerate(is_speech):
        if speech and start is None:
            start = i
        elif not speech and start is not None:
            segments.append((start, i))
            start = None
    if start is not None:
        segments.append((start, n_frames))

    return [(round(a * frame_ms / 1000, 2), round(b * frame_ms / 1000, 2)) for a, b in segments]


def predict_endpoint(feature_extractor, session, audio_array):
    audio_array = truncate_or_pad(audio_array)

    inputs = feature_extractor(
        audio_array,
        sampling_rate=SAMPLE_RATE,
        return_tensors="np",
        padding="max_length",
        max_length=CHUNK_SECONDS * SAMPLE_RATE,
        truncation=True,
        do_normalize=True,
    )

    input_features = inputs.input_features.squeeze(0).astype(np.float32)
    input_features = np.expand_dims(input_features, axis=0)

    outputs = session.run(None, {"input_features": input_features})
    probability = outputs[0][0].item()
    prediction = 1 if probability > 0.5 else 0
    return {"prediction": prediction, "probability": probability}


def main():
    print(f"Downloading {ONNX_FILENAME} from {REPO_ID} (cached after first run)...")
    onnx_path = hf_hub_download(repo_id=REPO_ID, filename=ONNX_FILENAME)

    print("Loading feature extractor and ONNX session...")
    feature_extractor = WhisperFeatureExtractor(chunk_length=CHUNK_SECONDS)
    session = build_session(onnx_path)

    file_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_AUDIO_PATH
    print(f"Loading audio: {file_path}")
    audio = load_audio(file_path)
    print(f"Decoded audio length: {len(audio) / SAMPLE_RATE:.2f}s ({len(audio)} samples)")

    window = truncate_or_pad(audio)  # the exact 8s the model actually sees

    debug_wav = SCRIPT_DIR / "debug_window.wav"
    sf.write(debug_wav, window, SAMPLE_RATE)
    print(f"Saved model's 8s input window to {debug_wav.resolve()} - listen to it directly")

    segments = find_speech_segments(window)
    print(f"Speech segments found in window: {segments}")
    if len(segments) > 1:
        print(f"  -> {len(segments)} separate speech chunks detected - likely more than one sentence in this window")
    elif len(segments) == 1:
        print("  -> 1 continuous speech chunk detected")
    else:
        print("  -> no speech detected (silence)")

    result = predict_endpoint(feature_extractor, session, window)

    print("\nResult:")
    print(f"  Prediction : {'Complete (turn ended)' if result['prediction'] == 1 else 'Incomplete (still speaking)'}")
    print(f"  Probability: {result['probability']:.4f}")


if __name__ == "__main__":
    main()
