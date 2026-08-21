"""
Smart Turn (pipecat-ai/smart-turn-v3) end-of-turn detector, accelerated on
CUDA via onnxruntime's CUDAExecutionProvider.

Requires the `mybox` conda env with `onnxruntime-gpu` installed (not the
CPU-only `onnxruntime` package - both ship a module literally named
`onnxruntime`, so whichever is installed last silently overwrites the
other's files in site-packages and only one may be present at a time):

    conda activate mybox
    pip uninstall -y onnxruntime onnxruntime-gpu
    pip install --no-deps onnxruntime-gpu==1.20.2

`--no-deps` matters here: `faster-whisper` (already in `mybox`) depends on
plain `onnxruntime`, and letting pip re-resolve deps while installing
onnxruntime-gpu can pull plain `onnxruntime` back in afterwards, quietly
corrupting the onnxruntime-gpu install and falling back to CPU. If
`build_session()` ever prints a "fell back to CPUExecutionProvider"
warning below, re-run the two commands above.

`torch` (already in `mybox`, built with CUDA 12.4) bundles the CUDA/cuDNN
DLLs onnxruntime's CUDA EP needs at runtime, so we import it first and add
its `lib/` folder to the Windows DLL search path instead of requiring a
separate CUDA Toolkit / cuDNN install.

Usage:
    conda run -n mybox python accelerator.py [path/to/audio_or_video.file]
    conda run -n mybox python accelerator.py --compare [path/to/audio.file]   # CPU vs CUDA latency
"""

import os
import sys
import time
from pathlib import Path

import torch  # noqa: F401  (import first: registers CUDA/cuDNN DLL dir on Windows)

_TORCH_LIB = os.path.join(os.path.dirname(torch.__file__), "lib")
if hasattr(os, "add_dll_directory") and os.path.isdir(_TORCH_LIB):
    os.add_dll_directory(_TORCH_LIB)

import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import WhisperFeatureExtractor

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR.parent / "turn"))
from test_smart_turn import (  # noqa: E402
    CHUNK_SECONDS,
    SAMPLE_RATE,
    DEFAULT_AUDIO_PATH,
    load_audio,
    truncate_or_pad,
    predict_endpoint,
)

REPO_ID = "pipecat-ai/smart-turn-v3"
GPU_ONNX_FILENAME = "smart-turn-v3.2-gpu.onnx"
CPU_ONNX_FILENAME = "smart-turn-v3.2-cpu.onnx"


def build_session(onnx_path, device="cuda"):
    """Build an ONNX Runtime session on the requested accelerator.

    device="cuda" tries CUDAExecutionProvider first and falls back to CPU
    if CUDA isn't available in this environment; device="cpu" forces CPU.
    """
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if device == "cuda":
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif device == "cpu":
        providers = ["CPUExecutionProvider"]
    else:
        raise ValueError(f"Unknown device: {device!r} (expected 'cuda' or 'cpu')")

    session = ort.InferenceSession(onnx_path, sess_options=so, providers=providers)

    active = session.get_providers()[0]
    if device == "cuda" and active != "CUDAExecutionProvider":
        print(f"  Warning: requested CUDA but session fell back to {active}")
    return session


def run(file_path, device="cuda"):
    onnx_filename = GPU_ONNX_FILENAME if device == "cuda" else CPU_ONNX_FILENAME
    print(f"Downloading {onnx_filename} from {REPO_ID} (cached after first run)...")
    onnx_path = hf_hub_download(repo_id=REPO_ID, filename=onnx_filename)

    print(f"Building ONNX Runtime session on '{device}'...")
    session = build_session(onnx_path, device=device)
    print(f"  Active provider: {session.get_providers()[0]}")

    feature_extractor = WhisperFeatureExtractor(chunk_length=CHUNK_SECONDS)

    print(f"Loading audio: {file_path}")
    audio = load_audio(file_path)
    window = truncate_or_pad(audio, n_seconds=CHUNK_SECONDS, sample_rate=SAMPLE_RATE)

    # one warm-up run so CUDA kernel autotune/compilation isn't counted in the timing
    predict_endpoint(feature_extractor, session, window)

    start = time.perf_counter()
    result = predict_endpoint(feature_extractor, session, window)
    elapsed_ms = (time.perf_counter() - start) * 1000

    label = "Complete (turn ended)" if result["prediction"] == 1 else "Incomplete (still speaking)"
    print(f"\nResult ({device}):")
    print(f"  Prediction : {label}")
    print(f"  Probability: {result['probability']:.4f}")
    print(f"  Inference  : {elapsed_ms:.2f} ms")
    return result, elapsed_ms


def main():
    args = sys.argv[1:]
    compare = "--compare" in args
    if compare:
        args.remove("--compare")

    file_path = Path(args[0]) if args else DEFAULT_AUDIO_PATH

    if compare:
        _, cpu_ms = run(file_path, device="cpu")
        _, cuda_ms = run(file_path, device="cuda")
        print(f"\nSpeedup (CPU / CUDA): {cpu_ms / cuda_ms:.2f}x")
    else:
        run(file_path, device="cuda")


if __name__ == "__main__":
    main()
