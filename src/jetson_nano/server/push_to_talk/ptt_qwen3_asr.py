import time

import numpy as np
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

from ptt_common import MODEL_SAMPLE_RATE, run_ptt_pipeline

MODEL_ID = "Qwen/Qwen3-ASR-0.6B-hf"


def load_model():
    print("Loading Qwen3-ASR-0.6B...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    # fp16 needs a GPU to actually run faster; most CPU kernels don't
    # support it, so CPU keeps fp32.
    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    device = "cuda" if use_cuda else "cpu"
    model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, dtype=dtype, device_map=device)
    print(f"Model loaded on {model.device} with dtype {model.dtype}")

    print("Warming up...")
    started = time.monotonic()
    _run(processor, model, np.zeros(2 * MODEL_SAMPLE_RATE, dtype=np.float32))
    print(f"Qwen3-ASR ready ({time.monotonic() - started:.1f}s warm-up).")
    return processor, model


def _run(processor, model, audio):
    inputs = processor.apply_transcription_request(audio=audio).to(model.device, model.dtype)
    output_ids = model.generate(**inputs, max_new_tokens=256)
    generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    return processor.decode(generated_ids, return_format="transcription_only")[0]


def transcribe(model_state, audio):
    processor, model = model_state
    return _run(processor, model, audio)


if __name__ == "__main__":
    run_ptt_pipeline(
        description="Press F to record, press again to stop and transcribe with Qwen3-ASR-0.6B (Jetson Nano).",
        load_model=load_model,
        transcribe=transcribe,
    )
