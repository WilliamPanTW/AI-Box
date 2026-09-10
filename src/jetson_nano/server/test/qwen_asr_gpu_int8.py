# pip install accelerate bitsandbytes
# pip install "transformers>=5.13.0"
#
# CAUTION: Jetson Nano's GPU is Maxwell (compute capability 5.3).
# bitsandbytes' int8 matmul kernels target Turing/Ampere+ (compute
# capability >= 7.5); on Maxwell it may refuse to run, or silently fall
# back to a slow path. Verify this actually loads/runs on your Nano
# before relying on it -- if it doesn't, qwen_asr_cpu_int8.py is the
# fallback for that hardware.

import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM, BitsAndBytesConfig

MODEL_ID = "Qwen/Qwen3-ASR-0.6B-hf"

_processor = None
_model = None


def load_asr_model():
    # Load (once) the processor + model; safe to call repeatedly, returns
    # the same instances after the first call.
    global _processor, _model
    if _model is None:
        if not torch.cuda.is_available():
            raise RuntimeError("qwen_asr_gpu_int8 requires a CUDA GPU; none was found")

        _processor = AutoProcessor.from_pretrained(MODEL_ID)

        # bitsandbytes int8: weights are stored in int8, non-quantized
        # ops (attention softmax, norms, etc.) run in fp16 compute dtype.
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        _model = AutoModelForMultimodalLM.from_pretrained(
            MODEL_ID,
            quantization_config=quantization_config,
            dtype=torch.float16,
            device_map="cuda",
        )
        print(f"[qwen_asr_gpu_int8] Model loaded on {_model.device} with bitsandbytes int8 weights")
    return _processor, _model


def transcribe(audio):
    # audio: file path/URL, or numpy/torch array already at 16kHz --
    # matches app.py's VAD_SAMPLE_RATE, so mic buffers need no temp file.
    processor, model = load_asr_model()

    inputs = processor.apply_transcription_request(audio=audio).to("cuda", torch.float16)
    output_ids = model.generate(**inputs, max_new_tokens=256)
    generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]

    return processor.decode(generated_ids, return_format="transcription_only")[0]


if __name__ == "__main__":
    audio_path = "./assets/bussiness_trans.wav"
    processor, model = load_asr_model()

    inputs = processor.apply_transcription_request(audio=audio_path).to("cuda", torch.float16)
    output_ids = model.generate(**inputs, max_new_tokens=256)
    generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]

    # Raw output includes language tag and <asr_text> marker
    raw = processor.decode(generated_ids)[0]
    print(f"Raw: {raw}")

    # Parsed output: dict with "language" and "transcription"
    parsed = processor.decode(generated_ids, return_format="parsed")[0]
    print(f"Parsed: {parsed}")

    # Extract only the transcription text
    transcription = processor.decode(generated_ids, return_format="transcription_only")[0]
    print(f"Transcription: {transcription}")
