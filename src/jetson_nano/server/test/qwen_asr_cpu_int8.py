# pip install accelerate
# pip install "transformers>=5.13.0"

import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM

MODEL_ID = "Qwen/Qwen3-ASR-0.6B-hf"

_processor = None
_model = None


def load_asr_model():
    # Load (once) the processor + model; safe to call repeatedly, returns
    # the same instances after the first call.
    global _processor, _model
    if _model is None:
        _processor = AutoProcessor.from_pretrained(MODEL_ID)

        # ARM CPUs (Jetson Nano's Cortex-A57) need the qnnpack quantized
        # backend; fbgemm (x86 default) isn't available there.
        if "qnnpack" in torch.backends.quantized.supported_engines:
            torch.backends.quantized.engine = "qnnpack"

        # There's no pre-quantized int8 checkpoint for this model, and
        # bitsandbytes' int8 path is CUDA-only, so quantization happens
        # after loading in fp32 (torch.quantization.quantize_dynamic only
        # replaces Linear layers -- Conv/LayerNorm/embeddings stay fp32).
        model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, dtype=torch.float32, device_map="cpu")
        _model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        print("[qwen_asr_cpu_int8] Model loaded on cpu with dynamic int8 quantization")
    return _processor, _model


def transcribe(audio):
    # audio: file path/URL, or numpy/torch array already at 16kHz --
    # matches app.py's VAD_SAMPLE_RATE, so mic buffers need no temp file.
    processor, model = load_asr_model()

    inputs = processor.apply_transcription_request(audio=audio).to("cpu", torch.float32)
    output_ids = model.generate(**inputs, max_new_tokens=256)
    generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]

    return processor.decode(generated_ids, return_format="transcription_only")[0]


if __name__ == "__main__":
    audio_path = "./assets/bussiness_trans.wav"
    processor, model = load_asr_model()

    inputs = processor.apply_transcription_request(audio=audio_path).to("cpu", torch.float32)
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
