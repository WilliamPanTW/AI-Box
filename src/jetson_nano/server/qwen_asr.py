# pip install accelerate
# pip install "transformers>=5.13.0"

from transformers import AutoProcessor, AutoModelForMultimodalLM

MODEL_ID = "Qwen/Qwen3-ASR-0.6B-hf"

_processor = None
_model = None


def load_asr_model():
    """Load (once) the Qwen3-ASR processor + model. Safe to call
    repeatedly - returns the same instances after the first call."""
    global _processor, _model
    if _model is None:
        _processor = AutoProcessor.from_pretrained(MODEL_ID)
        _model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, device_map="auto")
        print(f"[qwen_asr] Model loaded on {_model.device} with dtype {_model.dtype}")
    return _processor, _model


def transcribe(audio):
    """Transcribe `audio` to plain text. `audio` can be a file path/URL, or
    a raw numpy array/torch tensor already at 16kHz (apply_transcription_request's
    default audio_kwargs sampling_rate) - matches VAD_SAMPLE_RATE in app.py,
    so buffered mic audio can be passed straight in with no temp file."""
    processor, model = load_asr_model()

    inputs = processor.apply_transcription_request(audio=audio).to(model.device, model.dtype)
    output_ids = model.generate(**inputs, max_new_tokens=256)
    generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]

    return processor.decode(generated_ids, return_format="transcription_only")[0]


if __name__ == "__main__":
    audio_path = "./assets/bussiness_trans.wav"
    processor, model = load_asr_model()

    inputs = processor.apply_transcription_request(audio=audio_path).to(model.device, model.dtype)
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

    """
    Raw: language English<asr_text>Mr. Quilter is the apostle of the middle classes, and we are glad to welcome his gospel.
    Parsed: {'language': 'English', 'transcription': 'Mr. Quilter is the apostle of the middle classes, and we are glad to welcome his gospel.'}
    Transcription: Mr. Quilter is the apostle of the middle classes, and we are glad to welcome his gospel.
    """
