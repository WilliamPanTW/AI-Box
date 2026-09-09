import time

import numpy as np
from faster_whisper import WhisperModel

from ptt_common import MODEL_SAMPLE_RATE, run_ptt_pipeline


def load_model(model_size):
    print(f"Loading faster-whisper '{model_size}'...")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    print("Warming up...")
    started = time.monotonic()
    # No vad_filter here: it would skip decoding silent warm-up audio,
    # leaving the real first utterance to pay the cold-start cost.
    segments, _ = model.transcribe(np.zeros(2 * MODEL_SAMPLE_RATE, dtype=np.float32), beam_size=1)
    list(segments)  # force the generator to actually run the forward pass
    print(f"Whisper '{model_size}' ready ({time.monotonic() - started:.1f}s warm-up).")
    return model


def transcribe(model, audio):
    # vad_filter=True: skips the leading/trailing silence around a
    # keypress, which the decoder otherwise turns into hallucinated text.
    segments, _ = model.transcribe(audio, beam_size=5, vad_filter=True)
    return "".join(segment.text for segment in segments)


if __name__ == "__main__":
    run_ptt_pipeline(
        description="Press F to record, press again to stop and transcribe with faster-whisper (Jetson Nano, CPU/int8).",
        load_model=load_model,
        transcribe=transcribe,
        model_arg_default="base",
        model_arg_help="faster-whisper model size, e.g. tiny, base, small.",
    )
