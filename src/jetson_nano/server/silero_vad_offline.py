# pip install torch torchaudio soundfile silero-vad onnxruntime
from silero_vad import load_silero_vad, read_audio, get_speech_timestamps

VAD_SAMPLE_RATE = 16000  # silero-vad supports 8000 or 16000


def load_vad_model():
    """Load the shared silero-vad model. Used both by this file's offline
    demo and by app.py's live streaming pipeline (via VADIterator)."""
    return load_silero_vad()


def get_speech_segments(wav_path, model=None, sampling_rate=VAD_SAMPLE_RATE):
    """Batch/offline VAD over a whole audio file. Returns
    [{'start': 1.2, 'end': 3.4}, ...] in seconds."""
    model = model or load_vad_model()
    wav = read_audio(wav_path)
    return get_speech_timestamps(
        wav,
        model,
        return_seconds=True,
        sampling_rate=sampling_rate,
        min_silence_duration_ms=800,    # continuous silence time to end
        speech_pad_ms=500               # prevent cutting off
    )


if __name__ == "__main__":
    print(get_speech_segments("audio.wav"))
