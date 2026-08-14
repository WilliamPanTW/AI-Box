import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# 10 s 
from faster_whisper import WhisperModel

model = WhisperModel("large-v3", device="cuda", compute_type="float16")
input = "Chinese_travel.wav"

segments, info = model.transcribe(
    input,
    language="zh",
    beam_size=5,
    vad_filter=True,
    vad_parameters=dict(min_silence_duration_ms=500),
    condition_on_previous_text=False,
)

print(info.language, info.language_probability)
print(f"duration: {info.duration:.1f}s")
for seg in segments:
    print(f"[{seg.start:.2f}] {seg.text}")