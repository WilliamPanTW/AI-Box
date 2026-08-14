import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from faster_whisper import WhisperModel
#15s output 
model = WhisperModel("small.en", device="cuda", compute_type="int8")
input="bussiness_trans.wav"

segments, info = model.transcribe(
    input,
    beam_size=5,
    vad_filter=True,
    vad_parameters=dict(min_silence_duration_ms=500),
    condition_on_previous_text=False,
)

print(info.language, info.language_probability)  
print(f"duration: {info.duration:.1f}s")
for seg in segments:
    print(f"[{seg.start:.2f}] {seg.text}")