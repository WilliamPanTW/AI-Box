import torch
from qwen_asr import Qwen3ASRModel
# 20s 
model = Qwen3ASRModel.from_pretrained(
    "Qwen/Qwen3-ASR-0.6B",
    dtype=torch.bfloat16,
    max_inference_batch_size=8,   # 6GB laptop card, keep it small
    max_new_tokens=256,
)

r = model.transcribe(audio="Chinese_travel.wav", language=None)
print(r[0].language, r[0].text)