import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

# 1. Resolve the ONNX file from the Hub repo (downloads once, then reuses
# the local HF cache) and create an inference session
REPO_ID = "pipecat-ai/smart-turn-v3"
FILENAME = "smart-turn-v3.2-cpu.onnx"

model_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME)
print(f"Repo ID    : {REPO_ID}")
print(f"Model file : {FILENAME}")
print(f"Local path : {model_path}")

session = ort.InferenceSession(model_path)

# 2. Get the names of the input and output layers
# ONNX models require data maps tied to specific layer names
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

print(f"Input layer name: {input_name}")
print(f"Output layer name: {output_name}")