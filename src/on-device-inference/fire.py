# install the LiteRT-LM CLI/runtime
# $pip install -U litert-lm

# download + import the Gemma 4 E2B GPU build
# $litert-lm import --from-huggingface-repo litert-community/gemma-4-E2B-it-litert-lm gemma-4-E2B-it-gpu.litertlm gemma-4-e2b

import litert_lm

MODEL_PATH = r"C:\Users\willi\.litert-lm\models\gemma-4-e2b\model.litertlm"

engine = litert_lm.Engine(MODEL_PATH, backend=litert_lm.Backend.GPU())
conversation = engine.create_conversation()

response = conversation.send_message("In one sentence, what is LiteRT?")
print(response["content"][0]["text"])