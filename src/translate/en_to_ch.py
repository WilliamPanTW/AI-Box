# pip install transformers sentencepiece torch
# pip install sacremoses

from transformers import MarianMTModel, MarianTokenizer

model_name = "Helsinki-NLP/opus-mt-en-zh"
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name).to("cuda")

sentence_list = [
    "Dear Sirs, please occupy your places.",
    "So, in order to meet budget this year, we will, in my opinion, have to start some cost-saving measures.",
]

tagged = [">>cmn_Hant<< " + s for s in sentence_list]   # ← fold here

batch = tokenizer(tagged, return_tensors="pt", padding=True)
batch = {k: v.to("cuda") for k, v in batch.items()}
generated = model.generate(**batch, max_new_tokens=256)
translation_zh = tokenizer.batch_decode(generated, skip_special_tokens=True)

print(translation_zh)