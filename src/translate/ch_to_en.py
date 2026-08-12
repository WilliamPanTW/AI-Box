# pip install transformers sentencepiece torch sacremoses

from transformers import MarianMTModel, MarianTokenizer

model_name = "Helsinki-NLP/opus-mt-zh-en"         
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name).to("cuda")

sentence_list = [
    "各位先生，請就座。",
    "你好，歡迎光臨。",
]

batch = tokenizer(sentence_list, return_tensors="pt", padding=True)
batch = {k: v.to("cuda") for k, v in batch.items()}
generated = model.generate(**batch, max_new_tokens=256)
translation_en = tokenizer.batch_decode(generated, skip_special_tokens=True)

print(translation_en)