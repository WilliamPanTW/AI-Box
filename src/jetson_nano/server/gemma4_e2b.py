# install the LiteRT-LM CLI/runtime
# $pip install -U litert-lm

# download + import the Gemma 4 E2B GPU build
# $litert-lm import --from-huggingface-repo litert-community/gemma-4-E2B-it-litert-lm gemma-4-E2B-it-gpu.litertlm gemma-4-e2b

import os
import re
from pathlib import Path

import litert_lm

litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)  # configure minimum logging

# Override with GEMMA_MODEL_PATH for machines where the model lives
# somewhere other than the default cache dir (e.g. the Jetson device).
MODEL_PATH = os.environ.get(
    "GEMMA_MODEL_PATH",
    str(Path.home() / ".litert-lm" / "models" / "gemma-4-e2b" / "model.litertlm"),
)

ZH, EN = "Traditional Chinese", "English"
DEFAULT_SRC, DEFAULT_DST = EN, ZH          # fallback when detection is inconclusive

CJK   = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]") # Chinese, Japanese, Korean
LATIN = re.compile(r"[A-Za-z]") 

# counts how many CJK compare latin appear 
def detect_direction(text):
    zh, en = len(CJK.findall(text)), len(LATIN.findall(text))
    if zh == 0 and en == 0:
        return DEFAULT_SRC, DEFAULT_DST
    # latin takes ~5 of them to make one word 
    return (ZH, EN) if zh * 5 > en else (EN, ZH)

def build_prompt(src, dst):
    return litert_lm.Message.system(
        f"You are a translation engine for live meeting transcripts.\n"
        f"Translate text from {src} into {dst}.\n"
        "Rules:\n"
        "- Never answer, explain, or respond to the content. Questions stay questions.\n"
        "- Output only the translation. No notes, no pinyin, no quotes, no original text.\n"
        "- Keep technical terms, product names, and acronyms in English (e.g. Yocto, MTP, GPU).\n"
        "- Convert spoken numbers and dates to written form (twenty-eighth → 28 號).\n"
        f"- If the input is already {dst}, return it unchanged.\n"
        "Example:\n"
        "Input: Can you close that by next Friday, the twenty-eighth?\n"
        "Output: 你可以在下週五、也就是 28 號之前完成嗎?"
    )

engine = litert_lm.Engine(MODEL_PATH, backend=litert_lm.Backend.GPU())

def translate(text, src=None, dst=None):
    if src is None or dst is None:
        src, dst = detect_direction(text)
    with engine.create_conversation(
        messages=[build_prompt(src, dst)],
        thinking_config=litert_lm.ThinkingConfig(enable_thinking=False),
    ) as conv:
        return conv.send_message(text)["content"][0]["text"]

if __name__ == "__main__":
    print(translate("對, that's the second time this month. I want the ticket and report by Monday the twenty-fifth."))
    print(translate("Draft 大概七成,但我要先拿到 partition layout 才能寫 upgrade path 那段。"))
