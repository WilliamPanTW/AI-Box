# pip install "misaki[zh]"

from kokoro import KPipeline
from huggingface_hub import hf_hub_download, list_repo_files
import soundfile as sf

REPO = 'hexgrad/Kokoro-82M-v1.1-zh'
VOICE = 'zf_001'          # zf_xxx = female, zm_xxx = male

# --- sanity check: what voices actually exist ---
voices = [f.split('/')[-1][:-3] for f in list_repo_files(REPO) if f.startswith('voices/')]
print("available voices:", voices)
assert VOICE in voices, f"{VOICE} not found, pick from the list above"

# --- pipeline ---
pipeline = KPipeline(lang_code='z', repo_id=REPO)

# explicit path avoids the 404 if repo_id is ignored by an older kokoro
voice_path = hf_hub_download(REPO, f'voices/{VOICE}.pt')

# full-width punctuation, consistent Traditional characters
text = '''因此，為了滿足今年的預算，在我看來，我們必須開始一些成本節約措施。'''

generator = pipeline(text, voice=voice_path, speed=1, split_pattern=r'\n+')

for i, (gs, ps, audio) in enumerate(generator):
    print(i)
    print(gs)   # graphemes
    print(ps)   # phonemes — should be pinyin w/ tone digits, not English
    sf.write(f'{i}.wav', audio, 24000)

print("done")