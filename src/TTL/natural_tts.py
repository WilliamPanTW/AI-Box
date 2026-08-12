# conda create -n mybox python=3.12 -y
# conda activate mybox 
# download https://github.com/espeak-ng/espeak-ng/releases
# pip install kokoro 
# pip install soundfile
# python -m pip install --upgrade --force-reinstall pillow transformers torch torchvision soundfile
from kokoro import KPipeline
import soundfile as sf

pipeline = KPipeline(lang_code='a');

text=''' 
In this tutorial we expain how to download install and run local kokoro on windows computers
'''

# af_nicole
generator = pipeline(
    text, voice='am_eric', #
    speed=1, split_pattern=r'\n+'
)
for i, (gs, ps, audio) in enumerate(generator):
    print(i)  # i => index
    print(gs) # gs => graphemes/text
    print(ps) # ps => phonemes
    sf.write(f'{i}.wav', audio, 24000) # save each audio file

