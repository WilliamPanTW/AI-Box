import subprocess

'''
### command line to run whisperx diarization
# multiple speaker, chinese chunk_size=6

### install whisperx and huggingface_hub
! conda install git+https://github.com/ifeimi/whisperx.git -q
! conda  install -U huggingface_hub -q

### latest model, need to accept the user agreement: https://huggingface.co/pyannote/speaker-diarization-3.1
speaker-diarization-3.1
'''

def whisperx_diarize(audio_path: str, output_dir: str,
                     model: str = "large-v2", language: str = 'zh', chunk_size: int = 6,
                     hug_token: str = "", initial_prompt: str = ""):
    command = (f"whisperx "
               f"--model {model} "
               f"--diarize --min_speakers=2 --max_speakers=6 "  
               f"--chunk_size {chunk_size} "
               f"--compute_type float32 "  # ["float16", "float32", "int8"]
               f'--hf_token {hug_token} "{audio_path}" '

               # whisper parameters
               f"--temperature 0.1 "
               f"--fp16 False "
               f"--language {language} "
               f'--initial_prompt "{initial_prompt}" '
               f"--condition_on_previous_text False "

               # output
               f'--output_dir "{output_dir}" '
               )
    subprocess.call(command, shell=True)

if __name__ == "__main__":
    demo_audio_path = "bussiness_full.wav"
    whisperx_diarize(demo_audio_path,
                     output_dir="./",
                     model="medium",
                    #  language='zh',
                     language='en',
                     hug_token="None", #pick up in huggingface-cli login  ;verify with hf auth whoami 
                     chunk_size=4,
                    #  initial_prompt=initial_prompt
                     )