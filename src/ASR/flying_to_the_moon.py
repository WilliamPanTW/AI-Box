#pip install moonshine-voice
#moonshine-voice mic --language en
#moonshine-voice mic --language zh
import sys
import time

import sounddevice as sd
from moonshine_voice import MicTranscriber

DEVICE_NAME = "Logi Rally Bar Audio"


def find_input_device(name: str) -> int:
    """Resolve a device index at runtime, since indices shift across reboots."""
    for index, device in enumerate(sd.query_devices()):
        if device["max_input_channels"] > 0 and name in device["name"]:
            return index
    raise RuntimeError(f"No input device matching {name!r}")

# Rewrite the current line in place as the text firms up, then leave it
# behind and start a new one once the line is final.
_state = {"width": 0}


def show_partial(text: str) -> None:
    padding = max(_state["width"] - len(text), 0)
    print(f"\r{text}{' ' * padding}", end="", flush=True)
    _state["width"] = len(text)


def show_final(line) -> None:
    show_partial(line.text)
    _state["width"] = 0
    print()


mic = (MicTranscriber()
       .device(find_input_device(DEVICE_NAME))
       .on_text(show_partial)
       .on_line(show_final))

print("Loading the model...", file=sys.stderr)
mic.load()

print("Listening to the microphone, press Ctrl+C to stop...", file=sys.stderr)
with mic:
    mic.start()
    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        mic.stop()
