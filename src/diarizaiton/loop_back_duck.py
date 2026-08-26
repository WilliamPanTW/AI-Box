import inspect
import logging
import os
import sys
import threading
import traceback
from contextlib import contextmanager
from queue import SimpleQueue

import huggingface_hub
import torch

# PyTorch >= 2.6 defaults torch.load to weights_only=True, but pyannote's
# checkpoints (loaded via pytorch_lightning) contain omegaconf config
# objects that require weights_only=False. Safe here since the checkpoints
# come straight from pyannote's official gated Hugging Face repos.
_orig_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    if kwargs.get("weights_only") is not False:
        kwargs["weights_only"] = False
    return _orig_torch_load(*args, **kwargs)


torch.load = _torch_load_compat

# pyannote.audio 3.4.0 (used by diart) still calls
# huggingface_hub.hf_hub_download(..., use_auth_token=...), but
# huggingface_hub >= 1.0 dropped that kwarg in favor of `token`.
# Patch it here instead of downgrading huggingface_hub, since other
# tools in this project need huggingface_hub>=1.5 (transformers).
_orig_hf_hub_download = huggingface_hub.hf_hub_download


def _hf_hub_download_compat(*args, **kwargs):
    if "use_auth_token" in kwargs:
        kwargs["token"] = kwargs.pop("use_auth_token")
    return _orig_hf_hub_download(*args, **kwargs)


huggingface_hub.hf_hub_download = _hf_hub_download_compat

# speechbrain's LazyModule.ensure_module tries to bail out when it detects
# it's being triggered from within `inspect.py` (e.g. pytorch_lightning's
# is_scripting check walks the stack via inspect.stack()), but its guard
# checks `filename.endswith("/inspect.py")`, which never matches on Windows
# where filenames use backslashes. That lets the bail-out guard fall
# through into actually importing optional lazy submodules (e.g.
# speechbrain.integrations.k2_fsa), which raises ImportError if the
# optional dependency (k2) isn't installed. Patch the check to be
# cross-platform instead of installing unrelated optional dependencies.
import speechbrain.utils.importutils as _sb_importutils

_orig_ensure_module = _sb_importutils.LazyModule.ensure_module


def _ensure_module_compat(self, stacklevel):
    try:
        importer_frame = inspect.getframeinfo(sys._getframe(stacklevel + 1))
    except AttributeError:
        importer_frame = None

    if importer_frame is not None and os.path.basename(
        importer_frame.filename
    ) == "inspect.py":
        raise AttributeError()

    return _orig_ensure_module(self, stacklevel)


_sb_importutils.LazyModule.ensure_module = _ensure_module_compat

import diart.operators as dops
import numpy as np
import rx.operators as ops
import soundcard as sc
import whisper_timestamped as whisper
from diart import SpeakerDiarization, SpeakerDiarizationConfig
from diart.sources import AudioSource
from pyannote.core import Annotation, SlidingWindowFeature, SlidingWindow, Segment


class LoopbackAudioSource(AudioSource):
    """Audio source that captures whatever is currently being played on the
    computer (WASAPI loopback) instead of a microphone.

    Parameters
    ----------
    block_duration: float
        Duration of each emitted chunk in seconds. Defaults to 0.5 seconds.
    sample_rate: int
        Sample rate of the chunks emitted. Defaults to 16000.
    speaker: str, optional
        Name (or partial name) of the playback device to capture from.
        If None, uses the system's default speaker/output device.
    """

    def __init__(
        self,
        block_duration: float = 0.5,
        sample_rate: int = 16000,
        speaker: str = None,
    ):
        speaker_name = speaker or sc.default_speaker().name
        self._mic = sc.get_microphone(id=speaker_name, include_loopback=True)
        super().__init__(f"loopback_device:{speaker_name}", sample_rate)
        self.block_size = int(np.rint(block_duration * sample_rate))
        self._queue = SimpleQueue()
        self._closed = False
        # Capture runs on its own thread so it keeps polling the WASAPI
        # buffer in real time, independent of how long the downstream
        # diarization/transcription pipeline takes to process each chunk
        # (rx runs subscribers synchronously on the calling thread, so
        # without this, capture would stall behind Whisper and the
        # loopback buffer would overflow -> "data discontinuity" warnings).
        self._capture_thread = threading.Thread(
            target=self._capture_loop, daemon=True
        )

    def _capture_loop(self):
        with self._mic.recorder(
            samplerate=self.sample_rate, channels=1, blocksize=self.block_size
        ) as rec:
            while not self._closed:
                try:
                    # shape (frames, 1) -> (1, frames) to match diart's convention
                    samples = rec.record(numframes=self.block_size)
                except BaseException as e:
                    self._queue.put_nowait(e)
                    return
                self._queue.put_nowait(samples.T)

    def read(self):
        self._capture_thread.start()
        while not self._closed:
            item = self._queue.get()
            if isinstance(item, BaseException):
                self.stream.on_error(item)
                break
            self.stream.on_next(item)
        self.stream.on_completed()

    def close(self):
        self._closed = True


def concat(chunks, collar=0.05):
    """
    Concatenate predictions and audio
    given a list of `(diarization, waveform)` pairs
    and merge contiguous single-speaker regions
    with pauses shorter than `collar` seconds.
    """
    first_annotation = chunks[0][0]
    first_waveform = chunks[0][1]
    annotation = Annotation(uri=first_annotation.uri)
    data = []
    for ann, wav in chunks:
        annotation.update(ann)
        data.append(wav.data)
    annotation = annotation.support(collar)
    window = SlidingWindow(
        first_waveform.sliding_window.duration,
        first_waveform.sliding_window.step,
        first_waveform.sliding_window.start,
    )
    data = np.concatenate(data, axis=0)
    return annotation, SlidingWindowFeature(data, window)


def format_transcription(transcription):
    """
    Unify a speaker-aware transcription represented as
    a list of `(speaker: int, text: str)` pairs
    into plain "Person N: text" lines.
    """
    result = []
    for speaker, text in transcription:
        if speaker == -1:
            result.append(text)
        else:
            result.append(f"Person {speaker}: {text}")
    return "\n".join(result)

@contextmanager
def suppress_stdout():
    # Auxiliary function to suppress Whisper logs (it is quite verbose)
    # All credit goes to: https://thesmithfam.org/blog/2012/10/25/temporarily-suppress-console-output-in-python/
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout


class WhisperTranscriber:
    def __init__(self, model="small", device=None):
        self.model = whisper.load_model(model, device=device)
        self._buffer = ""

    def transcribe(self, waveform):
        """Transcribe audio using Whisper"""
        # Pad/trim audio to fit 30 seconds as required by Whisper
        audio = waveform.data.astype("float32").reshape(-1)
        audio = whisper.pad_or_trim(audio)

        # Transcribe the given audio while suppressing logs
        with suppress_stdout():
            transcription = whisper.transcribe(
                self.model,
                audio,
                # We use past transcriptions to condition the model
                initial_prompt=self._buffer,
                verbose=True  # to avoid progress bar
            )

        return transcription

    def identify_speakers(self, transcription, diarization, time_shift):
        """Iterate over transcription segments to assign speakers"""
        speaker_captions = []
        for segment in transcription["segments"]:

            # Crop diarization to the segment timestamps
            start = time_shift + segment["words"][0]["start"]
            end = time_shift + segment["words"][-1]["end"]
            dia = diarization.crop(Segment(start, end))

            # Assign a speaker to the segment based on diarization
            speakers = dia.labels()
            num_speakers = len(speakers)
            if num_speakers == 0:
                # No speakers were detected
                caption = (-1, segment["text"])
            elif num_speakers == 1:
                # Only one speaker is active in this segment
                spk_id = int(speakers[0].split("speaker")[1])
                caption = (spk_id, segment["text"])
            else:
                # Multiple speakers, select the one that speaks the most
                max_speaker = int(np.argmax([
                    dia.label_duration(spk) for spk in speakers
                ]))
                caption = (max_speaker, segment["text"])
            speaker_captions.append(caption)

        return speaker_captions

    def __call__(self, diarization, waveform):
        # Step 1: Transcribe
        transcription = self.transcribe(waveform)
        # Update transcription buffer
        self._buffer += transcription["text"]
        # The audio may not be the beginning of the conversation
        time_shift = waveform.sliding_window.start
        # Step 2: Assign speakers
        speaker_transcriptions = self.identify_speakers(transcription, diarization, time_shift)
        return speaker_transcriptions


# Suppress whisper-timestamped warnings for a clean output
logging.getLogger("whisper_timestamped").setLevel(logging.ERROR)

# If you have a GPU, you can also set device=torch.device("cuda")
config = SpeakerDiarizationConfig(
    duration=5,
    step=0.5,
    latency="min",
    tau_active=0.5,
    rho_update=0.1,
    delta_new=0.57
)
dia = SpeakerDiarization(config)
source = LoopbackAudioSource(block_duration=0.5, sample_rate=config.sample_rate)

# If you have a GPU, you can also set device="cuda"
asr = WhisperTranscriber(model="small")

# Split the stream into 2s chunks for transcription
transcription_duration = 2
# Apply models in batches for better efficiency
batch_size = int(transcription_duration // config.step)

# Chain of operations to apply on the stream of loopback (system playback) audio
source.stream.pipe(
    # Format audio stream to sliding windows of 5s with a step of 500ms
    dops.rearrange_audio_stream(
        config.duration, config.step, config.sample_rate
    ),
    # Wait until a batch is full
    # The output is a list of audio chunks
    ops.buffer_with_count(count=batch_size),
    # Obtain diarization prediction
    # The output is a list of pairs `(diarization, audio chunk)`
    ops.map(dia),
    # Concatenate 500ms predictions/chunks to form a single 2s chunk
    ops.map(concat),
    # Ignore this chunk if it does not contain speech
    ops.filter(lambda ann_wav: ann_wav[0].get_timeline().duration() > 0),
    # Obtain speaker-aware transcriptions
    # The output is a list of pairs `(speaker: int, caption: str)`
    ops.starmap(asr),
    # Format transcriptions as "Person N: text" lines
    ops.map(format_transcription),
).subscribe(
    on_next=print,
    on_error=lambda _: traceback.print_exc()  # print stacktrace if error
)

print("Listening to system playback (loopback)...")
source.read()
