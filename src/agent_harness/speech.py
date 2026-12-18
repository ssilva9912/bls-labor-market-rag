"""Speech to text for spoken questions: Whisper on this computer's CPU (the ``voice`` dependency group).

The recording stays on this machine and in memory: it is transcribed and dropped, never saved or sent
anywhere. The text goes back to the question box for the user to check; a misheard state or year would
otherwise get a perfectly verified answer to the wrong question.

The speech model is separate from the chat models. It is never downloaded automatically:

    python -m agent_harness.speech download
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import os
import threading

MODEL = 'base.en'          # SPEECH_MODEL picks another Whisper size, e.g. small.en (slower, more accurate)
SAMPLE_RATE = 16_000
MAX_SECONDS = 90           # the page stops recording at 60
DOWNLOAD = 'python -m agent_harness.speech download'


class SpeechError(Exception):
    """This recording cannot be transcribed; the message says why."""


class SpeechUnavailable(SpeechError):
    """Voice input is not set up on this computer; the message says what to run."""


class Transcriber:
    """Loads the model on first use and transcribes one recording at a time."""

    def __init__(self, model: str | None = None, prompt: str = ''):
        self.model = model or os.getenv('SPEECH_MODEL', '').strip() or MODEL
        self.prompt = prompt
        self.lock = threading.Lock()
        self._whisper = None

    def problem(self) -> str | None:
        """What is missing, or None when voice input is ready. Cheap: it does not load the model."""
        if importlib.util.find_spec('faster_whisper') is None:
            return 'Voice input needs the faster-whisper package. Run: uv sync --group voice'
        from huggingface_hub import try_to_load_from_cache
        if not isinstance(try_to_load_from_cache(f'Systran/faster-whisper-{self.model}', 'model.bin'), str):
            return f'The speech model ({self.model}) is not downloaded. Run: {DOWNLOAD}'
        return None

    def _load(self):
        if self._whisper is None:
            problem = self.problem()
            if problem:
                raise SpeechUnavailable(problem)
            from faster_whisper import WhisperModel
            self._whisper = WhisperModel(self.model, device='cpu', compute_type='int8', local_files_only=True)
        return self._whisper

    def transcribe(self, recording: bytes) -> str:
        """The words in a recording, in any format a browser records (WebM, Ogg, MP4) or WAV."""
        with self.lock:
            whisper = self._load()
            samples = decode(recording)
            if len(samples) > MAX_SECONDS * SAMPLE_RATE:
                raise SpeechError(f'Recordings are limited to {MAX_SECONDS} seconds.')
            # The voice filter drops silence, on which Whisper otherwise invents words.
            segments, _ = whisper.transcribe(samples, language='en', beam_size=5, vad_filter=True,
                                             condition_on_previous_text=False, initial_prompt=self.prompt or None)
            return ' '.join(' '.join(s.text for s in segments).split())


def decode(recording: bytes):
    """16 kHz mono samples. PyAV brings its own FFmpeg, so nothing has to be installed on the system."""
    import av
    from faster_whisper.audio import decode_audio
    try:
        return decode_audio(io.BytesIO(recording), sampling_rate=SAMPLE_RATE)
    except (av.error.FFmpegError, ValueError, IndexError):  # not audio, cut off, or no audio track in it
        raise SpeechError('The recording could not be read. Try again.') from None


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog='python -m agent_harness.speech', description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('download', help='Download the speech model (base.en: about 145 MB), once')
    file = commands.add_parser('transcribe', help='Print the words in an audio file')
    file.add_argument('path')
    args = parser.parse_args(argv)
    speech = Transcriber()
    if args.command == 'download':
        if importlib.util.find_spec('faster_whisper') is None:
            raise SystemExit(speech.problem())
        from faster_whisper import download_model
        print(f'{speech.model}: {download_model(speech.model)}')
        return
    try:
        with open(args.path, 'rb') as audio:
            print(speech.transcribe(audio.read()))
    except SpeechError as exc:
        raise SystemExit(str(exc)) from None


if __name__ == '__main__':
    main()
