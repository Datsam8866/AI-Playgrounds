from pathlib import Path
from tempfile import TemporaryDirectory

from .common import command


class Transcriber:
    def __init__(self, model_path, config, ffmpeg, temp_directory):
        self.model_path = model_path
        self.config = config
        self.ffmpeg = ffmpeg
        self.temp_directory = temp_directory
        self.model = None

    def run(self, source):
        import numpy

        if self.model is None:
            from faster_whisper import WhisperModel

            self.model = WhisperModel(
                str(self.model_path), device=self.config["device"],
                compute_type=self.config["compute_type"], local_files_only=True,
            )
        with TemporaryDirectory(dir=self.temp_directory, prefix="speech-") as directory:
            pcm = Path(directory) / "audio.f32"
            command(
                self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                "-i", source, "-vn", "-af", "aresample=16000:async=1:first_pts=0",
                "-ac", 1, "-c:a", "pcm_f32le", "-f", "f32le", pcm,
            )
            audio = numpy.fromfile(pcm, dtype="<f4")
        segments, _ = self.model.transcribe(
            audio, language=self.config["language"], vad_filter=True, beam_size=3,
        )
        return [
            {"start": segment.start, "end": segment.end, "text": segment.text.strip()}
            for segment in segments if segment.text.strip()
        ]
