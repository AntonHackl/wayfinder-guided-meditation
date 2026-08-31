from __future__ import annotations

import random
import shutil
import subprocess
from pathlib import Path

from .config import TtsConfig
from .models import MeditationScript


class TtsError(RuntimeError):
    """Raised when optional local audio synthesis cannot complete."""


def _mix_background_music(speech_path: Path, output_path: Path, duration: float, config: TtsConfig) -> float:
    music_dir = Path(__file__).resolve().parents[2] / "sample_music"
    tracks = [path for path in music_dir.iterdir() if path.suffix.lower() == ".mp3"] if music_dir.is_dir() else []
    if not tracks:
        raise TtsError(f"No background-music tracks found in {music_dir}.")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise TtsError("ffmpeg is required to mix background music.")

    mixed_duration = duration + config.music_tail_seconds
    music_track = random.choice(tracks)
    filter_graph = (
        f"[0:a]volume={config.music_volume},atrim=duration={mixed_duration}[music];"
        f"[1:a]apad=pad_dur={config.music_tail_seconds}[speech];"
        "[music][speech]amix=inputs=2:duration=first:dropout_transition=0"
    )
    command = [
        ffmpeg, "-y", "-v", "error", "-stream_loop", "-1", "-i", str(music_track),
        "-i", str(speech_path), "-filter_complex", filter_graph, "-t", str(mixed_duration),
        "-ar", "24000", "-ac", "1", str(output_path),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise TtsError(f"ffmpeg background-music mix failed: {exc.stderr.strip()}") from exc
    return mixed_duration


def synthesize_wav(script: MeditationScript, config: TtsConfig, output_path: Path) -> float:
    try:
        import numpy as np
        import soundfile as sf
        from kokoro import KPipeline
    except ImportError as exc:
        raise TtsError("TTS dependencies are missing; install the project with the [tts] extra.") from exc

    try:
        pipeline = KPipeline(lang_code=config.language_code)
        sample_rate = 24000
        audio_parts: list[object] = []
        for segment in script.segments:
            generated = False
            for _, _, audio in pipeline(segment.text, voice=config.voice, speed=config.speed):
                audio_parts.append(np.asarray(audio, dtype=np.float32))
                generated = True
            if not generated:
                raise TtsError("Kokoro returned no audio for a script segment.")
            pause_samples = round(sample_rate * segment.pause_seconds * config.pause_scale)
            audio_parts.append(np.zeros(pause_samples, dtype=np.float32))
        combined = np.concatenate(audio_parts)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        speech_path = output_path.with_name(f"{output_path.stem}.speech.wav")
        sf.write(speech_path, combined, sample_rate)
        try:
            duration = len(combined) / sample_rate
            music_dir = Path(__file__).resolve().parents[2] / "sample_music"
            has_music = music_dir.is_dir() and any(path.suffix.lower() == ".mp3" for path in music_dir.iterdir())
            if has_music:
                return _mix_background_music(speech_path, output_path, duration, config)
            speech_path.replace(output_path)
            return duration
        finally:
            speech_path.unlink(missing_ok=True)
    except TtsError:
        raise
    except Exception as exc:
        raise TtsError(f"Kokoro synthesis failed: {exc}") from exc
