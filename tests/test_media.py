"""Tests for ffmpeg resolution."""

from pathlib import Path

import pytest

from lecturelens import media


@pytest.fixture(autouse=True)
def clear_cache():
    """Resolution is lru_cached; reset it around each test."""
    media.clear_cache()
    yield
    media.clear_cache()


def test_a_system_ffmpeg_wins(monkeypatch):
    monkeypatch.setattr(media.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    assert media.ffmpeg_path() == "/usr/bin/ffmpeg"


def test_falls_back_to_a_pip_installed_binary(monkeypatch):
    monkeypatch.setattr(media.shutil, "which", lambda name: None)
    assert Path(media.ffmpeg_path()).exists(), "static-ffmpeg should provide one"


def test_missing_everywhere_raises_a_clear_error(monkeypatch):
    import sys

    monkeypatch.setattr(media.shutil, "which", lambda name: None)
    monkeypatch.setitem(sys.modules, "static_ffmpeg", None)
    monkeypatch.setitem(sys.modules, "static_ffmpeg.run", None)
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)

    with pytest.raises(media.FFmpegMissing, match="static-ffmpeg"):
        media.ffmpeg_path()
    assert media.ffmpeg_available() is False


def test_directory_is_the_parent_of_the_binary():
    assert media.ffmpeg_directory() == str(Path(media.ffmpeg_path()).parent)


def test_ffmpeg_is_actually_available_in_this_environment():
    """The Whisper fallback and Phase 2 download both depend on this."""
    assert media.ffmpeg_available()


def test_ffprobe_is_available_because_yt_dlp_requires_it():
    """yt-dlp refuses to post-process without ffprobe, not just ffmpeg."""
    probe = media.ffprobe_path()
    assert probe is not None and Path(probe).exists()


def test_ffmpeg_directory_holds_both_binaries():
    """yt-dlp looks for both in the one directory it is given."""
    directory = Path(media.ffmpeg_directory())
    names = {p.stem for p in directory.iterdir() if p.is_file()}
    assert {"ffmpeg", "ffprobe"} <= names


# --------------------------------------------------------------- audio decoding

def write_wav(path: Path, samples, sample_rate=16000, channels=1, width=2):
    import wave

    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.tobytes())


@pytest.fixture
def tone(tmp_path):
    """A one-second 16 kHz mono sine, already in the target format."""
    import numpy as np

    t = np.linspace(0, 1, 16000, endpoint=False)
    samples = (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16)
    path = tmp_path / "tone.wav"
    write_wav(path, samples)
    return path


def test_already_conformant_wav_is_not_reconverted(tone):
    assert media.to_wav_16k_mono(tone) == tone, "no needless ffmpeg round trip"


def test_decode_returns_float32_in_minus_one_to_one(tone):
    import numpy as np

    samples = media.decode_audio(tone)
    assert samples.dtype == np.dtype("float32")
    assert len(samples) == 16000
    assert -1.0 <= samples.min() and samples.max() <= 1.0


def test_wrong_sample_rate_is_converted(tmp_path):
    """A 44.1 kHz file must come back resampled, not passed through."""
    import numpy as np

    t = np.linspace(0, 1, 44100, endpoint=False)
    samples = (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16)
    path = tmp_path / "high.wav"
    write_wav(path, samples, sample_rate=44100)

    converted = media.to_wav_16k_mono(path, out_dir=tmp_path)
    assert converted != path

    decoded = media.decode_audio(path, out_dir=tmp_path)
    # One second at 16 kHz, give or take a frame of resampler padding.
    assert 15800 <= len(decoded) <= 16200


def test_stereo_is_downmixed_to_mono(tmp_path):
    import numpy as np

    t = np.linspace(0, 1, 16000, endpoint=False)
    mono = (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16)
    stereo = np.repeat(mono, 2)
    path = tmp_path / "stereo.wav"
    write_wav(path, stereo, channels=2)

    decoded = media.decode_audio(path, out_dir=tmp_path)
    assert 15800 <= len(decoded) <= 16200, "should be one mono second, not two"


def test_undecodable_file_raises_a_useful_error(tmp_path):
    path = tmp_path / "broken.wav"
    path.write_bytes(b"this is not audio at all")
    with pytest.raises(RuntimeError, match="could not decode"):
        media.to_wav_16k_mono(path, out_dir=tmp_path)
