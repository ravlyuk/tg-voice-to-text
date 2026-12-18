import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture
def make_round_video(tmp_path: Path) -> Callable[..., Path]:
    def make(name: str = "round.mp4", *, with_audio: bool = True) -> Path:
        path = tmp_path / name
        command = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=240x240:d=1"]
        if with_audio:
            command += ["-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "aac"]
        command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-shortest", str(path)]
        subprocess.run(command, check=True)
        return path

    return make
