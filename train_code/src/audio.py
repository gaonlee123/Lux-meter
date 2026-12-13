"""WAV 입출력. 제출 형식: 16 kHz 모노, 입력과 같은 표본 수."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16_000


def read_wav(path: Path) -> np.ndarray:
    """16 kHz WAV를 float32 1차원 배열로 읽는다. 다채널이면 평균해 모노로 만든다."""
    samples, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE:
        raise ValueError(f"16 kHz WAV가 필요합니다 ({rate} Hz): {path}")
    return samples.mean(axis=1) if samples.shape[1] > 1 else samples[:, 0]


def write_wav(path: Path, wave: np.ndarray, subtype: str = "PCM_16") -> None:
    wave = np.nan_to_num(np.asarray(wave, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    wave = np.clip(wave, -1.0, 1.0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wave, SAMPLE_RATE, subtype=subtype)
