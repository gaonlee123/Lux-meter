"""학습·검증 데이터.

- load_split(): 배포 폴더의 samples.csv와 WAV를 읽어 [N, 2(noisy, clean), T] 배열로 돌려준다.
  처음 한 번 cache_dir에 .npy로 저장한다 (배포 노트북의 .waveform_cache와 같은 이름·형식이라 그대로 재사용 가능).
- PairedSpeech: 원래 (noisy, clean) 쌍 (검증·평가용)
- RemixSpeech: 학습용 동적 혼합. 잡음 = noisy − clean (이 데이터는 정확히 더해져 있음, 자료조사 2절)
데이터 폴더는 읽기만 한다.
"""
from __future__ import annotations

from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset
from tqdm import tqdm

from .audio import SAMPLE_RATE, read_wav


def load_split(data_root: Path, split: str, cache_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    data_root, cache_dir = Path(data_root), Path(cache_dir)
    manifest_bytes = (data_root / split / "samples.csv").read_bytes()
    manifest = pd.read_csv(BytesIO(manifest_bytes), encoding="utf-8-sig")
    if manifest.empty or manifest.segment_id.duplicated().any():
        raise ValueError(f"{split} manifest를 확인하세요.")
    lengths = manifest["num_samples"]
    n = int(lengths.iloc[0])
    if not lengths.eq(n).all():
        raise ValueError(f"{split}: 모든 파형의 표본 수가 같아야 합니다.")

    key = sha256(manifest_bytes).hexdigest()[:20]
    cache_path = cache_dir / f"{split}_v1_{SAMPLE_RATE}_{key}.npy"
    shape = (len(manifest), 2, n)
    waves = None
    if cache_path.is_file():
        try:
            waves = np.load(cache_path, allow_pickle=False)
            if waves.shape != shape or waves.dtype != np.float32:
                waves = None
        except (OSError, ValueError, EOFError):
            waves = None
    if waves is None:
        waves = np.empty(shape, dtype=np.float32)
        for i, row in enumerate(tqdm(manifest.itertuples(index=False),
                                     total=len(manifest), desc=f"{split}: WAV 읽기")):
            waves[i, 0] = read_wav(data_root / row.noisy_path)
            waves[i, 1] = read_wav(data_root / row.clean_path)
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(cache_path.stem + ".tmp.npy")
        np.save(tmp, waves, allow_pickle=False)
        tmp.replace(cache_path)
    return manifest, waves


class PairedSpeech(Dataset):
    """원래 (noisy, clean) 쌍. 길이 3초 그대로."""

    def __init__(self, data_root: Path, split: str, cache_dir: Path):
        self.manifest, waves = load_split(data_root, split, cache_dir)
        self.waveforms = torch.from_numpy(waves)

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, index):
        noisy, clean = self.waveforms[index]
        return noisy, clean


class RemixSpeech(Dataset):
    """학습용 동적 혼합: 매 표본마다 clean 하나와 잡음 하나를 골라 정한 SNR로 다시 섞는다.

    설정 (DEFAULTS):
      segment       자를 길이(표본 수). None이면 3초 전체
      remix_prob    다른 파일의 잡음을 쓸 확률. 0이면 원래 쌍 그대로 (속도 변형이 없을 때)
      snr           "original": 학습셋 목표 SNR 분포(0/5/10/15 dB)에서 뽑음, "uniform": snr_range에서 균등
      snr_range     [최소, 최대] dB ("uniform"일 때)
      gain_db       [최소, 최대] 전체 음량 변화 (noisy와 clean에 같이 적용, 최대값은 0.99로 제한)
      speed         [최소, 최대] clean 속도 변형 배율 (예: [0.9, 1.1]). None이면 끔
      noise_balance 0이면 잡음 파일을 균등하게, 1이면 잡음 종류별로 균등하게 뽑음 (0~1)
      epoch_size    epoch당 표본 수. None이면 학습 파일 수
      exclude_noise_codes  잡음으로 쓰지 않을 noise_code 목록 (처음 보는 잡음 일반화 측정용, remix_prob 1.0 필요)
    난수는 torch 난수만 쓴다 (seed·DataLoader 작업 프로세스별 seed가 그대로 적용됨).
    """

    DEFAULTS = {"segment": None, "remix_prob": 1.0, "snr": "original", "snr_range": [-5.0, 20.0],
                "gain_db": [0.0, 0.0], "speed": None, "noise_balance": 0.0, "epoch_size": None,
                "exclude_noise_codes": [], "extra_noise_path": None, "extra_noise_prob": 0.0}

    def __init__(self, manifest: pd.DataFrame, waves: np.ndarray, cfg: dict | None = None):
        cfg = dict(cfg or {})
        unknown = set(cfg) - set(self.DEFAULTS)
        if unknown:
            raise ValueError(f"알 수 없는 data 설정: {sorted(unknown)}")
        self.cfg = {**self.DEFAULTS, **cfg}
        if self.cfg["snr"] not in ("original", "uniform"):
            raise ValueError("data.snr은 'original' 또는 'uniform'이어야 합니다.")
        self.clean = waves[:, 1]
        self.noise = waves[:, 0] - waves[:, 1]
        self.length = waves.shape[-1]
        seg = self.cfg["segment"]
        if seg is not None and not 0 < int(seg) <= self.length:
            raise ValueError(f"segment는 1~{self.length} 사이여야 합니다.")
        self.snrs = manifest["target_snr_db"].to_numpy(dtype=np.float64)
        counts = manifest["noise_category"].map(manifest["noise_category"].value_counts())
        weights = counts.to_numpy(dtype=np.float64) ** (-float(self.cfg["noise_balance"]))
        excluded = manifest["noise_code"].isin(self.cfg["exclude_noise_codes"]).to_numpy()
        if excluded.any() and self.cfg["remix_prob"] < 1.0:
            raise ValueError("exclude_noise_codes는 remix_prob 1.0에서만 쓸 수 있습니다 (원래 쌍의 잡음이 섞이므로).")
        weights[excluded] = 0.0
        self.noise_weights = torch.from_numpy(weights / weights.sum())
        # 외부 잡음 풀 (scripts/prepare_external_noise.py가 만든 npz의 train_clips). 꺼져 있으면 기존 동작 그대로
        self.extra = None
        if self.cfg["extra_noise_path"] and self.cfg["extra_noise_prob"] > 0:
            self.extra = np.load(self.cfg["extra_noise_path"])["train_clips"].astype(np.float32)  # npz는 float16으로 줄여 저장해도 됨

    def __len__(self):
        return int(self.cfg["epoch_size"] or len(self.clean))

    @staticmethod
    def _uniform(lo, hi) -> float:
        return float(lo) + (float(hi) - float(lo)) * torch.rand(()).item()

    @staticmethod
    def _crop(x: np.ndarray, length: int, offset: int | None = None) -> tuple[np.ndarray, int]:
        if len(x) >= length:
            if offset is None:
                offset = int(torch.randint(0, len(x) - length + 1, ()).item())
            return x[offset:offset + length], offset
        pad = length - len(x)
        left = int(torch.randint(0, pad + 1, ()).item())
        return np.pad(x, (left, pad - left)), 0

    def __getitem__(self, index):
        c = self.cfg
        i = index % len(self.clean)
        clean = self.clean[i]

        perturbed = False
        if c["speed"]:
            factor = self._uniform(*c["speed"])
            if abs(factor - 1.0) > 1e-3:
                frac = Fraction(factor).limit_denominator(20)       # 속도 f배 → 길이 1/f배
                clean = resample_poly(clean, frac.denominator, frac.numerator).astype(np.float32)
                perturbed = True

        remix = torch.rand(()).item() < c["remix_prob"]
        use_extra = self.extra is not None and torch.rand(()).item() < c["extra_noise_prob"]
        remix = remix or use_extra
        if use_extra:
            noise = self.extra[int(torch.randint(0, len(self.extra), ()).item())]
        else:
            j = int(torch.multinomial(self.noise_weights, 1).item()) if remix else i
            noise = self.noise[j]

        if remix or perturbed:
            if c["snr"] == "original":
                snr = self.snrs[int(torch.randint(0, len(self.snrs), ()).item())]
            else:
                snr = self._uniform(*c["snr_range"])
            p_clean = float(np.mean(clean.astype(np.float64) ** 2))     # 원래 데이터처럼 3초 전체 기준 SNR
            p_noise = float(np.mean(noise.astype(np.float64) ** 2))
            scale = np.sqrt(p_clean / (p_noise * 10 ** (snr / 10))) if p_noise > 1e-12 else 0.0
        else:
            scale = 1.0

        length = int(c["segment"] or self.length)
        clean_seg, offset = self._crop(clean, length)
        noise_seg, _ = self._crop(noise, length, offset=None if (remix or perturbed) else offset)
        noisy = clean_seg + scale * noise_seg

        gain = 10 ** (self._uniform(*c["gain_db"]) / 20)
        peak = float(np.max(np.abs(noisy))) * gain
        if peak > 0.99:
            gain *= 0.99 / peak
        return (torch.from_numpy((noisy * gain).astype(np.float32)),
                torch.from_numpy((clean_seg * gain).astype(np.float32)))
