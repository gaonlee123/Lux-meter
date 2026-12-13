"""모델 정의 (학습·추론 공용).

모든 모델은 SEModel을 상속하고 다음을 제공한다.
- spectrum(wave)        파형 [B, T] → 복소 스펙트럼 [B, F, T']
- forward(noisy)        복원한 복소 스펙트럼, 또는 {"spec": 복소 스펙트럼, "pha": 위상, "mag_c": 압축 크기} (선택 항목)
- to_wave(spec, length) 복소 스펙트럼 → 파형
- input_norm            None 또는 "rms". "rms"이면 입력 RMS를 1로 맞춰 처리한 뒤 되돌린다 (학습도 같은 방식)

STFT/iSTFT는 autocast(fp16) 안에서도 float32로 계산한다 (stft, istft 함수).

체크포인트 형식
- 배포 baseline(weights/baseline_mask_cnn.pt): MaskCNN의 state_dict만 저장된 파일
- train.py 출력: {"model": 이름, "model_config": {...}, "state_dict": {...}, ...}
load_model()은 두 형식을 모두 읽는다.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def stft(wave, n_fft, hop, window, win_length=None):
    """center=True, reflect 패딩 STFT. autocast 안에서도 float32로 계산한다."""
    with torch.autocast(device_type=wave.device.type, enabled=False):
        return torch.stft(wave.float(), n_fft=n_fft, hop_length=hop, win_length=win_length,
                          window=window.float(), center=True, return_complex=True)


def istft(spec, n_fft, hop, window, length, win_length=None):
    with torch.autocast(device_type=spec.device.type, enabled=False):
        return torch.istft(spec.to(torch.complex64), n_fft=n_fft, hop_length=hop, win_length=win_length,
                           window=window.float(), center=True, length=length)


class SEModel(nn.Module):
    """음성 향상 모델 공통 부분: 입력 정규화와 enhance()."""

    input_norm: str | None = None

    def norm_factor(self, noisy):
        """입력에 곱할 값 [B, 1]. input_norm이 "rms"이면 입력 RMS가 1이 되게 한다."""
        if self.input_norm == "rms":
            return torch.rsqrt(noisy.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-10))
        return torch.ones_like(noisy[..., :1])

    def enhance(self, noisy):
        """noisy 파형 [B, T] → 복원 파형 [B, T]."""
        f = self.norm_factor(noisy)
        out = self(noisy * f)
        spec = out["spec"] if isinstance(out, dict) else out
        return self.to_wave(spec, noisy.shape[-1]) / f


class MaskCNN(SEModel):
    """배포 예제 모델: STFT → log1p(|Y|) → Conv1d 3층 → Sigmoid 마스크 → noisy 위상으로 iSTFT."""

    def __init__(self, n_fft=512, hop=128, hidden_channels=(64, 64), kernel_sizes=(5, 3, 1)):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        bins = n_fft // 2 + 1
        c1, c2 = hidden_channels
        k1, k2, k3 = kernel_sizes
        self.mask_net = nn.Sequential(
            nn.Conv1d(bins, c1, kernel_size=k1, padding=k1 // 2),
            nn.ReLU(),
            nn.Conv1d(c1, c2, kernel_size=k2, padding=k2 // 2),
            nn.ReLU(),
            nn.Conv1d(c2, bins, kernel_size=k3, padding=k3 // 2),
            nn.Sigmoid(),
        )
        self.register_buffer("window", torch.hann_window(n_fft))

    def spectrum(self, wave):
        return stft(wave, self.n_fft, self.hop, self.window)

    def forward(self, noisy):
        spectrum = self.spectrum(noisy)               # [B, F, T] 복소수
        mask = self.mask_net(torch.log1p(spectrum.abs()))
        return mask * spectrum

    def to_wave(self, spectrum, length):
        return istft(spectrum, self.n_fft, self.hop, self.window, length)


def available_models() -> dict:
    """설정 파일의 "model" 이름 → 모델 클래스. (mpsenet.py가 이 파일을 import하므로 여기서 늦게 불러온다)"""
    from .mpsenet import MPSENet
    return {"mask_cnn": MaskCNN, "mp_senet": MPSENet}


def build_model(name: str, config: dict | None = None) -> nn.Module:
    models = available_models()
    if name not in models:
        raise ValueError(f"알 수 없는 모델 '{name}'. 사용 가능: {sorted(models)}")
    return models[name](**(config or {}))


def save_checkpoint(path: Path, model_name: str, model_config: dict, model: nn.Module, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model": model_name, "model_config": model_config,
                "state_dict": model.state_dict(), **extra}, tmp)
    tmp.replace(path)


def load_model(path: Path, device="cpu", model_name: str | None = None,
               model_config: dict | None = None) -> nn.Module:
    """체크포인트를 읽어 eval 모드 모델을 돌려준다. 순수 state_dict이면 model_name(기본 mask_cnn)을 쓴다."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "state_dict" in ckpt and "model" in ckpt:
        model = build_model(ckpt["model"], ckpt.get("model_config"))
        state = ckpt["state_dict"]
    else:
        model = build_model(model_name or "mask_cnn", model_config)
        state = ckpt
    model.load_state_dict(state)
    return model.to(device).eval()
