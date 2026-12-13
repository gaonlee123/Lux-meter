"""학습 손실 (연구계획 0-5). 모델 출력(복소 스펙트럼·파형)과 clean으로 여러 항을 계산해 가중합한다.

설정 파일 "loss"의 가중치 이름:
  log_mag_l1  log1p(|S|) L1 — 배포 baseline 손실
  mag         압축 크기 |S|^c MSE (c = "compress", 기본 0.3)
  com         압축 복소 스펙트럼(실수·허수) MSE
  pha         위상 손실 IP + GD + IAF (anti-wrapping) — MP-SENet
  con         STFT 일관성: 출력 파형을 다시 STFT한 압축 복소 스펙트럼과의 MSE
  time        파형 L1
  sisdr       음의 SI-SDR
  (metric     PESQ 판별기 가중치 — train.py가 처리)
MP-SENet 원래 가중치: mag 0.9, pha 0.3, com 0.2 (0.1×2), con 0.2 (0.1×2), time 0.2, metric 0.05
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

TERMS = ("log_mag_l1", "mag", "com", "pha", "con", "time", "sisdr")


def compressed_mag(spec, c: float, eps: float = 1e-9):
    """|S|^c. 0 근처 기울기 폭주를 막기 위해 eps를 더한다 (MP-SENet과 같은 방식)."""
    return torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + eps).pow(c)


def phase(spec):
    return torch.atan2(spec.imag + 1e-10, spec.real + 1e-5)


def anti_wrap(x):
    return torch.abs(x - torch.round(x / (2 * math.pi)) * (2 * math.pi))


def phase_loss(ref, est):
    """순시 위상(IP) + 군지연(GD, 주파수 차분) + 순시 각주파수(IAF, 시간 차분). 입력 [B, F, T]."""
    ip = anti_wrap(ref - est).mean()
    gd = anti_wrap(torch.diff(ref, dim=1) - torch.diff(est, dim=1)).mean()
    iaf = anti_wrap(torch.diff(ref, dim=2) - torch.diff(est, dim=2)).mean()
    return ip + gd + iaf


def neg_si_sdr(ref, est, eps: float = 1e-8):
    ref = ref - ref.mean(dim=-1, keepdim=True)
    est = est - est.mean(dim=-1, keepdim=True)
    alpha = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + eps)
    target = alpha * ref
    noise = est - target
    return -(10 * torch.log10(target.pow(2).sum(-1) / (noise.pow(2).sum(-1) + eps) + eps)).mean()


class SELoss:
    def __init__(self, weights: dict, compress: float = 0.3):
        unknown = set(weights) - set(TERMS)
        if unknown:
            raise ValueError(f"알 수 없는 손실 항: {sorted(unknown)} (가능: {TERMS}, metric, compress)")
        self.w = {k: float(v) for k, v in weights.items() if float(v) != 0.0}
        if not self.w:
            raise ValueError("손실 가중치가 하나 이상 필요합니다.")
        self.c = float(compress)

    def __call__(self, model, out: dict, clean_wave, clean_spec):
        """out: {"spec": 복소 스펙트럼, "wave": 파형, (선택) "pha", "mag_c"}. 반환: (총 손실, 항별 값)."""
        w, c, est = self.w, self.c, out["spec"]
        terms = {}
        if "log_mag_l1" in w:
            terms["log_mag_l1"] = F.l1_loss(torch.log1p(est.abs()), torch.log1p(clean_spec.abs()))
        if w.keys() & {"mag", "com", "pha", "con"}:
            mag_r, pha_r = compressed_mag(clean_spec, c), phase(clean_spec)
            mag_e = out["mag_c"] if "mag_c" in out else compressed_mag(est, c)
            pha_e = out["pha"] if "pha" in out else phase(est)
            if "mag" in w:
                terms["mag"] = F.mse_loss(mag_e, mag_r)
            if "pha" in w:
                terms["pha"] = phase_loss(pha_r, pha_e)
            if "com" in w or "con" in w:
                com_e = torch.stack((mag_e * torch.cos(pha_e), mag_e * torch.sin(pha_e)), dim=-1)
            if "com" in w:
                com_r = torch.stack((mag_r * torch.cos(pha_r), mag_r * torch.sin(pha_r)), dim=-1)
                terms["com"] = F.mse_loss(com_e, com_r)
            if "con" in w:
                re = model.spectrum(out["wave"])
                mag_x, pha_x = compressed_mag(re, c), phase(re)
                com_x = torch.stack((mag_x * torch.cos(pha_x), mag_x * torch.sin(pha_x)), dim=-1)
                terms["con"] = F.mse_loss(com_e, com_x)
        if "time" in w:
            terms["time"] = F.l1_loss(out["wave"], clean_wave)
        if "sisdr" in w:
            terms["sisdr"] = neg_si_sdr(clean_wave, out["wave"])
        total = sum(w[k] * v for k, v in terms.items())
        return total, {k: float(v.detach()) for k, v in terms.items()}
