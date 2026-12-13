"""PESQ 예측 판별기 (MetricGAN 계열, CMGAN·MP-SENet과 같은 구조).

판별기는 (clean 압축 크기, 추정 압축 크기)를 받아 정규화 PESQ-WB ((PESQ − 1) / 3.5, 0~1)를 예측하도록 학습하고,
음성 향상 모델은 판별기 출력이 1(최고 점수)이 되도록 학습한다 (train.py, loss.metric > 0일 때).
참고: Fu et al. 2019 (MetricGAN), Cao et al. 2022 (CMGAN, MIT), Lu et al. 2023 (MP-SENet, MIT).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm

from .metrics import pesq_many


class LearnableSigmoid1d(nn.Module):
    def __init__(self, in_features: int, beta: float = 1.0):
        super().__init__()
        self.beta = beta
        self.slope = nn.Parameter(torch.ones(in_features))

    def forward(self, x):
        return self.beta * torch.sigmoid(self.slope * x)


class MetricDiscriminator(nn.Module):
    def __init__(self, dim: int = 16, in_channel: int = 2):
        super().__init__()
        layers, ch = [], in_channel
        for mult in (1, 2, 4, 8):
            layers += [spectral_norm(nn.Conv2d(ch, dim * mult, (4, 4), (2, 2), (1, 1), bias=False)),
                       nn.InstanceNorm2d(dim * mult, affine=True), nn.PReLU(dim * mult)]
            ch = dim * mult
        layers += [nn.AdaptiveMaxPool2d(1), nn.Flatten(),
                   spectral_norm(nn.Linear(dim * 8, dim * 4)), nn.Dropout(0.3), nn.PReLU(dim * 4),
                   spectral_norm(nn.Linear(dim * 4, 1)), LearnableSigmoid1d(1)]
        self.layers = nn.Sequential(*layers)

    def forward(self, ref_mag, est_mag):
        """[B, F, T] 두 개 → [B] (0~1)."""
        return self.layers(torch.stack((ref_mag, est_mag), dim=1)).flatten()


def pesq_targets(clean, est, executor=None):
    """배치의 정규화 PESQ-WB 목표값 [B]. 하나라도 계산에 실패하면 None (MP-SENet과 같이 그 배치는 건너뜀)."""
    c = clean.detach().float().cpu().numpy()
    e = est.detach().float().cpu().numpy()
    scores = pesq_many(c, e, executor)
    if np.isnan(scores).any():
        return None
    return torch.from_numpy(((scores - 1.0) / 3.5).astype(np.float32))
