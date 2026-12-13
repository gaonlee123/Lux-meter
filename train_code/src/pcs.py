"""PCS (Perceptual Contrast Stretching) 후처리.

Chao et al., "Perceptual Contrast Stretching on Target Feature for Speech Enhancement", Interspeech 2022
(arXiv 2203.17152). 논문과 공개 코드(PCS400)의 설정을 따라 다시 구현했다.

- STFT: n_fft 400, hop 100, Hamming 창 (16 kHz에서 bin 간격 40 Hz)
- bin마다 log1p(|X|)에 γ를 곱한 뒤 되돌린다: |Y| = expm1(γ_k · log1p(|X|)), 위상은 그대로
- γ_k는 청각 중요도(band importance)를 따른다. 400~4400 Hz가 최대값(기본 1.4), 양 끝은 1.0
- gamma 인자를 바꾸면 같은 모양을 선형으로 늘이거나 줄인다: γ_k = 1 + (gamma − 1) · w_k (w_k는 0~1)

음량: PESQ는 내부에서 레벨을 맞추므로 점수에는 영향이 없다. 듣기 편하도록 출력 RMS를 입력과 같게 맞추고
최대값이 0.99를 넘지 않게 줄인다.
"""
from __future__ import annotations

import numpy as np
import torch

N_FFT, HOP = 400, 100
# 기본 γ: baseline 출력에 대해 검증 164개로 고른 값 (2026-11-25, results/S0-3_pcs_sweep).
# 1.6~1.8은 PESQ-WB 차이 0.004 이내로 평탄해서, SI-SDR 손실이 가장 작은 1.6을 골랐다 (논문 값은 1.4).
# 모델이 바뀌면 scripts/sweep_pcs.py로 다시 고른다 (연구계획 0-3).
DEFAULT_GAMMA = 1.6

# PCS400 γ 표 (bin 201개). 원 논문 Table 1의 대역을 STFT bin에 맞춘 값
_PCS400 = np.ones(N_FFT // 2 + 1)
_PCS400[3:5] = 1.070175439
_PCS400[5:8] = 1.182456140
_PCS400[8:10] = 1.287719298
_PCS400[10:110] = 1.4
_PCS400[110:130] = 1.322807018
_PCS400[130:160] = 1.238596491
_PCS400[160:190] = 1.161403509
_PCS400[190:] = 1.077192982
_SHAPE = (_PCS400 - 1.0) / 0.4          # 0~1, 청각 중요도 모양


def gamma_table(gamma: float = DEFAULT_GAMMA) -> np.ndarray:
    """bin별 γ (길이 201). gamma=1.4이면 원래 PCS400 표와 같다."""
    return 1.0 + (float(gamma) - 1.0) * _SHAPE


def pcs(wave: np.ndarray, gamma: float = DEFAULT_GAMMA) -> np.ndarray:
    """파형 하나에 PCS를 적용한다. 길이는 그대로이고 float32를 돌려준다."""
    x = np.asarray(wave, dtype=np.float64)
    n = len(x)
    if n == 0:
        return x.astype(np.float32)
    padded = np.pad(x, (0, max(0, N_FFT + 1 - n)))      # 아주 짧은 입력도 STFT 반사 패딩이 되도록
    t = torch.from_numpy(padded)
    window = torch.hamming_window(N_FFT, periodic=False, dtype=torch.float64)
    spec = torch.stft(t, N_FFT, HOP, N_FFT, window, center=True, return_complex=True)
    g = torch.from_numpy(gamma_table(gamma))[:, None]
    mag = torch.expm1(g * torch.log1p(spec.abs()))
    y = torch.istft(torch.polar(mag, torch.angle(spec)), N_FFT, HOP, N_FFT, window,
                    center=True, length=len(padded)).numpy()[:n]

    rms_in, rms_out = np.sqrt(np.mean(x ** 2)), np.sqrt(np.mean(y ** 2))
    if rms_in > 0 and rms_out > 0:
        y = y * (rms_in / rms_out)
    peak = np.max(np.abs(y))
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y.astype(np.float32)
