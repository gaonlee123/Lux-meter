"""MP-SENet: 압축 크기 마스크와 위상을 병렬로 추정하는 음성 향상 모델 (연구계획 S2-A).

Lu, Ai, Ling, "MP-SENet: A Speech Enhancement Model with Parallel Denoising of Magnitude and Phase Spectra",
Interspeech 2023 (arXiv 2305.13686), 확장판 arXiv 2308.08926.
공식 코드 github.com/yxlu-0102/MP-SENet (MIT 라이선스)의 구조를 이 저장소의 SEModel 인터페이스에 맞춰 다시 구현했다.

구조 (n_fft 400 → 201 bin, hop 100, 압축 지수 0.3)
  입력       압축 크기 |Y|^0.3 과 위상 ∠Y → [B, 2, T, 201]  (입력 파형은 RMS 1로 정규화, input_norm="rms")
  인코더     1×1 conv → DenseBlock (dilation 1·2·4·8, 과거 쪽만 채우는 시간 패딩) → (1,3) stride 2 conv → [B, C, T, 101]
  TS 블록×4  시간축 Transformer → 주파수축 Transformer. 각 Transformer: LayerNorm·다중 헤드 어텐션·양방향 GRU FFN
  크기 디코더 DenseBlock → 부화소 업샘플(101→202) → (1,2) conv(→201) → 학습형 시그모이드(0~beta) → 압축 크기에 곱함
  위상 디코더 DenseBlock → 부화소 업샘플 → 실수부·허수부 (1,2) conv → atan2
  출력       |S|^(1/0.3)·e^{jθ} → iSTFT

공식 코드와의 차이
  - 공식 코드의 Transformer는 batch_first 기본값(False) 때문에 "시간" 블록이 (배치×주파수) 축을, "주파수" 블록이
    (배치×시간) 축을 따라 계산한다 (학습 때 배치 안의 서로 다른 음성이 섞임). 기본값 axis_layout="intended"는
    이름대로 시간축·주파수축을 따라 계산한다. 공식 가중치를 그대로 쓰려면 axis_layout="official".
  - 모듈 이름과 파라미터 모양은 공식 코드와 같다 (공식 generator state_dict를 그대로 불러올 수 있음).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .model import SEModel, istft, stft


class LearnableSigmoid2d(nn.Module):
    """beta · sigmoid(slope · x). slope는 주파수 bin마다 하나 ([F, 1])."""

    def __init__(self, in_features: int, beta: float = 2.0):
        super().__init__()
        self.beta = beta
        self.slope = nn.Parameter(torch.ones(in_features, 1))

    def forward(self, x):
        return self.beta * torch.sigmoid(self.slope * x)


class SPConvTranspose2d(nn.Module):
    """부화소(sub-pixel) 업샘플: 채널을 r배로 늘린 conv 출력을 주파수 축으로 재배열해 주파수를 r배로 늘린다."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size, r: int = 1):
        super().__init__()
        self.pad1 = nn.ConstantPad2d((1, 1, 0, 0), value=0.0)
        self.out_channels = out_channels
        self.conv = nn.Conv2d(in_channels, out_channels * r, kernel_size=kernel_size, stride=(1, 1))
        self.r = r

    def forward(self, x):
        out = self.conv(self.pad1(x))
        b, ch, t, f = out.shape
        out = out.view(b, self.r, ch // self.r, t, f).permute(0, 2, 3, 4, 1)
        return out.contiguous().view(b, ch // self.r, t, f * self.r)


class DenseBlock(nn.Module):
    """dilation 1·2·4·8 합성곱 4층. 각 층은 앞 층 출력을 모두 이어 붙인 것을 입력으로 받는다.
    시간축은 과거 쪽(위)만 dilation만큼 채워 길이를 유지하고, 주파수축은 양쪽을 1씩 채운다."""

    def __init__(self, channels: int, kernel_size=(2, 3), depth: int = 4):
        super().__init__()
        self.depth = depth
        self.dense_block = nn.ModuleList()
        for i in range(depth):
            dil = 2 ** i
            self.dense_block.append(nn.Sequential(
                nn.ConstantPad2d((1, 1, dil, 0), value=0.0),      # (주파수 왼, 주파수 오른, 시간 과거, 시간 미래)
                nn.Conv2d(channels * (i + 1), channels, kernel_size, dilation=(dil, 1)),
                nn.InstanceNorm2d(channels, affine=True),
                nn.PReLU(channels),
            ))

    def forward(self, x):
        skip = x
        for layer in self.dense_block:
            x = layer(skip)
            skip = torch.cat([x, skip], dim=1)
        return x


class DenseEncoder(nn.Module):
    def __init__(self, channels: int, in_channel: int = 2):
        super().__init__()
        self.dense_conv_1 = nn.Sequential(nn.Conv2d(in_channel, channels, (1, 1)),
                                          nn.InstanceNorm2d(channels, affine=True), nn.PReLU(channels))
        self.dense_block = DenseBlock(channels, depth=4)
        self.dense_conv_2 = nn.Sequential(nn.Conv2d(channels, channels, (1, 3), (1, 2), padding=(0, 1)),
                                          nn.InstanceNorm2d(channels, affine=True), nn.PReLU(channels))

    def forward(self, x):                      # [B, 2, T, F] → [B, C, T, F//2 + 1]
        return self.dense_conv_2(self.dense_block(self.dense_conv_1(x)))


class MaskDecoder(nn.Module):
    def __init__(self, channels: int, n_freq: int, beta: float, out_channel: int = 1):
        super().__init__()
        self.dense_block = DenseBlock(channels, depth=4)
        self.mask_conv = nn.Sequential(
            SPConvTranspose2d(channels, channels, (1, 3), 2),
            nn.InstanceNorm2d(channels, affine=True),
            nn.PReLU(channels),
            nn.Conv2d(channels, out_channel, (1, 2)),
        )
        self.lsigmoid = LearnableSigmoid2d(n_freq, beta=beta)

    def forward(self, x):                      # → 마스크 [B, F, T], 범위 (0, beta)
        x = self.mask_conv(self.dense_block(x))
        return self.lsigmoid(x.permute(0, 3, 2, 1).squeeze(-1))


class PhaseDecoder(nn.Module):
    def __init__(self, channels: int, out_channel: int = 1):
        super().__init__()
        self.dense_block = DenseBlock(channels, depth=4)
        self.phase_conv = nn.Sequential(SPConvTranspose2d(channels, channels, (1, 3), 2),
                                        nn.InstanceNorm2d(channels, affine=True), nn.PReLU(channels))
        self.phase_conv_r = nn.Conv2d(channels, out_channel, (1, 2))
        self.phase_conv_i = nn.Conv2d(channels, out_channel, (1, 2))

    def forward(self, x):                      # → 위상 [B, F, T] (라디안)
        x = self.phase_conv(self.dense_block(x))
        pha = torch.atan2(self.phase_conv_i(x).float(), self.phase_conv_r(x).float())
        return pha.permute(0, 3, 2, 1).squeeze(-1)


class FFN(nn.Module):
    """양방향 GRU (은닉 2·d) → LeakyReLU → Linear(4·d → d)."""

    def __init__(self, d_model: int, bidirectional: bool = True, dropout: float = 0.0, batch_first: bool = True):
        super().__init__()
        self.gru = nn.GRU(d_model, d_model * 2, 1, bidirectional=bidirectional, batch_first=batch_first)
        self.linear = nn.Linear(d_model * 2 * (2 if bidirectional else 1), d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        self.gru.flatten_parameters()
        x, _ = self.gru(x)
        return self.linear(self.dropout(F.leaky_relu(x)))


class TransformerBlock(nn.Module):
    """LayerNorm → 어텐션 → 잔차, LayerNorm → GRU FFN → 잔차, 마지막 LayerNorm."""

    def __init__(self, d_model: int, n_heads: int, bidirectional: bool = True, dropout: float = 0.0,
                 batch_first: bool = True):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=batch_first)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model, bidirectional=bidirectional, batch_first=batch_first)
        self.dropout2 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x):
        xt = self.norm1(x)
        xt, _ = self.attention(xt, xt, xt, need_weights=False)
        x = x + self.dropout1(xt)
        x = x + self.dropout2(self.ffn(self.norm2(x)))
        return self.norm3(x)


class TSTransformerBlock(nn.Module):
    """시간축 Transformer → 주파수축 Transformer (각각 바깥 잔차 포함). 입력·출력 [B, C, T, F]."""

    def __init__(self, channels: int, n_heads: int = 4, batch_first: bool = True):
        super().__init__()
        self.time_transformer = TransformerBlock(channels, n_heads, batch_first=batch_first)
        self.freq_transformer = TransformerBlock(channels, n_heads, batch_first=batch_first)

    def forward(self, x):
        b, c, t, f = x.shape
        x = x.permute(0, 3, 2, 1).contiguous().view(b * f, t, c)
        x = self.time_transformer(x) + x
        x = x.view(b, f, t, c).permute(0, 2, 1, 3).contiguous().view(b * t, f, c)
        x = self.freq_transformer(x) + x
        return x.view(b, t, f, c).permute(0, 3, 1, 2)


class MPSENet(SEModel):
    input_norm = "rms"

    def __init__(self, n_fft: int = 400, hop: int = 100, win: int = 400, compress: float = 0.3,
                 channels: int = 64, num_blocks: int = 4, n_heads: int = 4, beta: float = 2.0,
                 axis_layout: str = "intended"):
        super().__init__()
        if axis_layout not in ("intended", "official"):
            raise ValueError("axis_layout은 'intended' 또는 'official'이어야 합니다.")
        self.n_fft, self.hop, self.win, self.compress = n_fft, hop, win, compress
        batch_first = axis_layout == "intended"
        # 창은 저장하지 않는 버퍼: 공식 generator state_dict와 키가 같아진다
        self.register_buffer("window", torch.hann_window(win), persistent=False)
        self.dense_encoder = DenseEncoder(channels, in_channel=2)
        self.TSTransformer = nn.ModuleList(TSTransformerBlock(channels, n_heads, batch_first)
                                           for _ in range(num_blocks))
        self.mask_decoder = MaskDecoder(channels, n_fft // 2 + 1, beta)
        self.phase_decoder = PhaseDecoder(channels)

    def spectrum(self, wave):
        return stft(wave, self.n_fft, self.hop, self.window, win_length=self.win)

    def to_wave(self, spec, length):
        return istft(spec, self.n_fft, self.hop, self.window, length, win_length=self.win)

    def forward(self, noisy):
        spec = self.spectrum(noisy)                                           # [B, F, T] complex64
        mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9).pow(self.compress)
        pha = torch.atan2(spec.imag + 1e-10, spec.real + 1e-5)
        x = torch.stack((mag, pha), dim=-1).permute(0, 3, 2, 1)              # [B, 2, T, F]
        x = self.dense_encoder(x)
        for block in self.TSTransformer:
            x = block(x)
        mag_out = (mag * self.mask_decoder(x)).float()                       # 압축 크기 [B, F, T]
        pha_out = self.phase_decoder(x).float()                              # 위상 [B, F, T]
        spec_out = torch.polar(mag_out.pow(1.0 / self.compress), pha_out)    # 압축 해제한 복소 스펙트럼
        return {"spec": spec_out, "pha": pha_out, "mag_c": mag_out}
