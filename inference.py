"""제출용 추론: input/ 의 모든 WAV -> output/ 바로 아래, 같은 파일명, 16 kHz 모노, 같은 표본 수, 16-bit PCM.

    python inference.py                                   # 기본: input -> output
    python inference.py --input <폴더> --output <폴더>

모델: MP-SENet (DNS 사전학습 가중치를 배포 train으로 미세조정 후 S6 추가 잡음 학습, weights/mpsenet_ft.pt). 후처리 PCS γ 1.3 기본 적용 (--pcs-gamma 1.0으로 끔). 추론 중 네트워크 접근 없음.
기본 경로는 모두 이 파일이 있는 폴더 기준이다 (절대 경로 없음).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from mpsenet.model import MPNet  # noqa: E402
from mpsenet.pcs import pcs  # noqa: E402
from mpsenet.stft import mag_pha_istft, mag_pha_stft  # noqa: E402

SR = 16000
# 어텐션 메모리가 길이에 따라 커지므로 8초보다 긴 파일은 6초 구간(1초 겹침)으로 나눠 처리한다. 3초 파일은 통째로 처리.
LONG_INPUT, CHUNK, OVERLAP = 8 * SR, 6 * SR, 1 * SR


class AttrDict(dict):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.__dict__ = self


def load_model(weights: Path, config: Path, device):
    h = AttrDict(json.loads(config.read_text()))
    model = MPNet(h).to(device)
    state = torch.load(weights, map_location=device)
    model.load_state_dict(state.get("generator", state.get("state_dict", state)))
    return model.eval(), h


@torch.inference_mode()
def _enhance(model, h, wave: np.ndarray, device) -> np.ndarray:
    n = len(wave)
    x = np.pad(wave, (0, max(0, h.n_fft + 1 - n))).astype(np.float32)  # 아주 짧은 입력 보호
    energy = float(np.sum(x.astype(np.float64) ** 2))
    if energy <= 1e-10:  # 무음 입력은 그대로 돌려준다 (정규화 0으로 나누기 방지)
        return wave.astype(np.float32)
    norm = np.float32(np.sqrt(len(x) / energy))
    t = torch.from_numpy((x * norm).astype(np.float32)).unsqueeze(0).to(device)
    amp, pha, _ = mag_pha_stft(t, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
    amp_g, pha_g, _ = model(amp, pha)
    y = mag_pha_istft(amp_g, pha_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor)[0].cpu().numpy() / norm
    y = np.pad(y, (0, max(0, n - len(y))))[:n]
    return y.astype(np.float32)


def denoise(model, h, wave: np.ndarray, device) -> np.ndarray:
    n = len(wave)
    if n <= LONG_INPUT:
        return _enhance(model, h, wave, device)
    out, wsum = np.zeros(n), np.zeros(n)
    ramp = np.linspace(0.0, 1.0, OVERLAP + 2)[1:-1]
    start = 0
    while True:
        end = min(start + CHUNK, n)
        seg = _enhance(model, h, wave[start:end], device).astype(np.float64)
        w = np.ones(end - start)
        if start > 0:
            w[:OVERLAP] = ramp
        if end < n:
            w[-OVERLAP:] = np.minimum(w[-OVERLAP:], ramp[::-1])
        out[start:end] += seg * w
        wsum[start:end] += w
        if end == n:
            break
        start = end - OVERLAP
    return (out / wsum).astype(np.float32)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=REPO / "input")
    p.add_argument("--output", type=Path, default=REPO / "output")
    p.add_argument("--weights", type=Path, default=REPO / "weights" / "mpsenet_ft.pt")
    p.add_argument("--config", type=Path, default=REPO / "weights" / "mpsenet_config.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--pcs-gamma", type=float, default=1.3, help="PCS 후처리 세기 (1.0이면 끔, 기본 1.3: 외부 잡음 평가셋·Validation PESQ 최고)")
    a = p.parse_args(argv)

    files = sorted(f for f in a.input.iterdir() if f.is_file() and f.suffix.lower() == ".wav")
    if not files:
        raise SystemExit(f"WAV 파일이 없습니다: {a.input}")
    if a.output.resolve() == a.input.resolve():
        raise SystemExit("--output은 --input과 다른 폴더여야 합니다.")
    a.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    model, h = load_model(a.weights, a.config, device)
    print(f"가중치 {a.weights.name} | 장치 {device} | 파일 {len(files)}개")

    for i, f in enumerate(files, 1):
        wave, sr = sf.read(str(f), dtype="float32", always_2d=True)
        if sr != SR:
            raise SystemExit(f"{f.name}: {sr} Hz (16 kHz만 지원)")
        wave = wave.mean(axis=1)  # 모노가 아니면 평균해 모노로
        est = denoise(model, h, wave, device)
        if a.pcs_gamma != 1.0:
            est = pcs(est, a.pcs_gamma)
        assert len(est) == len(wave), f"{f.name}: 길이 불일치"
        sf.write(str(a.output / f.name), np.clip(est, -1.0, 32767 / 32768), SR, subtype="PCM_16")
        if i % 20 == 0 or i == len(files):
            print(f"  {i}/{len(files)}")
    print(f"완료: {a.output} ({len(files)}개)")


if __name__ == "__main__":
    main()
