"""외부 잡음(NOISEX-92 .mat 등)을 16 kHz 모노 3초 조각으로 잘라 npz 하나로 저장한다.

    python scripts/prepare_external_noise.py --src ../../external_noise/noisex92 --out ../../external_noise/noise_clips.npz

각 녹음을 시간 순서로 앞 80%는 학습용(train_*), 뒤 20%는 평가용(eval_*)으로 나눠 서로 겹치지 않게 한다.
평가용 조각은 학습에 쓰지 않으므로 '처음 보는 잡음' 대용 점수(예: babble)를 잴 때 쓴다.
"""
from __future__ import annotations

import argparse
from math import gcd
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.signal import resample_poly

CLIP = 48000          # 3초 @ 16 kHz
SR_OUT = 16000
SR_NOISEX = 19980     # NOISEX-92 원본 표본화율


def load_mat(path: Path) -> np.ndarray:
    m = sio.loadmat(path)
    key = [k for k in m if not k.startswith("__")]
    assert len(key) == 1, f"{path.name}: 변수가 하나여야 합니다 {key}"
    x = np.asarray(m[key[0]]).reshape(-1)
    x = x.astype(np.float64)
    if np.issubdtype(m[key[0]].dtype, np.integer):
        x /= 32768.0
    return x


def to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    g = gcd(SR_OUT, sr)
    y = resample_poly(x, SR_OUT // g, sr // g)
    rms = np.sqrt(np.mean(y ** 2))
    assert rms > 1e-9, "잡음이 비어 있습니다"
    return (y / rms * 0.1).astype(np.float32)        # 조각마다 크기는 학습 때 SNR로 다시 맞추므로 RMS만 통일


def clips(y: np.ndarray) -> np.ndarray:
    n = len(y) // CLIP
    return y[: n * CLIP].reshape(n, CLIP)


def esc50_clips(root: Path, eval_fold: int = 5):
    """ESC-50: 파일마다 무음이 아닌 가장 큰 3초 구간 하나. fold 5는 평가용. (코드, 조각, 평가 여부) 목록."""
    import pandas as pd
    import soundfile as sf
    meta = pd.read_csv(root / "meta" / "esc50.csv")
    out = []
    for r in meta.itertuples():
        x, sr = sf.read(root / "audio" / r.filename, dtype="float64")
        x = x.mean(axis=1) if x.ndim > 1 else x
        g = gcd(SR_OUT, sr)
        y = resample_poly(x, SR_OUT // g, sr // g)
        if len(y) < CLIP:
            y = np.pad(y, (0, CLIP - len(y)))
        hop = SR_OUT // 4
        starts = range(0, len(y) - CLIP + 1, hop)
        rms = [np.sqrt(np.mean(y[s:s + CLIP] ** 2)) for s in starts]
        k = int(np.argmax(rms))
        if rms[k] < 1e-4:                      # 거의 무음인 파일은 버린다
            continue
        c = y[k * hop:k * hop + CLIP]
        out.append((f"esc_{r.category}", (c / rms[k] * 0.1).astype(np.float32), r.fold == eval_fold))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--eval-frac", type=float, default=0.2)
    p.add_argument("--esc50", type=Path, default=None, help="ESC-50-master 폴더 (선택). fold 5는 평가용")
    a = p.parse_args()

    tr, trc, ev, evc = [], [], [], []
    for f in sorted(a.src.glob("*.mat")):
        y = to_16k(load_mat(f), SR_NOISEX)
        cut = int(len(y) * (1 - a.eval_frac))
        t, e = clips(y[:cut]), clips(y[cut:])
        tr.append(t); trc += [f.stem] * len(t)
        ev.append(e); evc += [f.stem] * len(e)
        print(f"{f.stem:16s} train {len(t):3d}  eval {len(e):3d}")
    if a.esc50:
        items = esc50_clips(a.esc50)
        for is_eval, clips_, codes_ in ((False, tr, trc), (True, ev, evc)):
            sel = [(c, w) for c, w, e in items if e == is_eval]
            clips_.append(np.stack([w for _, w in sel])); codes_ += [c for c, _ in sel]
        print(f"ESC-50: train {sum(1 for _, _, e in items if not e)}  eval {sum(1 for _, _, e in items if e)}")
    np.savez(a.out, train_clips=np.concatenate(tr), train_code=np.array(trc),
             eval_clips=np.concatenate(ev), eval_code=np.array(evc))
    print("저장:", a.out, "train", sum(map(len, tr)), "eval", sum(map(len, ev)))


if __name__ == "__main__":
    main()
