"""PCS γ 조정 (연구계획 0-3): 모델 출력을 한 번 만든 뒤 γ마다 검증 164개 평균 PESQ-WB·SI-SDR을 잰다.

    python scripts/sweep_pcs.py --weights weights/baseline_mask_cnn.pt --out results/S0-3_pcs_sweep
    python scripts/sweep_pcs.py --weights runs/S2-A/best.pt --gammas 1.0 1.2 1.4 1.6

출력: <out>/sweep.csv — 설정별 평균 PESQ-WB, SI-SDR, PCS를 끈 결과보다 좋아진 파일 비율, PESQ 실패 수.
모델마다 최적 γ가 다를 수 있으므로 새 모델을 만들 때마다 다시 잰다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from inference import DEFAULT_WEIGHTS, enhance_many  # noqa: E402
from src.data import PairedSpeech  # noqa: E402
from src.metrics import pesq_executor, pesq_many, si_sdr  # noqa: E402
from src.model import load_model  # noqa: E402
from src.paths import CACHE_DIR, DATA_ROOT  # noqa: E402
from src.pcs import pcs  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--gammas", type=float, nargs="+",
                   default=[round(g, 2) for g in np.arange(1.0, 2.01, 0.1)])
    p.add_argument("--out", type=Path, default=REPO / "results" / "pcs_sweep")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=None, help="PESQ 병렬 프로세스 수 (기본: CPU 수 − 1, 최대 6)")
    p.add_argument("--batch", type=int, default=4, help="한 번에 복원할 파일 수 (MP-SENet은 4 이하 권장)")
    args = p.parse_args(argv)

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_model(args.weights, device)
    ds = PairedSpeech(args.data_root, "validation", CACHE_DIR)
    noisy, clean = ds.waveforms[:, 0].numpy(), ds.waveforms[:, 1].numpy()
    base = enhance_many(model, noisy, device, args.batch)

    rows = []
    executor = pesq_executor(args.workers)
    try:
        base_p = pesq_many(clean, base, executor)
        rows.append({"setting": "PCS 끔", "gamma": np.nan, "pesq_wb": np.nanmean(base_p),
                     "si_sdr": np.mean([si_sdr(c, e) for c, e in zip(clean, base)]),
                     "improved_vs_off": np.nan, "pesq_failures": int(np.isnan(base_p).sum())})
        for g in args.gammas:
            outs = [pcs(e, g) for e in base]
            sc = pesq_many(clean, outs, executor)
            rows.append({"setting": f"γ={g:g}", "gamma": g, "pesq_wb": np.nanmean(sc),
                         "si_sdr": np.mean([si_sdr(c, e) for c, e in zip(clean, outs)]),
                         "improved_vs_off": float(np.mean(sc > base_p)), "pesq_failures": int(np.isnan(sc).sum())})
            print(f"γ={g:g}: PESQ-WB {rows[-1]['pesq_wb']:.4f} | SI-SDR {rows[-1]['si_sdr']:.2f} dB", flush=True)
    finally:
        if executor is not None:
            executor.shutdown()

    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "sweep.csv", index=False, encoding="utf-8-sig")
    best = df.iloc[1:].loc[df.iloc[1:]["pesq_wb"].idxmax()]
    print(df.round(4).to_string(index=False))
    print(f"가중치 {args.weights.name} | 최고: {best.setting} PESQ-WB {best.pesq_wb:.4f} "
          f"(PCS 끔 {rows[0]['pesq_wb']:.4f}) → {args.out / 'sweep.csv'}")


if __name__ == "__main__":
    main()
