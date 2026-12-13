"""검증셋 평가: 파일별 PESQ-WB·SI-SDR·SNR, 잡음 종류별·입력 SNR별 표, 요약, (선택) 고정 청취 세트.

    python evaluate.py --weights weights/baseline_mask_cnn.pt --out results/baseline
    python evaluate.py --weights weights/baseline_mask_cnn.pt --pcs --out results/baseline_pcs --listen

출력 (--out):
    per_file.csv     파일별 점수 (입력·출력 PESQ-WB, SI-SDR, SNR)
    by_category.csv  잡음 종류별 평균 (PESQ 개선량 오름차순)
    by_snr.csv       입력 SNR(0/5/10/15 dB)별 평균
    summary.json     전체 평균과 설정
    listening/       --listen일 때 configs/listening_set.json의 파일: noisy/enhanced/clean WAV와 스펙트로그램 PNG
                     (개인 음성이 들어 있으므로 저장소에 올리지 않는다. results/는 .gitignore 대상)
PESQ 계산이 하나라도 실패하면 종료 코드 1.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from inference import DEFAULT_WEIGHTS, enhance_many  # noqa: E402
from src.audio import SAMPLE_RATE, write_wav  # noqa: E402
from src.data import PairedSpeech  # noqa: E402
from src.metrics import pesq_executor, pesq_many, si_sdr, snr_db  # noqa: E402
from src.model import load_model  # noqa: E402
from src.paths import CACHE_DIR, DATA_ROOT  # noqa: E402
from src.pcs import DEFAULT_GAMMA, pcs  # noqa: E402

LISTENING_SET = REPO / "configs" / "listening_set.json"


def save_listening(out_dir: Path, detail: pd.DataFrame, noisy, clean, est, ids) -> None:
    """고정 청취 세트: WAV 3종과 같은 색 범위의 스펙트로그램 3단 그림."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import stft as scipy_stft

    out_dir.mkdir(parents=True, exist_ok=True)
    index = {sid: k for k, sid in enumerate(detail.segment_id)}
    for sid in ids:
        if sid not in index:
            print(f"청취 세트 ID가 이 분할에 없습니다: {sid}")
            continue
        k = index[sid]
        row = detail.iloc[k]
        waves = {"noisy": noisy[k], "enhanced": est[k], "clean": clean[k]}
        titles = {"noisy": f"noisy (PESQ-WB {row.input_pesq_wb:.2f})",
                  "enhanced": f"enhanced (PESQ-WB {row.output_pesq_wb:.2f}, SI-SDR {row.output_si_sdr:.1f} dB)",
                  "clean": "clean"}
        specs = {}
        for name, w in waves.items():
            write_wav(out_dir / f"{sid}_{name}.wav", w)
            f, t, z = scipy_stft(w, fs=SAMPLE_RATE, nperseg=512, noverlap=384)
            specs[name] = 20 * np.log10(np.abs(z) + 1e-8)
        vmax = max(s.max() for s in specs.values())
        fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
        for ax, (name, s) in zip(axes, specs.items()):
            ax.pcolormesh(t, f / 1000, s, vmin=vmax - 80, vmax=vmax, shading="auto", cmap="magma")
            ax.set_title(titles[name], fontsize=9)
            ax.set_ylabel("kHz")
        axes[-1].set_xlabel("s")
        fig.suptitle(f"{sid} | {row.noise_category} | {row.target_snr_db:g} dB", fontsize=10)
        fig.savefig(out_dir / f"{sid}.png", dpi=100)
        plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--split", default="validation")
    p.add_argument("--out", type=Path, default=REPO / "results" / "eval")
    p.add_argument("--pcs", action="store_true", help="PCS 후처리 적용")
    p.add_argument("--pcs-gamma", type=float, default=DEFAULT_GAMMA)
    p.add_argument("--listen", action="store_true", help="고정 청취 세트 WAV·스펙트로그램 저장")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=None, help="PESQ 병렬 프로세스 수 (기본: CPU 수 − 1, 최대 6)")
    p.add_argument("--batch", type=int, default=4,
                   help="한 번에 복원할 파일 수. MP-SENet은 시간축 어텐션 메모리가 커서 4 이하 권장")
    args = p.parse_args(argv)

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_model(args.weights, device)
    ds = PairedSpeech(args.data_root, args.split, CACHE_DIR)
    m = ds.manifest
    noisy, clean = ds.waveforms[:, 0].numpy(), ds.waveforms[:, 1].numpy()
    est = enhance_many(model, noisy, device, args.batch)
    gamma = args.pcs_gamma if args.pcs else None
    if gamma is not None:
        est = np.stack([pcs(e, gamma) for e in est])

    executor = pesq_executor(args.workers)
    try:
        in_p = pesq_many(clean, noisy, executor)
        out_p = pesq_many(clean, est, executor)
    finally:
        if executor is not None:
            executor.shutdown()

    detail = pd.DataFrame({
        "segment_id": m.segment_id, "noise_collection": m.noise_collection, "noise_category": m.noise_category,
        "noise_code": m.noise_code, "target_snr_db": m.target_snr_db, "noise_difficulty": m.noise_difficulty,
        "input_pesq_wb": in_p, "output_pesq_wb": out_p, "delta_pesq_wb": out_p - in_p,
        "input_si_sdr": [si_sdr(c, x) for c, x in zip(clean, noisy)],
        "output_si_sdr": [si_sdr(c, x) for c, x in zip(clean, est)],
        "input_snr_db": [snr_db(c, x) for c, x in zip(clean, noisy)],
        "output_snr_db": [snr_db(c, x) for c, x in zip(clean, est)],
    })
    failures = int(np.isnan(in_p).sum() + np.isnan(out_p).sum())

    args.out.mkdir(parents=True, exist_ok=True)
    detail.to_csv(args.out / "per_file.csv", index=False, encoding="utf-8-sig")
    cols = ["input_pesq_wb", "output_pesq_wb", "delta_pesq_wb", "output_si_sdr"]
    by_cat = (detail.groupby("noise_category")[cols].mean()
              .assign(count=detail.groupby("noise_category").size()).sort_values("delta_pesq_wb"))
    by_snr = detail.groupby("target_snr_db")[cols].mean().assign(count=detail.groupby("target_snr_db").size())
    by_cat.to_csv(args.out / "by_category.csv", encoding="utf-8-sig")
    by_snr.to_csv(args.out / "by_snr.csv", encoding="utf-8-sig")
    summary = {"weights": str(args.weights), "split": args.split, "files": len(detail), "pesq_failures": failures,
               "pcs_gamma": gamma,
               "input_pesq_wb": float(np.nanmean(in_p)), "output_pesq_wb": float(np.nanmean(out_p)),
               "delta_pesq_wb": float(np.nanmean(out_p - in_p)),
               "improved_fraction": float(np.mean(out_p > in_p)),
               "input_si_sdr": float(detail.input_si_sdr.mean()), "output_si_sdr": float(detail.output_si_sdr.mean()),
               "input_snr_db": float(detail.input_snr_db.mean()), "output_snr_db": float(detail.output_snr_db.mean())}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.listen:
        ids = json.loads(LISTENING_SET.read_text(encoding="utf-8"))["segment_ids"]
        save_listening(args.out / "listening", detail, noisy, clean, est, ids)

    print(f"{args.split} {len(detail)}개 | PCS {'γ=%g' % gamma if gamma else '끔'} | PESQ-WB 입력 "
          f"{summary['input_pesq_wb']:.4f} → 출력 {summary['output_pesq_wb']:.4f} ({summary['delta_pesq_wb']:+.4f}) | "
          f"SI-SDR {summary['input_si_sdr']:.2f} → {summary['output_si_sdr']:.2f} dB")
    print("\n입력 SNR별:\n" + by_snr.round(3).to_string())
    print("\n잡음 종류별:\n" + by_cat.round(3).to_string())
    if failures:
        print(f"\nPESQ 계산 실패 {failures}건 — per_file.csv의 NaN 항목 확인")
        sys.exit(1)


if __name__ == "__main__":
    main()
