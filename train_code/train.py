"""학습: JSON 설정 하나로 모델·데이터 증강·손실·최적화·검증을 정한다 (연구계획 0-5).

    python train.py --config configs/smoke_remix.json --max-epochs 1 --limit-steps 20     # 동작 확인
    python train.py --config configs/<실험>.json --out runs/<실험 ID>
    python train.py --config configs/<실험>.json --out <Drive>/denoise_runs/<실험 ID> --resume --time-limit-min 170

설정 파일
    model, model_config  모델 이름과 인자 (src/model.py의 MODELS)
    data                 동적 혼합 설정 (src/data.py의 RemixSpeech.DEFAULTS)
    loss                 손실 항 가중치 (src/losses.py). "metric"은 PESQ 판별기 가중치, "compress"는 압축 지수
    optim                옵티마이저·학습률 스케줄러 (OPTIM_DEFAULTS)
    train                seed, batch_size, max_epochs, 검증 주기, EMA, AMP 등 (TRAIN_DEFAULTS)
    _comment 등 그 밖의 최상위 키는 무시한다.

출력 폴더 (--out, 기본 runs/<config 이름>)
    best.pt       검증 PESQ-WB 최고 가중치 (EMA를 쓰면 EMA 가중치). inference.py·evaluate.py에서 바로 사용
    last.pt       이어서 학습하기 위한 전체 상태 (--resume)
    history.csv   epoch별 손실 항, 검증 PESQ-WB·SI-SDR, 학습률, 소요 시간(epoch_sec)
    summary.json  최종 요약
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from src.data import PairedSpeech, RemixSpeech, load_split  # noqa: E402
from src.discriminator import MetricDiscriminator, pesq_targets  # noqa: E402
from src.losses import SELoss, compressed_mag  # noqa: E402
from src.metrics import pesq_executor, pesq_many, si_sdr  # noqa: E402
from src.model import build_model, save_checkpoint  # noqa: E402
from src.paths import CACHE_DIR, DATA_ROOT  # noqa: E402

TRAIN_DEFAULTS = {"seed": 42, "batch_size": 16, "max_epochs": 100, "min_epochs": 0, "patience": None,
                  "min_delta": 0.001, "val_every": 1, "val_batch": 4, "ema_decay": None, "amp": True,
                  "grad_clip": None}
OPTIM_DEFAULTS = {"name": "adam", "lr": 1e-3, "betas": [0.9, 0.999], "weight_decay": 0.0, "scheduler": "none",
                  "gamma": 0.99, "plateau_factor": 0.5, "plateau_patience": 5, "min_lr": 1e-5, "disc_lr": None}


def check_keys(section: str, given: dict, defaults: dict) -> None:
    unknown = set(given) - set(defaults)
    if unknown:
        raise ValueError(f"알 수 없는 {section} 설정: {sorted(unknown)}")


def make_optimizer(params, o):
    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[o["name"].lower()]
    return cls(params, lr=o["lr"], betas=tuple(o["betas"]), weight_decay=o["weight_decay"])


def make_scheduler(opt, o, t):
    kind = o["scheduler"]
    if kind == "none":
        return None
    if kind == "exponential":
        return torch.optim.lr_scheduler.ExponentialLR(opt, gamma=o["gamma"])
    if kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["max_epochs"], eta_min=o["min_lr"])
    if kind == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=o["plateau_factor"], patience=o["plateau_patience"],
            threshold=t["min_delta"], threshold_mode="abs", min_lr=o["min_lr"])
    raise ValueError(f"알 수 없는 scheduler: {kind}")


def make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # 오래된 PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


class EMA:
    """가중치 지수 이동 평균. 검증과 best.pt 저장에 EMA 가중치를 쓴다."""

    def __init__(self, model, decay: float):
        self.decay = float(decay)
        self.steps = 0
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        decay = min(self.decay, (1 + self.steps) / (10 + self.steps))   # 초반에는 빠르게 따라가도록 (warmup)
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.lerp_(p.detach(), 1.0 - decay)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(s: dict) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def run_model(model, noisy) -> dict:
    """모델 출력을 {"spec", "wave", (선택) "pha", "mag_c"} float32/complex64로 맞춘다."""
    out = model(noisy)
    out = dict(out) if isinstance(out, dict) else {"spec": out}
    out = {k: (v.to(torch.complex64) if v.is_complex() else v.float()) for k, v in out.items()}
    out["wave"] = model.to_wave(out["spec"], noisy.shape[-1])
    return out


@torch.no_grad()
def validate(model, noisy, clean, device, batch: int, executor) -> tuple[float, float, np.ndarray]:
    """검증 164개 전체 평균 PESQ-WB, SI-SDR, 파일별 PESQ. PESQ가 하나라도 실패하면 오류."""
    model.eval()
    est = np.concatenate([model.enhance(noisy[i:i + batch].to(device)).float().cpu().numpy()
                          for i in range(0, len(noisy), batch)])
    scores = pesq_many(clean, est, executor)
    if np.isnan(scores).any():
        raise RuntimeError(f"검증 PESQ 계산 실패 {int(np.isnan(scores).sum())}개")
    return float(scores.mean()), float(np.mean([si_sdr(c, e) for c, e in zip(clean, est)])), scores


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, default=None, help="출력 폴더 (기본: runs/<config 이름>)")
    p.add_argument("--resume", action="store_true", help="out/last.pt가 있으면 이어서 학습")
    p.add_argument("--init", type=Path, default=None,
                   help="처음 시작할 때 불러올 생성기 가중치 (공식 MP-SENet g_best_* 또는 save_checkpoint 파일). 미세조정용")
    p.add_argument("--max-epochs", type=int, default=None, help="설정값 덮어쓰기")
    p.add_argument("--time-limit-min", type=float, default=None,
                   help="이 시간(분) 안에 끝나도록 epoch 단위로 멈춤. 다시 --resume으로 이어서 학습 (Colab 대비)")
    p.add_argument("--limit-steps", type=int, default=None, help="epoch당 학습 step 수 제한 (동작 확인용)")
    p.add_argument("--val-limit", type=int, default=None,
                   help="검증 파일 수 제한 (동작 확인용. 이때의 점수는 164개 전체 점수가 아니므로 기록하지 않는다)")
    p.add_argument("--workers", type=int, default=0, help="DataLoader 작업 프로세스 수 (Windows는 0 권장)")
    p.add_argument("--pesq-workers", type=int, default=None, help="PESQ 병렬 프로세스 수 (기본: CPU 수 − 1, 최대 6)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    check_keys("train", cfg.get("train", {}), TRAIN_DEFAULTS)
    check_keys("optim", cfg.get("optim", {}), OPTIM_DEFAULTS)
    t = {**TRAIN_DEFAULTS, **cfg.get("train", {})}
    o = {**OPTIM_DEFAULTS, **cfg.get("optim", {})}
    if args.max_epochs is not None:
        t["max_epochs"] = args.max_epochs
    out_dir = args.out or REPO / "runs" / args.config.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    last_path = out_dir / "last.pt"
    if last_path.is_file() and not args.resume:
        raise SystemExit(f"{last_path}가 이미 있습니다. 이어서 하려면 --resume, 새로 하려면 다른 --out을 쓰세요.")

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    use_amp = bool(t["amp"]) and device.type == "cuda"
    random.seed(t["seed"])
    np.random.seed(t["seed"])
    torch.manual_seed(t["seed"])

    manifest, waves = load_split(args.data_root, "train", CACHE_DIR)
    train_set = RemixSpeech(manifest, waves, cfg.get("data"))
    val = PairedSpeech(args.data_root, "validation", CACHE_DIR)
    val_noisy, val_clean = val.waveforms[:, 0], val.waveforms[:, 1].numpy()
    # 학습에서 뺀 잡음 코드의 검증 파일 = 처음 보는 잡음 점수
    unseen = val.manifest["noise_code"].isin((cfg.get("data") or {}).get("exclude_noise_codes", [])).to_numpy()
    if args.val_limit:
        val_noisy, val_clean, unseen = val_noisy[:args.val_limit], val_clean[:args.val_limit], unseen[:args.val_limit]
        print(f"주의: 검증을 앞 {len(val_clean)}개 파일로만 계산합니다 (동작 확인용, 점수 비교 불가)", flush=True)
    loader = DataLoader(train_set, batch_size=t["batch_size"], shuffle=True, drop_last=True,
                        num_workers=args.workers, pin_memory=device.type == "cuda",
                        persistent_workers=args.workers > 0)

    model_cfg = cfg.get("model_config") or {}
    model = build_model(cfg["model"], model_cfg).to(device)
    if args.init and not (args.resume and last_path.is_file()):
        state = torch.load(args.init, map_location="cpu", weights_only=False)
        state = state.get("generator", state.get("state_dict", state))
        model.load_state_dict(state, strict=True)
        print(f"초기 가중치: {args.init.name}", flush=True)
    loss_cfg = dict(cfg.get("loss") or {"log_mag_l1": 1.0})
    compress = float(loss_cfg.pop("compress", 0.3))
    metric_w = float(loss_cfg.pop("metric", 0.0))
    loss_fn = SELoss(loss_cfg, compress=compress)
    opt = make_optimizer(model.parameters(), o)
    sched = make_scheduler(opt, o, t)
    scaler = make_scaler(use_amp)
    ema = EMA(model, t["ema_decay"]) if t["ema_decay"] else None
    disc = opt_d = sched_d = scaler_d = None
    if metric_w > 0:
        disc = MetricDiscriminator().to(device)
        od = {**o, "lr": o["disc_lr"] or o["lr"]}
        opt_d = make_optimizer(disc.parameters(), od)
        sched_d = make_scheduler(opt_d, od, t) if od["scheduler"] in ("exponential", "cosine") else None
        scaler_d = make_scaler(use_amp)

    start_epoch, best, best_epoch, ref, stale, history = 1, -math.inf, 0, -math.inf, 0, []
    if args.resume and last_path.is_file():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)   # 직접 만든 파일
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        if sched is not None and ck.get("sched") is not None:
            sched.load_state_dict(ck["sched"])
        if ema is not None and ck.get("ema") is not None:
            ema.model.load_state_dict(ck["ema"])
            ema.steps = int(ck.get("ema_steps", 0))
        if disc is not None and ck.get("disc") is not None:
            disc.load_state_dict(ck["disc"])
            opt_d.load_state_dict(ck["opt_d"])
            scaler_d.load_state_dict(ck["scaler_d"])
            if sched_d is not None and ck.get("sched_d") is not None:
                sched_d.load_state_dict(ck["sched_d"])
        start_epoch = ck["epoch"] + 1
        best, best_epoch, ref, stale, history = ck["best"], ck["best_epoch"], ck["ref"], ck["stale"], ck["history"]
        set_rng_state(ck["rng"])
        print(f"이어서 학습: epoch {ck['epoch']}까지 완료, 최고 {best:.4f} (epoch {best_epoch})", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"{cfg['model']} | 파라미터 {n_params:,} | 장치 {device} | AMP {use_amp} | EMA {t['ema_decay']} | "
          f"metric {metric_w} | 학습 {len(train_set)}/epoch, batch {t['batch_size']} | 검증 {len(val)}", flush=True)

    executor = pesq_executor(args.pesq_workers)
    session_start, epoch_sec, stop_reason = perf_counter(), None, "max_epochs"
    try:
        for epoch in range(start_epoch, t["max_epochs"] + 1):
            if (args.time_limit_min and epoch_sec is not None
                    and (perf_counter() - session_start + 1.2 * epoch_sec) / 60 > args.time_limit_min):
                stop_reason = "time_limit"
                break
            e0 = perf_counter()
            lr = opt.param_groups[0]["lr"]
            model.train()
            if disc is not None:
                disc.train()
            sums, counts, steps = {}, {}, 0
            for noisy, clean in loader:
                noisy = noisy.to(device, non_blocking=True)
                clean = clean.to(device, non_blocking=True)
                f = model.norm_factor(noisy)
                noisy, clean = noisy * f, clean * f
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    out = run_model(model, noisy)
                clean_spec = model.spectrum(clean)
                loss, terms = loss_fn(model, out, clean, clean_spec)

                if disc is not None:
                    mag_r = compressed_mag(clean_spec, compress)
                    mag_e = out["mag_c"] if "mag_c" in out else compressed_mag(out["spec"], compress)
                    targets = pesq_targets(clean, out["wave"], executor)
                    opt_d.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, enabled=use_amp):
                        d_real = disc(mag_r, mag_r)
                        d_fake = disc(mag_r, mag_e.detach())
                    loss_d = F.mse_loss(d_real.float(), torch.ones_like(d_real, dtype=torch.float32))
                    if targets is not None:
                        loss_d = loss_d + F.mse_loss(d_fake.float(), targets.to(device))
                    scaler_d.scale(loss_d).backward()
                    scaler_d.step(opt_d)
                    scaler_d.update()
                    with torch.autocast(device_type=device.type, enabled=use_amp):
                        d_gen = disc(mag_r, mag_e)
                    loss_metric = F.mse_loss(d_gen.float(), torch.ones_like(d_gen, dtype=torch.float32))
                    loss = loss + metric_w * loss_metric
                    terms["metric"] = float(loss_metric.detach())
                    terms["disc"] = float(loss_d.detach())
                    terms["batch_pesq"] = float(targets.mean()) * 3.5 + 1.0 if targets is not None else math.nan

                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                if t["grad_clip"]:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
                scaler.step(opt)
                scaler.update()
                if ema is not None:
                    ema.update(model)
                terms["total"] = float(loss.detach())
                for k, v in terms.items():
                    if math.isfinite(v):
                        sums[k] = sums.get(k, 0.0) + v
                        counts[k] = counts.get(k, 0) + 1
                steps += 1
                if args.limit_steps and steps >= args.limit_steps:
                    break
            if steps == 0:
                raise RuntimeError("학습 step이 0입니다. batch_size와 epoch_size를 확인하세요.")
            if sched is not None and o["scheduler"] != "plateau":
                sched.step()
            if sched_d is not None:
                sched_d.step()

            row = {"epoch": epoch, "lr": lr, "steps": steps, **{f"train_{k}": sums[k] / counts[k] for k in sums}}
            if epoch % t["val_every"] == 0 or epoch == t["max_epochs"]:
                eval_model = ema.model if ema is not None else model
                v_pesq, v_sisdr, v_scores = validate(eval_model, val_noisy, val_clean, device, t["val_batch"], executor)
                row.update(val_pesq=v_pesq, val_sisdr=v_sisdr)
                if unseen.any():
                    row.update(val_pesq_seen=float(v_scores[~unseen].mean()), val_pesq_unseen=float(v_scores[unseen].mean()))
                if sched is not None and o["scheduler"] == "plateau":
                    sched.step(v_pesq)
                if v_pesq > best:
                    best, best_epoch = v_pesq, epoch
                    save_checkpoint(out_dir / "best.pt", cfg["model"], model_cfg, eval_model, epoch=epoch,
                                    validation_pesq_wb=v_pesq, validation_si_sdr=v_sisdr,
                                    ema=ema is not None, config_file=args.config.name)
                if v_pesq >= ref + t["min_delta"]:
                    ref, stale = v_pesq, 0
                else:
                    stale += 1
            epoch_sec = perf_counter() - e0
            row.update(best_pesq=best, best_epoch=best_epoch, epoch_sec=epoch_sec)
            history.append(row)
            pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

            state = {"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(),
                     "scaler": scaler.state_dict(), "sched": sched.state_dict() if sched is not None else None,
                     "ema": ema.model.state_dict() if ema is not None else None,
                     "ema_steps": ema.steps if ema is not None else 0,
                     "disc": disc.state_dict() if disc is not None else None,
                     "opt_d": opt_d.state_dict() if opt_d is not None else None,
                     "sched_d": sched_d.state_dict() if sched_d is not None else None,
                     "scaler_d": scaler_d.state_dict() if scaler_d is not None else None,
                     "best": best, "best_epoch": best_epoch, "ref": ref, "stale": stale, "history": history,
                     "rng": rng_state(), "config": cfg}
            tmp = last_path.with_name(last_path.name + ".tmp")
            torch.save(state, tmp)
            tmp.replace(last_path)

            msg = f"epoch {epoch:3d} | loss {row['train_total']:.4f}"
            if "val_pesq" in row:
                msg += f" | 검증 PESQ-WB {row['val_pesq']:.4f}, SI-SDR {row['val_sisdr']:.2f} dB"
                if "val_pesq_unseen" in row:
                    msg += f" (본 잡음 {row['val_pesq_seen']:.4f} / 안 본 잡음 {row['val_pesq_unseen']:.4f})"
            print(msg + f" | 최고 {best:.4f} (epoch {best_epoch}) | lr {lr:.2e} | {epoch_sec:.0f}초", flush=True)
            if t["patience"] and epoch >= t["min_epochs"] and stale >= t["patience"]:
                stop_reason = "early_stopping"
                break
    finally:
        if executor is not None:
            executor.shutdown()

    total_sec = float(sum(r["epoch_sec"] for r in history))
    summary = {"config": args.config.name, "model": cfg["model"], "parameters": n_params, "stop_reason": stop_reason,
               "epochs_completed": history[-1]["epoch"] if history else 0, "best_epoch": best_epoch,
               "best_validation_pesq_wb": best if best_epoch else None, "train_seconds": total_sec,
               "mean_epoch_seconds": total_sec / len(history) if history else None,
               "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "torch_version": torch.__version__, "device": str(device),
               "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None, "amp": use_amp,
               "config_content": cfg}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"종료({stop_reason}) | 최고 epoch {best_epoch} | 검증 PESQ-WB {best:.4f} | {out_dir / 'best.pt'}",
          flush=True)


if __name__ == "__main__":
    main()
