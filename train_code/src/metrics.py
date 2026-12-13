"""평가 지표: PESQ-WB(공식 지표), SI-SDR·SNR(분석용). PESQ는 배포 노트북과 같은 ludlows `pesq` wb 모드."""
from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import Executor, ProcessPoolExecutor

import numpy as np
from pesq import pesq

from .audio import SAMPLE_RATE


def pesq_wb(clean: np.ndarray, estimate: np.ndarray) -> float:
    score = float(pesq(SAMPLE_RATE, clean, estimate, mode="wb"))
    if not np.isfinite(score) or score < 0:
        raise ValueError(f"유효하지 않은 PESQ-WB 점수: {score}")
    return score


def _pesq_or_nan(pair) -> float:
    try:
        return pesq_wb(*pair)
    except Exception:  # 계산 실패는 NaN으로 돌려주고 호출한 쪽에서 개수를 확인한다
        return float("nan")


def pesq_many(refs, ests, executor: Executor | None = None) -> np.ndarray:
    """여러 쌍의 PESQ-WB. 실패한 항목은 NaN. executor(프로세스 풀)를 주면 병렬로 계산한다."""
    pairs = [(np.asarray(r), np.asarray(e)) for r, e in zip(refs, ests)]
    if executor is None:
        scores = [_pesq_or_nan(p) for p in pairs]
    else:
        scores = list(executor.map(_pesq_or_nan, pairs, chunksize=max(1, len(pairs) // 32)))
    return np.asarray(scores, dtype=np.float64)


def pesq_executor(workers: int | None) -> ProcessPoolExecutor | None:
    """PESQ 병렬 계산용 프로세스 풀. workers가 1 이하이면 None (순차 계산).
    GPU를 쓰는 학습 중에 fork하면 드물게 멈출 수 있어 운영체제와 상관없이 spawn 방식을 쓴다."""
    if workers is None:
        workers = max(1, min(6, (os.cpu_count() or 2) - 1))
    if workers <= 1:
        return None
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


def si_sdr(clean: np.ndarray, estimate: np.ndarray) -> float:
    """scale-invariant SDR (dB). 두 신호의 평균을 빼고 계산한다."""
    ref = np.asarray(clean, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    ref, est = ref - ref.mean(), est - est.mean()
    energy = np.dot(ref, ref)
    if energy == 0:
        raise ValueError("무음 기준 파형의 SI-SDR은 정의되지 않습니다.")
    target = (np.dot(est, ref) / energy) * ref
    noise = est - target
    return float(10 * np.log10(np.sum(target ** 2) / max(np.sum(noise ** 2), 1e-20)))


def snr_db(clean: np.ndarray, estimate: np.ndarray) -> float:
    clean = clean.astype(np.float64)
    error = clean - estimate
    signal_energy, error_energy = np.sum(clean ** 2), np.sum(error ** 2)
    if signal_energy == 0:
        raise ValueError("무음 기준 파형의 SNR은 정의되지 않습니다.")
    return float("inf") if error_energy == 0 else float(10 * np.log10(signal_energy / error_energy))
