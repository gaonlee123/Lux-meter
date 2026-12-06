"""제출 전 출력 점검: 파일 누락, 추가 WAV, 형식(16 kHz 모노), 표본 수, NaN, PESQ 계산 가능 여부.

    python check_output.py --input input --output output
    python check_output.py --input <validation/noisy> --output out_val --clean <validation/clean>   # 검증 점수

--clean을 주면 clean 파일(입력 이름에서 '_noisy' 제거)과 비교해 평균 PESQ-WB를 낸다. 문제가 있으면 종료 코드 1.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from pesq import pesq


def wavs(folder: Path):
    return {f.name: f for f in folder.iterdir() if f.is_file() and f.suffix.lower() == ".wav"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--clean", type=Path, default=None)
    a = p.parse_args(argv)

    inp, out = wavs(a.input), wavs(a.output)
    problems = [f"누락: {n}" for n in sorted(set(inp) - set(out))]
    problems += [f"추가 WAV: {n}" for n in sorted(set(out) - set(inp))]
    problems += [f"하위 폴더 WAV: {f}" for f in a.output.rglob("*.wav") if f.parent != a.output]
    scores, noisy_scores = [], []
    for name in sorted(set(inp) & set(out)):
        try:
            ii, io = sf.info(str(inp[name])), sf.info(str(out[name]))
            if io.samplerate != 16000 or io.channels != 1:
                problems.append(f"{name}: {io.samplerate} Hz, {io.channels}채널"); continue
            if io.frames != ii.frames:
                problems.append(f"{name}: 표본 수 {io.frames} != {ii.frames}"); continue
            est, _ = sf.read(str(out[name]), dtype="float32")
            if not np.all(np.isfinite(est)):
                problems.append(f"{name}: NaN/Inf"); continue
            noisy, _ = sf.read(str(inp[name]), dtype="float32")
            ref = noisy
            if a.clean is not None:
                ref, _ = sf.read(str(a.clean / name.replace("_noisy", "")), dtype="float32")
                noisy_scores.append(pesq(16000, ref, noisy, "wb"))
            scores.append(pesq(16000, ref, est, "wb"))
        except Exception as e:
            problems.append(f"{name}: {type(e).__name__}: {e}")

    print(f"입력 {len(inp)}개 | 출력 {len(out)}개 | PESQ 계산 {len(scores)}개")
    if a.clean is not None and scores:
        print(f"평균 PESQ-WB: 잡음 입력 {np.mean(noisy_scores):.4f} -> 출력 {np.mean(scores):.4f}")
    if problems:
        print(f"문제 {len(problems)}건:"); [print("  -", m) for m in problems[:50]]; sys.exit(1)
    print("OK: 제출 형식 이상 없음")


if __name__ == "__main__":
    main()
