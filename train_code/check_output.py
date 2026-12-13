"""제출 전 출력 점검: 파일 누락·추가 WAV·형식·표본 수·PESQ 계산 가능 여부.

    python check_output.py --input input --output output
    python check_output.py --input <validation/noisy> --output out_val --clean <validation/clean>

--clean을 주면 clean 파일(입력 이름에서 '_noisy' 제거)과 비교해 평균 PESQ-WB를 계산한다.
--clean이 없으면 입력(noisy)을 기준으로 PESQ를 계산해 '계산 오류가 나지 않는지'만 확인한다.
문제가 하나라도 있으면 종료 코드 1.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from src.audio import SAMPLE_RATE, read_wav  # noqa: E402
from src.metrics import pesq_wb  # noqa: E402


def wavs(folder: Path) -> dict[str, Path]:
    return {f.name: f for f in folder.iterdir() if f.is_file() and f.suffix.lower() == ".wav"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--clean", type=Path, default=None)
    p.add_argument("--no-pesq", action="store_true", help="형식만 점검")
    args = p.parse_args(argv)

    problems: list[str] = []
    inp, out = wavs(args.input), wavs(args.output)
    missing = sorted(set(inp) - set(out))
    extra = sorted(set(out) - set(inp))
    nested = sorted(str(f.relative_to(args.output)) for f in args.output.rglob("*")
                    if f.is_file() and f.suffix.lower() == ".wav" and f.parent != args.output)
    if missing:
        problems.append(f"누락 {len(missing)}개: {missing[:5]}")
    if extra:
        problems.append(f"추가 WAV {len(extra)}개: {extra[:5]}")
    if nested:
        problems.append(f"하위 폴더 WAV {len(nested)}개: {nested[:5]}")

    checked, scores = 0, []
    for name in sorted(set(inp) & set(out)):
        try:
            info_in, info_out = sf.info(str(inp[name])), sf.info(str(out[name]))
            if info_out.samplerate != SAMPLE_RATE or info_out.channels != 1:
                problems.append(f"{name}: 형식 {info_out.samplerate} Hz, {info_out.channels}채널")
                continue
            if info_out.frames != info_in.frames:
                problems.append(f"{name}: 표본 수 {info_out.frames} != 입력 {info_in.frames}")
                continue
            est = read_wav(out[name])
            if not np.all(np.isfinite(est)):
                problems.append(f"{name}: NaN/Inf 포함")
                continue
            if not args.no_pesq:
                if args.clean is not None:
                    ref_path = args.clean / name.replace("_noisy", "")
                    if not ref_path.is_file():
                        problems.append(f"{name}: clean 파일 없음 {ref_path.name}")
                        continue
                    ref = read_wav(ref_path)
                else:
                    ref = read_wav(inp[name])
                scores.append(pesq_wb(ref, est))
            checked += 1
        except Exception as e:  # 형식 오류·PESQ 오류 모두 문제로 기록
            problems.append(f"{name}: {type(e).__name__}: {e}")

    print(f"입력 {len(inp)}개 | 출력 {len(out)}개 | 점검 통과 {checked}개")
    if scores:
        label = "평균 PESQ-WB (clean 기준)" if args.clean else "PESQ 계산 확인 (noisy 기준, 참고용)"
        print(f"{label}: {np.mean(scores):.4f}  ({len(scores)}개)")
    if problems:
        print(f"문제 {len(problems)}건:")
        for msg in problems[:50]:
            print("  -", msg)
        sys.exit(1)
    print("OK: 제출 형식 이상 없음")


if __name__ == "__main__":
    main()
