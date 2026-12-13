"""데이터 경로 설정 (절대 경로 수정 위치).

다른 PC에서는 환경 변수 DENOISE_DATA_ROOT를 설정하거나 각 스크립트의 --data-root 옵션을 쓴다.
기본값: 이 저장소 폴더와 나란히 있는 배포 폴더
    <저장소의 상위 폴더>/deep_learning_noise_reduction_challenge/deep_learning_noise_reduction_challenge/
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get(
    "DENOISE_DATA_ROOT",
    REPO.parent / "deep_learning_noise_reduction_challenge" / "deep_learning_noise_reduction_challenge",
))
CACHE_DIR = Path(os.environ.get("DENOISE_CACHE_DIR", REPO / ".cache"))
