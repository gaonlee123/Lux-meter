# 딥러닝 음성 잡음 제거 · 2026 신호 및 시스템 2차 챌린지

| 제출 정보 | |
|---|---|
| 팀명 | (작성) |
| 제출 회차 | 2회차 |
| 제출 버전 | 태그 `v2-mpsenet-dns` / 커밋 (작성) |

잡음 섞인 16 kHz 모노 음성을 **MP-SENet**(크기와 위상을 함께 추정하는 모델)으로 복원한다. 공개된 DNS Challenge 사전학습 가중치를 사용한다.

## 1. 실행 환경과 설치

- Python 3.12 또는 3.13 (3.13.18, Linux CPU에서 확인). GPU 불필요
- 추론 패키지: `requirements.txt` (torch 2.15.0, numpy 2.5.5, soundfile 0.14.0)

```bash
pip install -r requirements.txt
pip install pesq==0.0.4        # 점수 확인(check_output.py)을 할 때만
```

- pesq 설치가 빌드 오류로 실패하면 `pip install pesq==0.0.4 --no-build-isolation`을 시도하거나, Windows에서는 Visual Studio Build Tools(C++)를 설치한다. 추론에는 pesq가 필요 없다.

## 2. 추론 명령 (제출 평가용)

```bash
python inference.py                                   # input/ 의 모든 WAV -> output/
python inference.py --input <입력 폴더> --output <출력 폴더>
```

- `input/`의 모든 `.wav`를 `output/` 바로 아래에 **같은 파일명, 같은 표본 수, 16 kHz 모노, 16-bit PCM**으로 하나씩 저장한다.
- 추론 중 다운로드 없음. 가중치와 설정 파일은 저장소에 포함되어 있다.
- 모델 가중치 경로: `weights/mpsenet_dns.pt` (9.1 MB, Git LFS 불필요). 설정: `weights/mpsenet_config.json`
- 절대 경로 없음. 기본 경로는 모두 `inference.py`가 있는 폴더 기준이다. 경로를 바꿀 때는 `--input`, `--output`, `--weights`, `--config` 옵션을 쓴다.
- GPU가 있으면 자동으로 쓰고 없으면 CPU로 실행한다. CPU 4코어에서 3초 파일 1개당 약 4초 (483개 약 35분).

### 출력 점검과 Validation 점수 재현

```bash
python inference.py --input <데이터>/validation/noisy --output out_val
python check_output.py --input <데이터>/validation/noisy --output out_val --clean <데이터>/validation/clean
```

누락, 추가 WAV, 하위 폴더 WAV, 형식(16 kHz 모노), 표본 수, NaN, PESQ 계산 가능 여부를 확인하고 평균 PESQ-WB를 출력한다. 문제가 있으면 종료 코드 1.

## 3. Validation 결과 (164개 전체, 실측)

| 모델 | PESQ-WB | SNR (dB) |
|---|---|---|
| 잡음 입력 | 1.3947 | 9.63 |
| 1회차: 배포 예제 MaskCNN | 1.6922 | 13.06 |
| **2회차: MP-SENet DNS 사전학습 가중치 (이 제출)** | **3.1759** | **18.23** |

- `inference.py`로 16-bit WAV를 저장한 뒤 `check_output.py --clean`으로 계산한 값이다. SNR은 clean 대비 파일별 SNR의 평균이다.

## 4. 모델과 가중치 선택 근거

| 항목 | 값 |
|---|---|
| 구조 | MP-SENet (Lu et al., Interspeech 2023): 압축 크기·위상 입력 → DenseEncoder → 시간·주파수 Transformer 4블록 → 크기 마스크 디코더 + 위상 디코더 → iSTFT |
| 파라미터 | 약 2.26M |
| STFT | n_fft 400, hop 100, Hann 400, 크기 압축 지수 0.3 |
| 입력 정규화 | 공식 추론 코드와 같이 파형 RMS를 1로 맞춰 처리한 뒤 원래 크기로 되돌림 |
| 학습 | 이번 회차에는 우리가 추가 학습하지 않았다. 원 저자가 DNS Challenge 데이터로 학습한 가중치를 그대로 쓴다 (원 저자 설정: AdamW lr 5e-4, batch 4, 2초 구간, seed 1234, metric 판별기 포함) |

**선택 근거**
1. 배포 MaskCNN은 잡음 섞인 위상을 그대로 쓰는 크기 마스크라 상한이 낮다 (정답으로 만든 이상적 마스크도 Validation 약 3.68). 위상까지 추정하는 모델이 필요했다.
2. 공식 가중치 두 개를 같은 Validation 표본 20개로 비교했다: VoiceBank+DEMAND 가중치 2.0182, **DNS 가중치 3.4748** (같은 20개 잡음 입력 1.5064). DNS 가중치는 수백 시간의 다양한 잡음으로 학습되어 처음 보는 잡음에도 강하다. 히든 테스트셋에 학습·검증셋에 없는 잡음이 포함된다는 점에서도 유리하다고 판단했다.
3. 164개 전체로 다시 확인해 3.1759를 얻고 제출 가중치로 정했다.

## 5. 외부 코드·가중치·데이터 출처

| 자료 | 출처 · 버전 | 적용 방식 |
|---|---|---|
| MP-SENet 코드 | github.com/yxlu-0102/MP-SENet, 커밋 `89932cfe90d1dacb8e170e4a331d762462c21792`, MIT License (`mpsenet/LICENSE_MP-SENet`) | `models/model.py`, `models/transformer.py`, `utils.py`의 LearnableSigmoid2d, `dataset.py`의 STFT 함수를 `mpsenet/`으로 옮김. 추론에 필요 없는 학습용 PESQ 함수만 뺐고 계산은 바꾸지 않음 |
| 사전학습 가중치 | 같은 저장소 `best_ckpt/g_best_dns` (SHA-256 `97a77ba67c5c484c65363bb703ea85962f773ca0819e22ce81b4ec33db5e7206`) | 파일 이름만 `weights/mpsenet_dns.pt`로 바꿔 그대로 사용. 설정은 `best_ckpt/config.json` 그대로 |
| 외부 데이터 | DNS Challenge 공개 데이터 (원 저자가 위 가중치 학습에 사용) | 우리는 외부 데이터를 직접 학습에 쓰지 않았다. 배포 Validation 164개는 가중치 비교와 점수 확인에만 썼고, 배포 Train 데이터는 이번 회차에 쓰지 않았다 |

## 6. 폴더 구조

```
├── inference.py          # 제출용 추론
├── check_output.py       # 형식 점검, Validation 점수
├── mpsenet/              # MP-SENet 모델 코드 (MIT)
├── weights/              # mpsenet_dns.pt, mpsenet_config.json
├── docs/                 # 회차별 AI 활용 내역서
└── requirements.txt
```

배포 데이터(수강생 녹음)는 개인정보라 저장소에 올리지 않는다.

## 7. 실험 기록

| 회차 | 날짜 | 변경 | Validation PESQ-WB |
|---|---|---|---|
| 1 | 2026-11-25 | 배포 MaskCNN, 제출 파이프라인 | 1.6922 |
| — | 2026-11-25 | MaskCNN + PCS 후처리 γ 1.6 (제출 안 함) | 1.8946 |
| — | 2026-12-06 | MP-SENet VoiceBank 가중치 (표본 20개) | 2.0182 (같은 20개 잡음 입력 1.5064) |
| 2 | 2026-12-06 | MP-SENet DNS 가중치 | **3.1759** |
