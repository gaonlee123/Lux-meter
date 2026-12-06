# AI 활용 내역서 · 2회차

> 팀명: (작성) · 제출 회차: 2회차 · 제출일: 2026-12-06 · 저장소: (작성) · 태그/커밋: `v2-mpsenet-dns` / (작성)

## 1. 사용한 AI와 목적

| AI 모델 | 목적 |
|---|---|
| Claude (Anthropic, Claude Code) | 이전 회차 기록 정리, 사전학습 모델 후보 탐색, 공식 가중치 확보, Validation 평가 스크립트, 제출용 `inference.py`·`check_output.py`·README 작성 |

**핵심 질문과 답변 요약**
- Q. 1회차 모델(1.69)에서 크게 올리려면? → A. 크기 마스크는 noisy 위상을 그대로 써서 정답 마스크도 약 3.68이 상한. 위상까지 추정하는 모델(MP-SENet)이 필요하다.
- Q. 학습 시간과 GPU가 부족한데? → A. 조교가 사전학습 모델을 허용했으므로, 공식 가중치를 먼저 Validation으로 비교해 보자.
- Q. 공식 가중치 중 무엇을 쓰나? → A. VoiceBank(잡음 종류 적음)와 DNS(대규모·다양한 잡음) 중 Validation 점수가 높은 쪽. 실측 결과 DNS.

## 2. 이전 회차 대비 달라진 점

| | 1회차 | 2회차 |
|---|---|---|
| 모델 | 배포 MaskCNN (Conv1d 3층, 크기 마스크, noisy 위상 사용) | MP-SENet (크기 마스크 + 위상 직접 추정) |
| 입력 표현 | log(1+\|STFT\|), n_fft 512 | 압축 크기(지수 0.3)와 위상, n_fft 400 |
| 학습 | 배포 Train으로 학습 | 원 저자의 DNS Challenge 사전학습 가중치 사용 (추가 학습 없음) |

**모델의 핵심 원리:** STFT 크기와 위상을 2채널 입력으로 받아 dense 합성곱 인코더로 특징을 뽑고, 시간 축과 주파수 축을 번갈아 보는 Transformer 블록 4개로 넓은 문맥을 본다. 크기 디코더는 0~2 범위 마스크를 내고, 위상 디코더는 실수·허수 성분의 atan2로 위상을 직접 낸다. 위상까지 복원하므로 noisy 위상을 쓰는 마스크 방식의 한계를 넘을 수 있다. 원 논문은 PESQ를 흉내 내는 판별기(metric discriminator)와 위상 손실을 함께 써서 학습했다.

**선택 이유:** 1회차 분석에서 순간 잡음과 저주파 차량 잡음에 약했고, 시간 문맥이 좁은 것이 원인으로 보였다. MP-SENet은 시간·주파수 Transformer로 문맥이 넓고, VoiceBank+DEMAND 기준 PESQ-WB 3.5 이상으로 공개 모델 중 상위권이며 코드와 가중치가 MIT로 공개되어 있다. 히든 테스트셋에 처음 보는 잡음이 있으므로 다양한 잡음으로 학습한 DNS 가중치를 골랐다.

## 3. AI 제안을 직접 검증·수정한 부분

| 항목 | 내용 |
|---|---|
| 가중치 후보 비교 | Validation 표본 20개: VB 2.0182, DNS 3.4748 (잡음 입력 1.5064) → DNS 채택 |
| 전체 Validation | 164개 전체를 16-bit WAV로 저장한 뒤 계산: 3.1759 |
| 제출 형식 | `inference.py` → `check_output.py --clean`: 누락·추가 0, 형식·표본 수 이상 없음, 164개 모두 PESQ 계산됨 |
| 코드 수정 | 공식 추론 코드에서 학습용 의존성(pesq, joblib, librosa)을 빼고 torch·soundfile만으로 돌게 옮김. 무음 입력(0으로 나누기), 아주 짧은 입력, 8초 넘는 입력(구간 처리) 보호 추가. 첫 실행에서 float64/float32 자료형 오류가 나 수정 후 다시 검증 |
| 가중치 동일성 | 공식 `g_best_dns`와 SHA-256 일치 (`97a77ba6…5e7206`) |
| 청취 확인 | (팀원이 직접 들어 본 결과 기입) |

## 4. 변경 전후 Validation 비교 (164개)

| | PESQ-WB | SNR (dB) |
|---|---|---|
| 잡음 입력 | 1.3947 | 9.63 |
| 1회차 MaskCNN | 1.6922 | 13.06 |
| **2회차 MP-SENet DNS** | **3.1759** | **18.23** |

## 5. 참고한 문헌·코드·데이터

- Y.-X. Lu, Y. Ai, Z.-H. Ling, "MP-SENet: A Speech Enhancement Model with Parallel Denoising of Magnitude and Phase Spectra", Interspeech 2023.
- 공식 코드와 가중치: github.com/yxlu-0102/MP-SENet (커밋 `89932cf`, MIT License). 모델 코드와 `best_ckpt/g_best_dns`를 그대로 사용.
- DNS Challenge 데이터 (Microsoft): 원 저자가 가중치 학습에 사용. 우리가 직접 쓰지 않음.

## 6. 다음 회차 계획

배포 Train 데이터로 DNS 가중치를 미세조정(GPU 필요)하고, PCS 후처리를 전체 Validation으로 확인한다 (표본 41개에서 3.26 → 3.34 관찰).
