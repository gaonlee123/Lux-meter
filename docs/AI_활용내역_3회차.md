# AI 활용 내역서 · 3회차 (최종)

> 팀명: 1조 조도계 · 제출 회차: 3회차 · 제출일: 2026-12-13 · 저장소: https://github.com/gaonlee123/Lux-meter · 태그: `v3-final`

## 1. 사용한 AI와 목적

| AI 모델 | 목적 |
|---|---|
| Claude (Anthropic, Claude Code) | 미세조정·추가 잡음 학습 코드와 Colab 노트북 작성, 외부 잡음 변환·평가셋 스크립트, PCS 후처리 구현, γ 스윕과 평가, 제출용 `inference.py`·`check_output.py`·README 정리 |

**핵심 질문과 답변 요약**
- Q. 2회차(리더보드 2.84)에서 더 올리려면? → A. DNS 가중치를 배포 Train으로 미세조정하고(Validation 3.18 → 3.32), 평가는 학습에 쓰지 않은 외부 잡음으로 따로 재서 히든 테스트에 가까운 기준을 만든다.
- Q. 히든 테스트에는 처음 보는 잡음이 있는데? → A. NOISEX-92, ESC-50, DEMAND 일부를 3초 조각으로 바꿔 학습에 섞고(S6), 평가는 같은 녹음이 아닌 구간·범주로 나눠 쟀다.
- Q. PCS 후처리는 켜는가? → A. 평가 지표가 PESQ-WB 평균뿐이므로 켠다. γ는 S6 출력으로 1.0~1.4를 스윕해 골랐다.

## 2. 이전 회차 대비 달라진 점

| | 2회차 | 3회차 |
|---|---|---|
| 가중치 | DNS 사전학습 그대로 | DNS 가중치를 배포 Train으로 미세조정(S4-A) 후 외부 잡음을 40% 섞어 추가 학습(S6) |
| 후처리 | 없음 | PCS γ 1.3 (기본 적용) |
| 평가 | Validation 164개 | Validation 164개 + 외부 잡음 평가셋 268개 |

**S7(DEMAND 6곳 추가 학습): 시도했으나 채택하지 않음.** S6 위에 DEMAND 군중·실내 잡음 6곳을 추가해 90분 학습(epoch 5 선택). PCS γ 1.3 기준 외부 평가셋 268개 3.1677(S6 3.1898), Validation 164개 3.4397(S6 3.4631)로 γ 1.0~1.4 전부에서 S6보다 낮아 S6를 유지했다.

## 3. AI 제안을 직접 검증·수정한 부분

| 항목 | 내용 |
|---|---|
| PCS 기본값 | README가 "SI-SDR 보존"을 이유로 PCS를 끈 상태였으나, 평가 지표가 PESQ-WB뿐임을 과제 개요로 다시 확인해 켰다. 추론 기본값이 γ 1.0(끔)이던 것을 1.3으로 수정 |
| γ 스윕 | S6 출력을 16-bit로 저장한 값 기준. Validation 164: 1.0 3.4063 / 1.1 3.4442 / 1.2 3.4638 / **1.3 3.4631** / 1.4 3.4453. 외부 평가셋 268: 3.1192 / 3.1604 / 3.1845 / **3.1898** / 3.1822. 두 셋이 모두 높고 처음 보는 잡음에 가까운 외부 평가셋이 최고인 1.3을 선택 |
| 제출 형식 | `inference.py` 기본값(γ 1.3)으로 Validation 164개 → `check_output.py --clean`: 입력 164 / 출력 164 / PESQ 계산 164, 평균 3.4631, "제출 형식 이상 없음" |
| 가중치 해시 | README의 SHA-256이 이전 가중치 값이어서 현재 `mpsenet_ft.pt`(`96653440…5b6bc`)로 바로잡음 |
| 한계 | 가장 어려운 샘플(0 dB 광대역·엔진·바람 잡음)은 PESQ가 1.7~2.1에 머문다. 범주별 평균이 낮은 잡음은 broadband_noise 2.77, hf_channel 2.83, destroyer_engine 3.01. 외부 평가셋의 일부 녹음은 학습 풀과 같은 파일의 다른 구간이라 완전한 미지 잡음이 아니다. 히든 테스트 점수는 Validation보다 낮을 것으로 예상 (2회차: Validation 3.18, 리더보드 2.84) |
| 청취 확인 | 잡음 종류가 다른 Validation 5개(alarm_siren, wind, aircraft_cockpit, broadband_noise, destroyer_engine, 모두 0 dB)와 점수가 가장 낮은 6개(PESQ 1.68~2.09)를 입력·출력·정답 순으로 직접 들었다. 모두 잡음이 줄고 음성이 자연스러웠다. 다만 점수가 낮은 파일은 귀에 거슬리지 않아도 정답 파형과의 차이(SI-SDR 6~15 dB)와 말 없는 구간의 잔여 잡음(예: destroyer_engine에서 정답 −66 dB, 출력 −48 dB) 때문에 PESQ가 낮게 나온다 |

## 4. 변경 전후 Validation 비교 (164개)

| | PESQ-WB |
|---|---|
| 잡음 입력 | 1.3947 |
| 1회차 MaskCNN | 1.6922 |
| 2회차 MP-SENet DNS | 3.1759 |
| 미세조정(S4-A), PCS 없음 | 3.3159 |
| S6, PCS 없음 | 3.4064 |
| **3회차 S6 + PCS γ 1.3** | **3.4631** |

## 5. 참고한 문헌·코드·데이터

- Y.-X. Lu 외, "MP-SENet", Interspeech 2023. 공식 코드·가중치 github.com/yxlu-0102/MP-SENet (커밋 `89932cf`, MIT).
- Y.-C. Chao 외, "Perceptual Contrast Stretching on Target Feature for Speech Enhancement", Interspeech 2022 (PCS).
- 외부 잡음 데이터(학습·평가에 사용): NOISEX-92 (spib.linse.ufsc.br), ESC-50 (CC BY-NC 3.0, github.com/karolpiczak/ESC-50), DEMAND (CC BY 4.0, Zenodo 1227121). 조교에게 외부 자료 사용 가능 여부를 질의해 "모든 방법 사용 가능"이라는 답변을 받았다.
- 배포 Train 데이터(미세조정), Validation 164개(epoch·γ 선택, 점수 확인). 원본 녹음은 저장소에 올리지 않았다.
