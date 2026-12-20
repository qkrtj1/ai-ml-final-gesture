# 손짓으로 반응하는 설치 작품: 제스처 5종 분류
Hands-free gesture input for interactive installations · AI & Machine Learning Final Project · 20232559 박서현

웹캠 영상 → BlazePose 3D 키포인트(33관절 × xyz) → 1초(30프레임) 창 분류 → 작품 이벤트

| 클래스 | 정답 기준 | 작품 이벤트 |
|---|---|---|
| wave 손 흔들기 | 한 손이 어깨선 위에 있는 동안 좌우로 2번 이상 | 시작 / 인사 |
| clap 박수 | 가슴 앞에서 두 손이 2번 이상 마주침 | 확인 |
| jump 점프 | 두 발이 바닥에서 떨어졌다 착지 (팔을 들어도 점프가 우선) | 효과 터뜨리기 |
| hands_up 두 팔 들기 | 두 손이 머리 위로 올라가 1초쯤 유지 | 선택 / 환호 |
| idle 대기 | 위 동작이 아닌 모든 것 (서 있기, 작은 손짓) | 반응 없음 |

## 1. 설치 / Setup
- Python 3.10
```
pip install -r requirements.txt
```
결과 수치는 Python 3.13 · torch 2.16 (CPU) · numpy 2.5 에서 나온 값입니다. 다른 버전에서는 소수점 아래가 조금 다를 수 있습니다.

## 2. 재실행 순서 / Rerun order
레포에는 영상 없이 키포인트(.npz)만 들어 있어서 **p1은 건너뛰고 p1_1부터** 실행하면 됩니다.

| 단계 | 명령 | 결과 |
|---|---|---|
| p1 (선택) | `python scripts/p1_create_raw_keypoints.py` | `data/video_list.csv`의 유튜브 영상 → `data/raw_keypoints/<class>/*.npz` |
| p1 테스트 (선택) | `python scripts/p1_create_raw_keypoints.py --test` | `data/test_videos/<class>/*.mov` → `data/test_keypoints/<class>/*.npz` |
| p1_1 | `python scripts/p1_1_select_videos.py` | 후보 중 클래스당 5개 선택 → `data/selection.csv` |
| p2 | `python scripts/p2_create_dataset.py` | 30fps로 맞춘 1초 창, 영상 단위 분할 → `data/dataset/` |
| p3 | `python scripts/p3_1_run_experiments.py` | 실험 E0–E6 (영상 단위 5-fold) → `results/experiments/`, `checkpoints/final.pth` |
| p4 | `python scripts/p4_predict.py` | 테스트 영상 평가, 혼동 행렬 → `results/test/final/` |
| p5 (데모) | `python scripts/p5_demo_video.py` | 테스트 영상 위에 예측 표시 → `results/demo/demo.mp4` (영상 필요) |
| p6 | `python scripts/p6_report_figures.py` | 보고서 그림 → `results/figures/` |

## 3. 학습 명령 / Training
실험 표 전체 (약 2분, CPU): `python scripts/p3_1_run_experiments.py`

모델 하나만 학습 (p2 기본 분할 = fold 0):
```
python scripts/p3_train_mlp.py                       # E0 베이스라인 MLP (raw 30x99)
python scripts/p3_train_mlp.py --norm --mirror       # 최종 E4: 정규화 + 좌우 반전
python scripts/p3_train_mlp.py --norm --mirror --model cnn   # E6: 같은 입력, 1D-CNN
```
옵션: `--norm` 몸통 길이 정규화 · `--smooth` 5프레임 평균 · `--vel` 속도 추가 · `--mirror` 좌우 반전(학습만) · `--clean` 라벨 규칙에 맞는 학습 창만 · `--cap N` 영상당 창 수 제한

하이퍼파라미터: Adam lr 1e-3, batch 16, 30 epochs, 검증 정확도가 가장 높은 epoch 저장 (수업 베이스라인과 같음), 시드 42.

## 4. 데모 실행 / Demo
- 키포인트 파일 하나 예측: `python scripts/p4_predict.py --input data/test_keypoints/wave/<file>.npz`
- 데모 영상 만들기: 테스트 영상을 `data/test_videos/<class>/`에 넣고 `python scripts/p5_demo_video.py`
  (영상은 레포에 없음. 데모 MP4는 E-class에 제출)

## 5. 결과 요약 / Results
실험 표 (검증 = 영상 단위 5-fold 평균, `results/experiments/experiments.csv`)

| 실험 | 바꾼 것 | 입력 | 학습 | 검증 | 검증(영상) |
|---|---|---|---|---|---|
| E0 | baseline MLP (raw 30x99) | 30x99 | 95.4 | 60.2 | 60.0 |
| E1 | + normalize by torso length | 30x99 | 95.9 | 63.7 | 68.0 |
| E2 | E1 + 5-frame smoothing | 30x99 | 94.8 | 59.6 | 56.0 |
| E3 | E1 + velocity (30x198) | 30x198 | 86.0 | 53.7 | 68.0 |
| E4 | E1 + mirror augmentation | 30x99 | 97.4 | 65.9 | 64.0 |
| E5 | E4 + rule-based window cleaning | 30x99 | 95.7 | 63.5 | 68.0 |
| E6 | E4 input, 1D-CNN | 30x99 | 98.0 | 66.3 | 60.0 |

최종 모델: **final** 설정 (norm, mirror), `checkpoints/final.pth`

테스트 (직접 촬영, 학습·검증에 쓰지 않음, `results/test/`)

| 모델 | 창 정확도 | 영상 정확도 |
|---|---|---|
| 베이스라인 E0 | 6.6% (151창) | 1/10 |
| 최종 | 11.3% (151창) | 1/10 |

![test confusion](results/figures/test_confusion.png)

![experiments](results/figures/experiments_bar.png)

## 6. 데이터 출처 / Data sources
- 학습·검증: YouTube 공개 영상 (쇼츠·스톡 클립). 후보 목록 `data/video_list.csv`, 선택 결과와 점수 `data/selection.csv`
- 테스트: 직접 촬영 (학습이 끝난 뒤, 유튜브에 없는 사람·장소·기기). 원본 영상은 올리지 않고 키포인트만 포함

## 7. 폴더 구조
```
scripts/  p1 키포인트 추출 · p1_1 영상 선택 · p2 데이터셋 · p3 학습/실험 · p4 평가 · p5 데모 · p6 그림
utils/    data.py (로드·30fps·창) · features.py (정규화·스무딩·속도·좌우 반전) · models.py (MLP·1D-CNN)
data/     raw_keypoints/<class>/ · test_keypoints/<class>/ · dataset/ · video_list.csv · selection.csv
checkpoints/  E0–E6.pth (fold 0), final.pth
results/  experiments/ · test/ · figures/
```
