# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

콜라와 킥보드 이미지로 YOLO 객체 탐지 모델을 훈련하는 저장소입니다 (GitHub: `JJDLABCODING/jiwon_yolo`, 브랜치 `main`). 데이터 구조와 라벨 형식은 `README.md`에 있습니다.

## Git 규칙

1. **푸시하기 전에는 항상 pull 받을 내용이 있는지 먼저 확인한다.** `git fetch` 후 `git status -sb`로 원격이 앞서 있는지 보고, 앞서 있으면 `git pull` 후에 푸시한다.
2. **커밋 메시지는 항상 한국어로 자세하게 쓴다.** 첫 줄에 요약을 쓰고, 한 줄을 비운 뒤 무엇을 왜 바꿨는지 항목별로 적는다.
3. **사용자가 내리는 중요한 명령은 항상 이 파일에 기록한다.** 맞는 섹션이 있으면 그 섹션에, 없으면 아래 "지시 기록"에 날짜와 함께 남긴다.

- 커밋 작성자는 이 저장소에만 `foxbread0213-sketch <foxbread0213-sketch@users.noreply.github.com>`로 설정되어 있다 (사용자가 선택).
- GitHub는 100MB가 넘는 파일을 받지 않는다. `*.zip`(원본 데이터 압축본)과 `*_box.jpg`(확인용 이미지)는 `.gitignore`로 제외되어 있다.

## 학습 규칙

1. **모델은 YOLO11을 사용한다** (Ultralytics `yolo11*.pt`, 예: `yolo11n.pt`).
2. **학습 대상은 이 저장소의 `이미지/` 폴더에 있는 콜라와 킥보드다.** 클래스 번호는 `이미지/classes.txt`의 줄 순서를 따른다: 0 = 콜라, 1 = 킥보드.
3. **learning rate, epoch, early stop 값을 사용자가 고를 수 있게 한다.** 기본값은 아래 표를 따른다.
4. **학습 코드는 `train.py`에 작성한다.**

| 항목 | Ultralytics 인자 | 기본값 | 고를 수 있는 값 |
|---|---|---|---|
| learning rate | `lr0` | `0.01` | `0.01`: SGD 기본값, 가장 많이 쓴다. `0.001`: AdamW를 쓰거나 학습이 불안정할 때 |
| epoch | `epochs` | `100` | `50`: 빠른 확인용. `100`: 일반적. `200~300`: 데이터가 적거나 성능을 더 끌어올릴 때 |
| early stop | `patience` | `50` | `50`: 일반적 (검증 성능이 50 epoch 동안 나아지지 않으면 멈춤). `20~30`: 빨리 끝내고 싶을 때. `100`: Ultralytics 기본값. `0`: 끄기 |

- Ultralytics의 기본 `optimizer='auto'`는 `lr0`를 무시하고 learning rate를 스스로 정한다. 사용자가 고른 learning rate가 실제로 적용되려면 `train.py`에서 `optimizer`를 명시해야 한다 (`lr0=0.01`이면 `SGD`, `0.001`이면 `AdamW`).

## train.py

```
python train.py                                   # 모델, learning rate, epoch, early stop을 메뉴에서 고름 (Enter = 추천값)
python train.py --yes                             # 묻지 않고 추천값으로 학습
python train.py --lr 0.001 --epochs 200 --patience 30
python train.py --yes --epochs 1 --imgsz 320 --name _smoke_test   # 빠른 동작 확인 (약 30초)
```

- 실행할 때마다 `이미지/`의 모든 클래스 폴더를 다시 훑는다. 폴더별로 8:2(`--val-ratio`, 고정 `--seed`) 분할해 `dataset/train.txt`, `dataset/val.txt`, `dataset/data.yaml`을 다시 만든다. 그래서 새 이미지 폴더를 추가해도 코드를 고칠 필요가 없다. 클래스 이름은 `이미지/classes.txt`에서 읽는다.
- 라벨이 없거나 형식이 잘못된 이미지(클래스 번호 범위 밖, 좌표가 0~1 밖)는 제외하고 개수를 출력한다.
- `--optimizer`를 주지 않으면 `lr >= 0.005`이면 SGD, 아니면 AdamW를 쓴다 (`auto`는 lr0를 무시하기 때문).
- 결과는 `runs/<모델>_lr<lr>_e<epochs>_p<patience>/`에 저장되고, 최고 성능 모델은 `weights/best.pt`다. `runs/`, `dataset/`, `*.cache`(Ultralytics가 `이미지/` 안에 만듦), `*.pt`는 `.gitignore`로 제외되어 있다.
- CPU(Intel Core Ultra 7 258V) 기준으로 imgsz 320에서 1 epoch에 약 25초 걸린다. 기본 imgsz 640에서는 1 epoch에 몇 분이 걸릴 것으로 예상하니, 100 epoch는 몇 시간 단위다.

## 데이터 주의사항

- 각 클래스 폴더(`이미지/콜라`, `이미지/킥보드`)에 이미지와 이름이 같은 YOLO 라벨 `.txt`가 함께 있다. 이미지 폴더는 앞으로 더 추가된다.
- Ultralytics는 이미지 경로에 `/images/`가 없으면 같은 폴더의 같은 이름 `.txt`를 라벨로 읽는다. 그래서 지금 구조 그대로 쓸 수 있다. train/val 분할은 이미지 경로 목록 파일(`train.txt`, `val.txt`)로 만들고, 원본 `이미지/` 폴더는 옮기거나 바꾸지 않는다. 폴더 이름을 `images`로 바꾸면 이 동작이 깨진다.
- `*_box.jpg`가 섞여 있어도 학습 목록에 넣지 않는다.
- `sources.csv`는 이미지 출처 기록이라 학습과 관계없다.

## 환경

- 설치: `pip install -r requirements.txt` (`ultralytics`, `truststore`). 2026-11-20 기준 ultralytics 8.4.216, torch 2.15.0+cpu.
- **CPU로만 학습한다.** GPU는 Intel Arc 140V뿐이고 NVIDIA가 없어서 CUDA를 쓸 수 없다. `device="cpu"`를 쓴다. Intel GPU 가속(PyTorch XPU 빌드)은 설치하지 않았다.
- **이 PC는 Avast가 HTTPS를 검사한다.** 그래서 `yolo11n.pt` 같은 사전학습 가중치를 받을 때 `CERTIFICATE_VERIFY_FAILED`가 실제로 발생한다. `train.py` 맨 위에서 `ultralytics`를 import하기 전에 `import truststore; truststore.inject_into_ssl()`을 호출한다 (적용해서 다운로드되는 것 확인함).

## 지시 기록

- 2026-11-20: 이 CLAUDE.md를 사용자의 Git 규칙 3개, 학습 규칙 4개로 작성.
- 2026-11-20: 학습에 필요한 라이브러리 설치 (ultralytics, CPU용 torch). `requirements.txt` 추가.
- 2026-11-20: `train.py` 작성. 1 epoch 테스트 학습으로 데이터 준비 → 학습 → 검증 → 저장까지 동작 확인 (train 495 / val 124장).
