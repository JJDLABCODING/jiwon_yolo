"""YOLO11 학습 스크립트 (콜라 / 킥보드).

사용법
    python train.py                 # learning rate, epoch, early stop을 메뉴에서 고른다
    python train.py --yes           # 묻지 않고 추천값으로 바로 학습
    python train.py --lr 0.001 --epochs 200 --patience 30

동작
    1. 이미지/ 아래의 모든 클래스 폴더를 찾는다 (나중에 폴더를 추가해도 자동으로 포함된다).
    2. 각 이미지와 이름이 같은 .txt 라벨을 확인하고, 폴더별로 train/val을 나눈다 (기본 8:2).
    3. dataset/ 폴더에 train.txt, val.txt, data.yaml을 만든다 (원본 이미지는 옮기지 않는다).
    4. YOLO11 사전학습 모델에서 시작해 학습하고, 결과를 runs/ 폴더에 저장한다.
"""

from __future__ import annotations

# Avast의 HTTPS 검사 때문에 사전학습 가중치 다운로드가 인증서 오류로 실패한다.
# ultralytics를 import하기 전에 Windows 인증서 저장소를 쓰도록 바꾼다.
import truststore

truststore.inject_into_ssl()

import argparse  # noqa: E402
import random  # noqa: E402
from pathlib import Path  # noqa: E402

import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "이미지"
CLASSES_FILE = IMAGE_DIR / "classes.txt"
DATASET_DIR = ROOT / "dataset"
RUNS_DIR = ROOT / "runs"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# (값, 설명) — 첫 번째 항목이 추천 기본값
LR_CHOICES = [
    (0.01, "SGD 기본값, 가장 많이 사용 (추천)"),
    (0.001, "AdamW 사용, 학습이 불안정할 때"),
]
EPOCH_CHOICES = [
    (100, "일반적인 값 (추천)"),
    (50, "빠른 확인용"),
    (200, "성능을 더 끌어올릴 때"),
    (300, "데이터가 적거나 오래 학습할 때"),
]
PATIENCE_CHOICES = [
    (50, "50 epoch 동안 나아지지 않으면 멈춤 (추천)"),
    (30, "빨리 끝내고 싶을 때"),
    (20, "더 빨리 끝내고 싶을 때"),
    (100, "Ultralytics 기본값"),
    (0, "early stop 끄기"),
]
MODEL_CHOICES = [
    ("yolo11n.pt", "nano: 가장 가볍고 빠름, CPU 학습에 적합 (추천)"),
    ("yolo11s.pt", "small: 조금 더 정확, 학습이 약 2~3배 느림"),
    ("yolo11m.pt", "medium: 더 정확, CPU에서는 매우 느림"),
]


# ------------------------------------------------------------------ 값 고르기
def choose(title: str, choices: list[tuple], cast=float):
    """번호로 고르거나 값을 직접 입력한다. 그냥 Enter를 누르면 첫 번째(추천) 값."""
    print(f"\n[{title}]")
    for i, (value, desc) in enumerate(choices, 1):
        print(f"  {i}. {value:<12} {desc}")
    while True:
        raw = input(f"번호 또는 값 입력 (Enter = {choices[0][0]}): ").strip()
        if not raw:
            return choices[0][0]
        # 목록 번호 범위 안의 숫자는 번호로 보고, 그 밖의 값(예: epoch 150)은 직접 입력한 값으로 본다
        if raw.isdigit() and 1 <= int(raw) <= len(choices):
            return choices[int(raw) - 1][0]
        try:
            return cast(raw)
        except ValueError:
            print("  잘못된 입력입니다. 다시 입력하세요.")


def pick_optimizer(lr: float) -> str:
    # optimizer='auto'는 lr0를 무시하므로, 고른 learning rate가 적용되도록 직접 지정한다.
    return "SGD" if lr >= 0.005 else "AdamW"


# ------------------------------------------------------------- 데이터 준비
def load_classes() -> list[str]:
    if not CLASSES_FILE.exists():
        raise SystemExit(f"클래스 목록이 없습니다: {CLASSES_FILE}")
    names = [c.strip() for c in CLASSES_FILE.read_text(encoding="utf-8").splitlines() if c.strip()]
    if not names:
        raise SystemExit(f"클래스 목록이 비어 있습니다: {CLASSES_FILE}")
    return names


def check_label(label: Path, nc: int) -> str | None:
    """라벨 파일에 문제가 있으면 이유를 돌려준다."""
    for n, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            return f"{n}번째 줄 값 개수가 5개가 아님"
        try:
            cls = int(parts[0])
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            return f"{n}번째 줄 숫자가 아님"
        if not 0 <= cls < nc:
            return f"{n}번째 줄 클래스 번호 {cls}가 classes.txt 범위(0~{nc - 1}) 밖"
        if not all(0 <= v <= 1 for v in coords):
            return f"{n}번째 줄 좌표가 0~1 범위 밖"
    return None


def prepare_dataset(names: list[str], val_ratio: float, seed: int) -> Path:
    folders = sorted(p for p in IMAGE_DIR.iterdir() if p.is_dir())
    if not folders:
        raise SystemExit(f"{IMAGE_DIR} 아래에 이미지 폴더가 없습니다.")

    rng = random.Random(seed)
    train, val = [], []
    print("\n[데이터]")
    for folder in folders:
        images = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in IMAGE_EXTS and not p.stem.endswith("_box")  # 확인용 이미지 제외
        )
        usable, no_label, bad = [], 0, []
        for img in images:
            label = img.with_suffix(".txt")
            if not label.exists():
                no_label += 1
                continue
            problem = check_label(label, len(names))
            if problem:
                bad.append(f"{label.name}: {problem}")
                continue
            usable.append(img)
        rng.shuffle(usable)
        n_val = max(1, round(len(usable) * val_ratio)) if len(usable) > 1 else 0
        val += usable[:n_val]
        train += usable[n_val:]
        print(f"  {folder.name}: 사용 {len(usable)}장 (train {len(usable) - n_val} / val {n_val})"
              + (f", 라벨 없음 {no_label}장 제외" if no_label else "")
              + (f", 라벨 오류 {len(bad)}장 제외" if bad else ""))
        for b in bad[:5]:
            print(f"    - {b}")

    if not train or not val:
        raise SystemExit("학습에 쓸 수 있는 이미지가 부족합니다.")

    DATASET_DIR.mkdir(exist_ok=True)
    (DATASET_DIR / "train.txt").write_text("\n".join(str(p) for p in train) + "\n", encoding="utf-8")
    (DATASET_DIR / "val.txt").write_text("\n".join(str(p) for p in val) + "\n", encoding="utf-8")
    data_yaml = DATASET_DIR / "data.yaml"
    data = {
        "path": str(DATASET_DIR),
        "train": "train.txt",
        "val": "val.txt",
        "names": dict(enumerate(names)),
    }
    data_yaml.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"  합계: train {len(train)}장 / val {len(val)}장 → {data_yaml}")
    return data_yaml


# -------------------------------------------------------------------- 실행
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="YOLO11 학습 (콜라 / 킥보드)")
    ap.add_argument("--lr", type=float, help="learning rate (lr0). 추천 0.01")
    ap.add_argument("--epochs", type=int, help="epoch 수. 추천 100")
    ap.add_argument("--patience", type=int, help="early stop: 이 epoch 동안 나아지지 않으면 멈춤 (0 = 끄기). 추천 50")
    ap.add_argument("--model", help="YOLO11 모델 (yolo11n.pt / yolo11s.pt / yolo11m.pt). 추천 yolo11n.pt")
    ap.add_argument("--optimizer", choices=["SGD", "AdamW", "Adam"], help="지정하지 않으면 learning rate에 맞춰 자동 선택")
    ap.add_argument("--imgsz", type=int, default=640, help="학습 이미지 크기 (기본 640)")
    ap.add_argument("--batch", type=int, default=16, help="배치 크기 (기본 16)")
    ap.add_argument("--val-ratio", type=float, default=0.2, help="검증 데이터 비율 (기본 0.2)")
    ap.add_argument("--seed", type=int, default=0, help="train/val 분할과 학습의 난수 시드")
    ap.add_argument("--device", default=None, help="cpu, 0(NVIDIA GPU) 등. 기본: GPU가 있으면 GPU, 없으면 CPU")
    ap.add_argument("--workers", type=int, default=4, help="데이터 로더 프로세스 수 (기본 4)")
    ap.add_argument("--name", default=None, help="결과 폴더 이름 (runs/<name>)")
    ap.add_argument("--yes", "-y", action="store_true", help="묻지 않고 지정하지 않은 값은 추천값 사용")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    def resolve(value, title, choices, cast):
        if value is not None:
            return value
        return choices[0][0] if args.yes else choose(title, choices, cast)

    model_name = resolve(args.model, "모델", MODEL_CHOICES, str)
    lr = resolve(args.lr, "learning rate", LR_CHOICES, float)
    epochs = resolve(args.epochs, "epoch", EPOCH_CHOICES, int)
    patience = resolve(args.patience, "early stop (patience)", PATIENCE_CHOICES, int)
    optimizer = args.optimizer or pick_optimizer(lr)

    import torch
    from ultralytics import YOLO

    device = args.device or ("0" if torch.cuda.is_available() else "cpu")

    names = load_classes()
    data_yaml = prepare_dataset(names, args.val_ratio, args.seed)

    print("\n[학습 설정]")
    print(f"  모델 {model_name} | learning rate {lr} ({optimizer}) | epoch {epochs} | "
          f"early stop {patience if patience else '끔'} | imgsz {args.imgsz} | batch {args.batch} | device {device}")
    if device == "cpu":
        print("  CPU로 학습합니다. 시간이 오래 걸릴 수 있습니다.")

    model = YOLO(model_name)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        patience=patience,
        lr0=lr,
        optimizer=optimizer,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        seed=args.seed,
        project=str(RUNS_DIR),
        name=args.name or f"{Path(model_name).stem}_lr{lr}_e{epochs}_p{patience}",
        exist_ok=False,
        plots=True,
    )

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    print("\n[완료]")
    print(f"  결과 폴더: {save_dir}")
    print(f"  최고 성능 모델: {best}")
    metrics = getattr(model.trainer, "metrics", None) or {}
    for key, label in [("metrics/mAP50(B)", "mAP50"), ("metrics/mAP50-95(B)", "mAP50-95"),
                       ("metrics/precision(B)", "precision"), ("metrics/recall(B)", "recall")]:
        if key in metrics:
            print(f"  {label}: {metrics[key]:.3f}")


if __name__ == "__main__":  # Windows에서 데이터 로더 멀티프로세싱에 필요
    main()
