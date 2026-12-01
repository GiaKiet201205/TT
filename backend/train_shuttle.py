import os
from ultralytics import YOLO


def train() -> None:
    base_weights = "shuttle_det.pt" if os.path.exists("shuttle_det.pt") else "yolov8s.pt"
    print(f"Khoi tao huan luyen tu tep trong so: {base_weights}")
    model = YOLO(base_weights)
    model.train(
        data="shuttle_dataset.yaml",
        epochs=100,
        imgsz=960,
        batch=8,
        patience=25,
        lr0=0.002 if base_weights == "shuttle_det.pt" else 0.01,
        mosaic=0.5,
        mixup=0.0,
        scale=0.25,
        fliplr=0.5,
        hsv_s=0.45,
        hsv_v=0.45,
        name="badminton_shuttle_det",
        exist_ok=True,
        device=0,
    )


if __name__ == "__main__":
    train()