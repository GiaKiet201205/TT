import os
import shutil
from ultralytics import YOLO


def train() -> None:
    # Khuyên dùng "yolov8m.pt" nếu GPU >= 8GB VRAM, hoặc "yolov8s.pt" nếu GPU 4-6GB VRAM
    base_weights = "yolov8s.pt"
    print(f"Khoi tao huan luyen moi tu: {base_weights}")
    model = YOLO(base_weights)

    results = model.train(
        data="shuttle_dataset.yaml",
        epochs=150,
        imgsz=1280,         # Tăng độ phân giải để bắt rõ cầu nhỏ và khung vợt mảnh
        batch=4,            # Nếu GPU khỏe có thể tăng lên 8
        patience=35,
        lr0=0.01,
        mosaic=0.7,
        close_mosaic=20,    # Tắt mosaic 20 epoch cuối để học đúng kích thước cầu/vợt thật
        mixup=0.0,
        degrees=10.0,       # Giúp nhận diện vợt ở nhiều góc nghiêng khi vung/đập
        scale=0.25,
        fliplr=0.5,
        erasing=0.15,
        hsv_s=0.45,
        hsv_v=0.45,
        cls=1.0,            # Tăng nhẹ trọng số phân biệt lớp cầu / vợt / nền
        name="badminton_shuttle_det_v2",
        exist_ok=True,
        device=0,
    )

    best_pt = os.path.join(str(results.save_dir), "weights", "best.pt")
    if os.path.exists(best_pt):
        shutil.copy2(best_pt, "shuttle_det.pt")
        print(f"[train_shuttle] Da cap nhat shuttle_det.pt tu: {best_pt}")
    else:
        print(f"[train_shuttle] Hoan tat. Hay copy {best_pt} ra shuttle_det.pt")


if __name__ == "__main__":
    train()