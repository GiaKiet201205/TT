import os
import shutil
from ultralytics import YOLO


def train():
    # Dùng yolov8s-pose.pt để bắt 4 góc sân chính xác hơn.
    # Nếu GPU báo thiếu VRAM (CUDA out of memory), đổi lại thành "yolov8n-pose.pt" và giảm batch=4.
    model = YOLO("yolov8s-pose.pt")

    results = model.train(
        data="court_dataset.yaml",
        epochs=150,
        imgsz=960,          # Tăng độ phân giải để 4 góc sân nét hơn trên video 16:9
        batch=8,
        patience=35,
        mosaic=0.0,         # Tắt mosaic để không bị cắt cụt 4 góc sân
        mixup=0.0,
        degrees=3.0,        # Góc xoay nhỏ vì camera quay sân cầu lông gần như ngang
        scale=0.20,
        perspective=0.0003,
        fliplr=0.5,         # Đã an toàn nhờ flip_idx: [1, 0, 3, 2] trong court_dataset.yaml
        erasing=0.20,       # Che ngẫu nhiên mảng nhỏ để model chịu được logo/VĐV che góc sân
        hsv_s=0.5,
        hsv_v=0.4,
        pose=18.0,          # Tăng trọng số pose loss để ưu tiên độ chính xác tọa độ 4 góc
        name="badminton_court_kpt_v3",
        device=0,
    )

    best_pt = os.path.join(str(results.save_dir), "weights", "best.pt")
    if os.path.exists(best_pt):
        shutil.copy2(best_pt, "court_kpt.pt")
        print(f"[train_court] Đã tự động cập nhật trọng số mới vào court_kpt.pt từ: {best_pt}")
    else:
        print(f"[train_court] Hoàn tất train. Hãy copy weights/best.pt từ {results.save_dir} vào court_kpt.pt")


if __name__ == "__main__":
    train()