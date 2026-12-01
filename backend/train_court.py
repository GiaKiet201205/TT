from ultralytics import YOLO


def train():
    model = YOLO("yolov8n-pose.pt")
    model.train(
        data="court_dataset.yaml",
        epochs=120,
        imgsz=640,
        batch=16,
        patience=30,
        degrees=5.0,
        scale=0.25,
        perspective=0.0005,
        hsv_s=0.5,
        hsv_v=0.4,
        name="badminton_court_kpt_v2",
        device=0,
    )


if __name__ == "__main__":
    train()