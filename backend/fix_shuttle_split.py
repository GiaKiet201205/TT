import glob
import os
import random
import shutil


def get_classes(label_path: str) -> set[int]:
    classes = set()
    if not os.path.exists(label_path):
        return classes
    with open(label_path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                classes.add(int(ln.split()[0]))
    return classes


def move_pair(img_path: str, lbl_path: str, dst_split: str) -> None:
    base_dir = os.path.join("datasets", "shuttle")
    dst_img = os.path.join(base_dir, "images", dst_split, os.path.basename(img_path))
    dst_lbl = os.path.join(base_dir, "labels", dst_split, os.path.basename(lbl_path))
    if os.path.abspath(img_path) != os.path.abspath(dst_img):
        shutil.move(img_path, dst_img)
    if os.path.exists(lbl_path) and os.path.abspath(lbl_path) != os.path.abspath(dst_lbl):
        shutil.move(lbl_path, dst_lbl)


def main() -> None:
    random.seed(42)
    base_dir = os.path.join("datasets", "shuttle")
    with_racket = []
    only_shuttle = []

    for split in ("train", "val"):
        img_dir = os.path.join(base_dir, "images", split)
        lbl_dir = os.path.join(base_dir, "labels", split)
        for img_path in sorted(glob.glob(os.path.join(img_dir, "*"))):
            stem = os.path.splitext(os.path.basename(img_path))[0]
            lbl_path = os.path.join(lbl_dir, f"{stem}.txt")
            cls_set = get_classes(lbl_path)
            if 1 in cls_set:
                with_racket.append((img_path, lbl_path))
            else:
                only_shuttle.append((img_path, lbl_path))

    random.shuffle(with_racket)
    random.shuffle(only_shuttle)

    # Chia 15% ảnh có cả Vợt vào val để best.pt chấm điểm được cả 2 lớp
    val_racket_n = max(1, int(len(with_racket) * 0.15))
    val_other_n = max(1, int(len(only_shuttle) * 0.15))

    for img_p, lbl_p in with_racket[:val_racket_n]:
        move_pair(img_p, lbl_p, "val")
    for img_p, lbl_p in with_racket[val_racket_n:]:
        move_pair(img_p, lbl_p, "train")

    for img_p, lbl_p in only_shuttle[:val_other_n]:
        move_pair(img_p, lbl_p, "val")
    for img_p, lbl_p in only_shuttle[val_other_n:]:
        move_pair(img_p, lbl_p, "train")

    print(f"Da can bang lai val: {val_racket_n} anh co Vot + {val_other_n} anh con lai.")
    print(f"Canh bao: Co {len(only_shuttle)} anh chua co nhan Vot (1).")


if __name__ == "__main__":
    main()