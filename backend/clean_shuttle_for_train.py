import glob
import os
import shutil


def get_classes(lbl_path: str) -> set[int]:
    cls_set = set()
    if not os.path.exists(lbl_path):
        return cls_set
    with open(lbl_path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                cls_set.add(int(ln.split()[0]))
    return cls_set


def main() -> None:
    base_dir = os.path.join("datasets", "shuttle")
    pending_img = os.path.join(base_dir, "pending_racket", "images")
    pending_lbl = os.path.join(base_dir, "pending_racket", "labels")
    os.makedirs(pending_img, exist_ok=True)
    os.makedirs(pending_lbl, exist_ok=True)

    kept_both = 0
    kept_racket_only = 0
    moved_missing_racket = 0

    for split in ("train", "val"):
        img_dir = os.path.join(base_dir, "images", split)
        lbl_dir = os.path.join(base_dir, "labels", split)
        for img_path in sorted(glob.glob(os.path.join(img_dir, "*"))):
            stem = os.path.splitext(os.path.basename(img_path))[0]
            lbl_path = os.path.join(lbl_dir, f"{stem}.txt")
            cls_set = get_classes(lbl_path)

            if 1 in cls_set:
                if 0 in cls_set:
                    kept_both += 1
                else:
                    kept_racket_only += 1
            else:
                shutil.move(img_path, os.path.join(pending_img, os.path.basename(img_path)))
                if os.path.exists(lbl_path):
                    shutil.move(lbl_path, os.path.join(pending_lbl, os.path.basename(lbl_path)))
                moved_missing_racket += 1

    print(f"Giu lai de train sach: {kept_both} anh (co ca Cau+Vot) + {kept_racket_only} anh (chi co Vot).")
    print(f"Da tam cat {moved_missing_racket} anh thieu nhan Vot sang datasets/shuttle/pending_racket/")


if __name__ == "__main__":
    main()