import glob
import os


def count_split(split: str) -> None:
    files = sorted(glob.glob(os.path.join("datasets", "shuttle", "labels", split, "*.txt")))
    c0 = 0
    c1 = 0
    has_0 = 0
    has_1 = 0
    empty = 0

    for p in files:
        with open(p, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        if not lines:
            empty += 1
            continue
        f0 = False
        f1 = False
        for ln in lines:
            cls_id = int(ln.split()[0])
            if cls_id == 0:
                c0 += 1
                f0 = True
            elif cls_id == 1:
                c1 += 1
                f1 = True
        has_0 += int(f0)
        has_1 += int(f1)

    print(f"[{split}] Tong anh: {len(files)} | Rong: {empty}")
    print(f"  - Cau (0): {c0} boxes (trong {has_0} anh)")
    print(f"  - Vot (1): {c1} boxes (trong {has_1} anh)")


if __name__ == "__main__":
    count_split("train")
    count_split("val")