import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

AI_ROOT = Path(__file__).resolve().parents[2]
QODE_DIR = AI_ROOT / "data" / "raw" / "qode" / "data"
STATEFARM_CSV = AI_ROOT / "data" / "raw" / "statefarm" / "driver_imgs_list.csv"
OUTPUT = AI_ROOT / "reports" / "metrics" / "behavior_qode_analysis.json"
QODE_CLASSES = ["arkaya_bakma", "esneme", "etrafa_bakinma", "sigara_icme", "su_icme", "telefonla_konusma"]
STATEFARM_NAME = re.compile(r"^(p\d{3})_(img_\d+\.jpg)$")


def load_statefarm_index():
    index = {}
    if not STATEFARM_CSV.exists():
        return index
    for line in STATEFARM_CSV.read_text(encoding="utf-8").splitlines()[1:]:
        subject, class_name, image = line.strip().split(",")
        index[image] = (subject, class_name)
    return index


def main():
    statefarm_index = load_statefarm_index()
    summary = {}
    for split in ("train", "validation"):
        per_class = defaultdict(Counter)
        statefarm_classes = defaultdict(Counter)
        subjects = defaultdict(set)
        for path in sorted(QODE_DIR.glob(f"{split}-*.parquet")):
            table = pq.read_table(path)
            images = table.column("image").to_pylist()
            labels = table.column("label").to_pylist()
            for item, label in zip(images, labels):
                name = item.get("path") or ""
                class_name = QODE_CLASSES[label]
                match = STATEFARM_NAME.match(name)
                if match:
                    per_class[class_name]["statefarm"] += 1
                    subjects[class_name].add(match.group(1))
                    original = statefarm_index.get(match.group(2))
                    if original:
                        statefarm_classes[class_name][original[1]] += 1
                else:
                    prefix = name.split("_")[0] if "_" in name else "khac"
                    per_class[class_name][f"khac:{prefix}"] += 1
        summary[split] = {
            class_name: {
                "nguon": dict(per_class[class_name]),
                "lop_state_farm_goc": dict(statefarm_classes[class_name]),
                "so_tai_xe_state_farm": len(subjects[class_name]),
            }
            for class_name in QODE_CLASSES
        }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
