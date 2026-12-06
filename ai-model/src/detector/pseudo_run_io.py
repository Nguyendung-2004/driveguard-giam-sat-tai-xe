import json

from common import PROCESSED

PSEUDO_DIR = PROCESSED / "pseudo"


def load_pseudo(source):
    path = PSEUDO_DIR / f"{source}.jsonl"
    records = {}
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        records[record["path"]] = record
    return records
