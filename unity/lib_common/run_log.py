"""学習の記録(1 行 1 記録の JSON)。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


def log(path: Path, record: dict) -> None:
    """1 行 1 記録の JSON(壁時計の時刻つき)で追記し、画面にも出す。"""
    record = {"time": datetime.now().isoformat(timespec="seconds"), **record}
    with path.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(record, ensure_ascii=False), flush=True)
