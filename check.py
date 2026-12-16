"""Пересчёт по chat_id. Входы — исходный CSV и прогноз, опционально решения по части строк."""

import csv
import sys
from pathlib import Path

from prices import load
from solve import save


def predictions(file):
    with open(file, encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        assert next(r) == ["chat_id", "target_price"]
        rows = list(r)
        p = dict(rows)
        assert len(p) == len(rows) and all(p.values())
    return p


if __name__ == "__main__":
    rows = load(sys.argv[1])
    p = predictions(sys.argv[2])
    assert set(p) == {r[0] for r in rows}
    if len(sys.argv) == 5:
        overrides = predictions(sys.argv[3])
        assert overrides.keys() <= p.keys()
        p.update(overrides)
        save(Path(sys.argv[4]), rows, [p[r[0]] for r in rows])
    else:
        from prices import score

        if rows[0][3] is not None:
            score(rows, [p[r[0]] for r in rows])
        print(len(p), "идентификаторов, формат корректен")
