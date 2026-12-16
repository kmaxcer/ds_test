"""Самый простой ориентир: последняя цена в репликах покупателя."""

from pathlib import Path

from prices import load
from solve import save
from turns import scan


def last_buyer_price(messages):
    found = [p[0] for z in messages if not z["side"] for p in scan(z["text"])]
    return found[-1] if found else "NONE"


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        raise SystemExit("usage: python baseline.py val.csv predictions.csv")
    rows = load(Path(sys.argv[1]))
    save(Path(sys.argv[2]), rows, [last_buyer_price(m) for _, _, m, _ in rows])
