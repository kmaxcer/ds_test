"""python audit.py data run — проверка выделения цен и влияния порядка."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

from combine import pick, proposals, threshold
from prices import find, load, score
from turns import relative, scan, value


def audit(rows, ref=None):
    counts = Counter()
    for _, a, m, t in rows:
        if t == "NONE":
            continue
        msgs = [z["text"] for z in m if not z["side"]]
        buyer = [p[0] for s in msgs for p in find(s)]
        revised = [p[0] for s in msgs for p in scan(s)]
        counts["positive"] += 1
        counts["literal"] += any(t in s for s in msgs)
        counts["old"] += t in buyer
        counts["new"] += t in revised
        if len(set(buyer)) < 2:
            continue
        last = [(p[0], z["side"]) for z in m for p in find(z["text"])][-1]
        counts["multiple"] += 1
        counts["first_buyer"] += buyer[0] == t
        counts["last_buyer"] += buyer[-1] == t
        counts["last_chat"] += last[0] == t
        counts["seller_last"] += last[1]
        counts["seller_last_correct"] += last[1] and last[0] == t
        numeric = [s for s in buyer if value(s)]
        if numeric and 1 < relative(value(numeric[-1]), value(numeric[0])) <= 1.55:
            counts["rising"] += 1
            counts["rising_first"] += numeric[0] == t
            counts["rising_last"] += numeric[-1] == t
    print(dict(counts))


if __name__ == "__main__":
    data, run = map(Path, sys.argv[1:])
    val = load(data / "val.csv")
    audit(val)
    rows = val + load(data / "test.csv")
    c, b1, b2, updated = [np.load(run / (n + ".npy")) for n in ("cat", "context0", "context1", "revised")]
    votes = list(proposals(rows, (c + b1 + b2) / 3, updated))[: len(val)]
    print("Без бонуса за порядок")
    default = [pick(a, o, 0) for a, o in votes]
    score(val, default)
    print("С бонусом за порядок")
    answers = [pick(a, o) for a, o in votes]
    score(val, answers)
    print("Изменений", sum(x != y for x, y in zip(default, answers)))
    old = (2 * c + b1 + b2) / 4
    first = []
    last = []
    best = []
    k = 0
    for _, a, m, _ in val:
        options = []
        for z in m:
            if z["side"]:
                continue
            for p in find(z["text"]):
                if old[k] >= threshold[a]:
                    options.append((old[k], p[0]))
                k += 1
        first.append(options[0][1] if options else "NONE")
        last.append(options[-1][1] if options else "NONE")
        best.append(max(options)[1] if options else "NONE")
    for name, pred in zip(
        ["v1 первый уверенный", "v1 последний уверенный", "v1 самый уверенный"], [first, last, best]
    ):
        print(name)
        score(val, pred)
