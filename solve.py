"""Обучение моделей и получение предсказаний для val.csv и test.csv."""

import argparse
import csv
from pathlib import Path

import numpy as np

from combine import pick, proposals
from prices import find, load, score

TH = {"Goods": 0.50, "Transport": 0.425, "Realty": 0.40, "Services": 0.35}


def save(path, rows, answers):
    assert len({r[0] for r in rows}) == len(rows) == len(answers)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        for (chat, _, msgs, _), s in zip(rows, answers, strict=True):
            assert s == "NONE" or (s and any(s in z["text"] and not z["side"] for z in msgs)), (chat, s)
            writer.writerow([chat, s])
    if all(r[3] is not None for r in rows):
        score(rows, answers)


def choose(rows, prob):
    return [opts[0][1] if opts and opts[0][0] >= TH[a] else "NONE" for i, a, m, opts in groups(rows, prob)]


def groups(rows, probs):
    """Собираем уверенность модели по всем ценам одного чата."""
    k = 0
    for i, (_, a, m, _) in enumerate(rows):
        opts = []
        for j, z in enumerate(m):
            if z["side"]:
                continue
            for p in find(z["text"]):
                opts.append((probs[k], p[0], j, p.start()))
                k += 1
        yield i, a, m, sorted(opts, reverse=True)


def run():
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path, help="Каталог с тремя исходными CSV")
    cli.add_argument("--out", type=Path, default=Path("run"))
    cli.add_argument("--fast", action="store_true", help="Только CatBoost")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    train, val, test = [load(args.data / (s + ".csv")) for s in ("train", "val", "test")]
    # Оценочные метки отделены до построения признаков.
    rows = [(id_, a, m, None) for id_, a, m, t in val + test]
    from rank import rank

    candidates, cat = rank(train, rows)
    np.save(args.out / "cat.npy", cat)
    answers = choose(rows, cat)
    if not args.fast:
        from context import predict

        ep = []
        for items, p in predict(train, rows):
            assert list(candidates) == items
            np.save(args.out / f"context{len(ep)}.npy", p)
            ep.append(p)
            if len(ep) == 2:
                break
        _, new = rank(train, rows, revised=True)
        np.save(args.out / "revised.npy", new)
        answers = [pick(a, opts) for a, opts in proposals(rows, (cat + ep[0] + ep[1]) / 3, new)]
    save(args.out / "val_auto.csv", val, answers[: len(val)])
    save(args.out / "answer.csv", test, answers[len(val) :])


if __name__ == "__main__":
    run()
