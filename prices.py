import csv
import json
import re

import numpy as np


def load(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [
            (r["chat_id"], r["vertical"], json.loads(r["payload"]), r.get("target"))
            for r in csv.DictReader(f)
        ]


hide = re.compile(r"<[^<>]{1,60}>|\\u[0-9a-fA-F]{4}")
number = r"\d+(?:(?:[.,]\d+)|(?:[ \xa0]\d{3}(?!\d)))*"
unit = r"(?:тыс(?:яч[иуа]?|ч)?|тыщ[аиу]?|тысяч[иуа]?|млн|миллион(?:а|ов)?|мил|мл|лям(?:а|ов)?|кк?|[ткмk])"
rub = r"(?:руб(?:л(?:ей|я|ь))?|р|[₽$€])"
suffix = rf"(?:{unit}[. ]*{rub}|{unit}|{rub}|тр|тыр|т\. ?р\.?)"
words = r"миллион(?:а|ов)?|лям(?:а|ов)?|сотку|тысячу|полтинник|полтора|полмиллиона|тыщу|лимон|мильон"
price = re.compile(
    rf"({number})(?:[ \xa0]?(т\. ?р\.(?!\w)|{suffix})(?![а-яa-zё]))?|\b(?:{words})\b", re.IGNORECASE
)


def find(msg):
    return [p for p in price.finditer(hide.sub(lambda m: " " * len(m[0]), msg))]


def score(rows, predictions):
    scores = []
    for v in ["Goods", "Transport", "Realty", "Services"]:
        pairs = [(t, p) for (_, a, _, t), p in zip(rows, predictions, strict=True) if a == v]
        T = sum(t != "NONE" for t, p in pairs)
        P = sum(p != "NONE" for t, p in pairs)
        C = sum(p == t != "NONE" for t, p in pairs)
        scores.append(2 * C / (T + P) if T + P else 0.0)
        print(f"{v:10} {scores[-1]:.5f}  C={C} P={P} T={T}")
    print(f"Macro-F1  {np.mean(scores):.6f}")
    return np.mean(scores)
