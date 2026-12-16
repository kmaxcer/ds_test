"""Расширение ценовых фрагментов и признаки истории торга."""

import re

from prices import find, hide, price

# Отдельные числа, составные числительные и разные записи миллионов.
small = r"(?:один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять)"
tens = r"(?:десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто)"
hundred = r"(?:сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот)"
mil = r"(?:миллион(?:а|ов)?|милион(?:а|ов)?|лям(?:а|ов)?|млн|мил)"
thou = r"(?:тысяч[аиу]?|тыщ[аиу]?|тыс)"
money = r"(?:руб(?:лей|ля|ль)?|₽|р)"
compound = re.compile(
    rf"(?<!\w)(?:\d+[ ]*(?:{mil}|м|л)|миллион|лям)[ .]*(?:\d{{2,3}}(?:[ ]?(?:{thou}|тр|т|{money}))?|{hundred}|{tens})(?!\w)"
    rf"|\b(?:{small} +{hundred}|{hundred}(?: +{tens})?(?: +{small})?|{tens}(?: +{small})?|{small}|полтора|полмиллиона|сотку|полтинник|десятку|пят[её]рку|{mil}|тысячу|тысяча)(?: +(?:{mil}|{thou}))?(?: +{money})?\b"
    rf"|\b(?:тысяч|тыс|миллион|лям) +(?:за +)?\d+(?!\w)"
    rf"|(?<!\d)\d{{1,3}}(?:[.,] +\d{{3}})+(?:[ ]?{money})?(?!\d)",
    re.IGNORECASE,
)


def scan(text):
    # Пропуски той же длины сохраняют координаты соседних слов.
    buf = hide.sub(lambda m: " " * len(m[0]), text)
    out = list(price.finditer(buf))
    for p in compound.finditer(buf):
        if text[p.start() : p.end()] != p[0]:
            continue
        if re.fullmatch(small, p[0], re.IGNORECASE) and not (
            re.search(
                r"\b(?:за|до|дам|есть|предложить|даю|максимум|бюджет|по|только)\s*$",
                buf[: p.start()],
                re.IGNORECASE,
            )
            or re.match(r"\s*(?:отда|куп|заб|предл|могу)", buf[p.end() :], re.IGNORECASE)
        ):
            continue
        if p[0].lower() in ("мил", "млн", "тыс"):
            continue
        conflicts = [q for q in out if q.start() < p.end() and p.start() < q.end()]
        if any(len(q[0]) >= len(p[0]) for q in conflicts):
            continue
        out = [q for q in out if q not in conflicts] + [p]
    return sorted(out, key=lambda p: p.start())


def value(raw):
    s = raw.lower()
    parts = re.findall(r"\d+", s)
    if not parts:
        return 0
    if len(parts) == 2 and len(parts[1]) < 3:
        return float(".".join(parts))
    return float("".join(parts)[:12])


def relative(x, y):
    # 1.5, 1500 и 1 500 000 могут обозначать одну цену.
    if not x or not y:
        return 0
    ratio = x / y
    if 200 <= ratio <= 5000:
        ratio /= 1000
    if 0.0002 <= ratio <= 0.005:
        ratio *= 1000
    return ratio if 0.45 <= ratio <= 2.2 else 0


def history(spans, msgs, m):
    vals = [value(p[0]) for j, p in spans]
    seller = [(j, value(p[0])) for j, z in enumerate(m) if z["side"] for p in find(z["text"])]
    for k, (j, p) in enumerate(spans):
        v = vals[k]
        other = [relative(v, u) for u in vals]
        prev = next((x for x in reversed(other[:k]) if x), 0)
        later = next((x for x in other[k + 1 :] if x), 0)
        before = [relative(v, x) for u, x in seller if u < j]
        after = [relative(v, x) for u, x in seller if u > j]
        yield [
            k + 1 == len(vals),
            v > 0 and not later,
            prev,
            later,
            prev > 1,
            0 < later < 1,
            any(x > 1 for x in other[:k]),
            any(0 < x < 1 for x in other[k + 1 :]),
            1 in before,
            1 in after,
            any(0.55 < x < 1 for x in before),
            any(0.55 < x < 1 for x in after),
            not re.search(r"\d", p[0]),
            len(p[0]),
            p[0].endswith("."),
            bool(
                re.search(
                    r"\b(?:отда|предлож|договор|бюджет|могу|готов|максим|уступ|забер|рассмотр|край|предлаг|улож|надум|дорого|найду)",
                    msgs[j],
                )
            ),
        ]
