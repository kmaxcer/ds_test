from prices import find
from turns import relative, scan, value

threshold = {"Goods": 0.50, "Transport": 0.425, "Realty": 0.40, "Services": 0.35}


def proposals(rows, old, updated, alpha=0.25):
    """Связываем разные варианты одной суммы по пересечению позиций в реплике."""
    u = v = 0
    for _, a, m, t in rows:
        options = []
        for j, z in enumerate(m):
            if z["side"]:
                continue
            base = find(z["text"])
            spans = scan(z["text"])
            for p in spans:
                scores = [
                    old[u + h] for h, b in enumerate(base) if p.start() < b.end() and b.start() < p.end()
                ]
                prob = updated[v]
                if scores:
                    prob = alpha * prob + (1 - alpha) * max(scores)
                options.append((prob, p[0], j))
                v += 1
            u += len(base)
        yield a, options
    assert u == len(old) and v == len(updated)


def pick(a, opts, gain=0.10):
    th = threshold[a]
    if not opts or max(opts)[0] < th:
        return "NONE"
    bids = [(p, s, j) for p, s, j in opts if p >= th * 0.65]
    best = max(bids, key=lambda x: x[0])
    # Позднее предложение получает бонус только при умеренном повышении суммы.
    p, s, _j = bids[-1]
    if p + gain >= best[0] and 1 < relative(value(s), value(best[1])) <= 1.55:
        return s
    return best[1]
