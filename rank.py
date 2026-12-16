from catboost import CatBoostClassifier
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer

from prices import find, hide, np, re
from turns import history, scan


def signals(left, right, before, reply, digits, raw):
    # Насколько реплика похожа на предложение? Что сделал собеседник?
    def tags(s):
        return [bool(re.search(r, s)) for r in patterns]

    patterns = [
        r"бюджет|уклад|улож|рассчит|расчит|рассчет|расчёт|на руках|располага|готов.*заплат|денег|сумм",
        r"готов|заб[еи]р|куп[ил]|предл[оа]|рас+мотр|отда[дштй]|продад|возьм|уступ|договор|сойд[её]м|интересн|налич|по рукам|соглас|устрои|надума|приед|могу|максим|потолок|край",
        r"д[ао]рог|дешев|наш[её]л|нашли|нашла|скид|торг|цен|стои|хочу|хотел|дороговато|можно|купить|продать",
        r"обмен|доплат|достав|скин|предоплат|первонач|добав|скидк|сброс|плат[её]ж",
        r"нет|не |мало|низк|дешев|откаж|извини|сожал|удач|неинтерес|спасибо|дорог|миним|ниже|край|последн|уступ|отда|продам|забира|торг|интере|соглас|приезжа",
    ]
    clean = right.strip(" .,?!:()")
    return (
        tags(left[-90:])
        + tags(right[:80])
        + tags(before[-115:])
        + tags(reply[:100])
        + [
            bool(
                re.match(
                    r"(?:кг|км|мм|см|час|дн|день|мин|шт|месяц|год|лет|размер|числ|куб|метр|кв|тон|дек|янв|фев|март|апр|мая|ию|авг|сен|окт|ноя|шт|[%:хx*/])",
                    clean,
                )
            ),
            bool(re.search(r"\b(?:за|до|по|хотя бы|на|максимум|есть|только|даю|дам|хочу)\s*$", left)),
            bool(re.search(r"₽|руб|тыс|т\.? ?р|млн|миллион", raw)),
            bool(re.search(r"\d", reply)),
            bool(re.search(r"\d", before)),
            any(w == digits for w in re.findall(r"\d+", before)),
            any(w == digits for w in re.findall(r"\d+", reply)),
        ]
    )


def tokens(s):
    return re.findall(r"[а-яa-z]+|\d+|[?!:%₽.,/+-]", s.lower().replace("ё", "е"))


def features(rows, extended, revised=False):
    get_spans = scan if revised else find
    mask = (lambda s: " " * len(s[0])) if revised else " "
    for i, (_, a, m, t) in enumerate(rows):
        msgs = [hide.sub(mask, z["text"]).lower() for z in m]
        spans = [(j, p) for j, z in enumerate(m) if not z["side"] for p in get_spans(z["text"])]
        nums = [re.sub(r"\D", "", p[0]) for j, p in spans]
        vals = [int(s[:12] or 0) for s in nums]
        turns = history(spans, msgs, m)
        for k, (j, p) in enumerate(spans):
            left = msgs[j][: p.start()]
            right = msgs[j][p.end() :]
            before = " ".join(msgs[max(0, j - 2) : j])
            after = " ".join(msgs[j + 1 : j + 3])
            reply = next((msgs[u] for u in range(j + 1, len(m)) if m[u]["side"]), "")
            s = nums[k]
            v = vals[k]
            r = p[0].lower()
            lft = tokens(left)[::-1]
            rgt = tokens(right)
            prior = " ".join(msgs[u] for u in range(j) if m[u]["side"])
            x = [
                a == "Services",
                a == "Realty",
                a == "Goods",
                a == "Transport",
                j,
                len(m) - j,
                len(m),
                k,
                len(spans) - k,
                len(spans),
                len(left.strip()),
                len(right.strip()),
                len(lft),
                len(rgt),
                len(msgs[j]),
                len(reply),
                len(before),
                len(after),
                len(s),
                len(s) - len(s.rstrip("0")),
                v,
                v % 10,
                v % 100,
                v == max(vals),
                v == min(vals),
                vals.count(v),
                v > vals[k - 1] if k else False,
                v < vals[k + 1] if k + 1 < len(vals) else False,
                bool(re.search(r"[а-я₽$€]", r)) if revised else bool(p[2]),
                "." in r,
                "," in r,
                " " in r,
                "₽" in r,
                "р" in r,
                "т" in r,
                "к" in r,
                "м" in r,
                left[-1:].isalpha(),
                right[:1].isalpha(),
                bool(re.search(r"\d", left)),
                bool(re.search(r"\d", right)),
                s in prior.split(),
                s in reply.split(),
                len(re.findall(r"\d+", prior)),
                len(re.findall(r"\d+", reply)),
                bool(re.search(r"\bза\s*$", left)),
                bool(re.search(r"\bдо\s*$", left)),
                bool(re.search(r"\d\s*[-–—]\s*$", left)),
                bool(re.match(r"\s*[-–—]\s*\d", right)),
            ]
            if revised:
                x += next(turns)
            if extended:
                x += signals(left, right, before, reply, s, r)
            ctx = []
            for tag, words in zip(
                "LRBANS", [lft, rgt, tokens(before)[::-1], tokens(after), tokens(reply), tokens(msgs[j])]
            ):
                for h, w in enumerate(words[:16]):
                    w = "0" if w.isdecimal() else w[:5]
                    ctx.append(tag + w)
                    if h < 2:
                        ctx.append(tag + str(h) + w)
            yield (i, p[0]), p[0] == t, x, " ".join(ctx)


def matrix(rows, cv, extended, revised, fit=False):
    items, y, x, ctx = zip(*features(rows, extended, revised))
    mat = cv.fit_transform(ctx) if fit else cv.transform(ctx)
    return items, np.array(y, dtype=int), hstack([csr_matrix(np.array(x, dtype=np.float32)), mat]).tocsr()


def rank(train, dev, extended=True, revised=False):
    cv = CountVectorizer(
        tokenizer=str.split, token_pattern=None, min_df=35, lowercase=False, binary=True, dtype=np.float32
    )
    _, y, X = matrix(train, cv, extended, revised, True)
    items, _, Z = matrix(dev, cv, extended, revised)
    print(X.shape, Z.shape)
    clf = CatBoostClassifier(
        iterations=580,
        depth=6,
        learning_rate=0.1,
        verbose=150,
        thread_count=5,
        allow_writing_files=False,
        random_seed=42,
    )
    clf.fit(X, y)
    return items, clf.predict_proba(Z)[:, 1]
