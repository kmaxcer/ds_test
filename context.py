import os
import random
import time

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from prices import find, hide, np

torch.set_num_threads(4)
random.seed(42)
torch.manual_seed(42)
name = os.getenv("TINY_PATH", "cointegrated/rubert-tiny2")
revision = None if "TINY_PATH" in os.environ else "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
tok = AutoTokenizer.from_pretrained(name, revision=revision)
model = AutoModelForTokenClassification.from_pretrained(name, revision=revision, num_labels=2)
model.bert.embeddings.requires_grad_(False)


def encode(rows):
    texts = []
    metas = []
    candidates = []
    for i, (_, a, m, t) in enumerate(rows):
        seq = []
        refs = []
        for z in m:
            s = hide.sub(" ", z["text"]).replace("[MASK]", " ")
            if z["side"]:
                seq.append("Продавец: " + s[:220])
                continue
            # Маркер указывает, где оценить вероятность. Цена остаётся в контексте.
            b = "Покупатель: "
            last = 0
            for p in find(s):
                raw = p[0]
                b += s[last : p.start()] + " [MASK] " + raw + " "
                last = p.end()
                refs.append((len(candidates), int(raw == t)))
                candidates.append((i, raw))
            seq.append(b + s[last:])
        if refs:
            texts.append(" [SEP] ".join(seq).lower().replace("[mask]", "[MASK]").replace("[sep]", "[SEP]"))
            metas.append((a, refs))
    mapping = {
        a: tok.encode(s, add_special_tokens=False)
        for a, s in zip(
            ["Services", "Goods", "Realty", "Transport"], ["услуги", "товары", "недвижимость", "автомобили"]
        )
    }
    chunks = []
    for ids, (a, refs) in zip(tok(texts, add_special_tokens=False, verbose=False)["input_ids"], metas):
        pos = [j for j, k in enumerate(ids) if k == tok.mask_token_id]
        assert len(pos) == len(refs)
        idx = 0
        while idx < len(pos):
            start = max(0, min(pos[idx] - 20, len(ids) - 44))
            front = [tok.cls_token_id] + mapping[a] + [tok.sep_token_id]
            x = front + ids[start : start + 44] + [tok.sep_token_id]
            y = [-100] * len(x)
            loc = []
            while idx < len(pos) and (pos[idx] < start + 34 or start + 44 >= len(ids)):
                k = pos[idx] - start + len(front)
                ref, label = refs[idx]
                y[k] = label
                loc.append((ref, k))
                idx += 1
            chunks.append((x, y, loc))
    return sorted(chunks, key=lambda z: len(z[0])), candidates


def batches(chunks):
    out = []
    for i in range(0, len(chunks), 64):
        batch = chunks[i : i + 64]
        n = len(batch[-1][0])
        x = torch.tensor([a + [0] * (n - len(a)) for a, b, c in batch])
        y = torch.tensor([b + [-100] * (n - len(b)) for a, b, c in batch])
        loc = [(k, j, p) for j, (_, _, l) in enumerate(batch) for k, p in l]
        out.append((x, y, np.array(loc).T))
    return out


def predict(train, dev):
    stamp = time.time()
    tr, c = encode(train)
    va, cands = encode(dev)
    print(len(tr), len(va), len(c), len(cands), time.time() - stamp)
    trainb, testb = batches(tr), batches(va)
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    # Две эпохи в начале трёхэпохового цикла OneCycleLR.
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=1.6e-4, total_steps=3 * len(trainb), pct_start=0.1
    )
    for ep in range(2):
        model.train()
        random.shuffle(trainb)
        for j, (x, y, _) in enumerate(trainb):
            optim.zero_grad()
            loss = model(x, attention_mask=x.ne(0).long(), labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            if j % 60 == 0:
                print(ep, j, round(loss.item(), 4), round(time.time() - stamp, 1))
        model.eval()
        prob = np.zeros(len(cands))
        with torch.no_grad():
            for x, y, (k, r, p) in testb:
                prob[k] = model(x, attention_mask=x.ne(0).long()).logits.softmax(-1)[r, p, 1].numpy()
        yield cands, prob
