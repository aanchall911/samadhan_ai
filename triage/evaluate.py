"""Judge-facing evaluation.

Three questions a judge cares about:
1. Can it route a complaint to the right department in a language it was never
   shown examples of?  (leave-one-language-out)
2. Does it survive real-world input: typos, Hinglish typed in Roman letters,
   Hindi-English code-mixing?  (messy-input robustness)
3. Does it spot the same complaint re-filed in a different language?
   (cross-lingual duplicate detection, with a threshold sweep)
"""
import csv, os, sys
import numpy as np
import yaml
from .embedder import Embedder
from .engine import Router

CANONICAL = {"en", "hi", "ta", "mr", "bn"}   # clean seed languages; anything else is a messy variant


def load(cfg):
    with open(cfg["data"]["seed"], encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _route(emb, cfg, rows):
    return Router(emb, cfg, [r["text"] for r in rows], [r["dept"] for r in rows])


def run(cfg):
    rows, emb = load(cfg), Embedder(cfg)
    langs = sorted({r["lang"] for r in rows})
    md = ["# Evaluation", "",
          "## 1. Routing: train on other languages, test on the held-out one", "",
          "| Held-out | n | Accuracy (all) | Auto-routed | Accuracy (auto only) |", "|---|---|---|---|---|"]
    tot = [0, 0, 0, 0]
    y_true, y_pred = [], []
    for L in langs:
        label = L if L in CANONICAL else f"{L} (messy)"
        tr = [r for r in rows if r["lang"] != L]
        te = [r for r in rows if r["lang"] == L]
        res = _route(emb, cfg, tr).route([r["text"] for r in te])
        hit = [x.dept == r["dept"] for x, r in zip(res, te)]
        auto = [x.status == "auto" for x in res]
        ah = sum(h for h, a in zip(hit, auto) if a)
        md.append(f"| {label} | {len(te)} | {np.mean(hit):.0%} | {np.mean(auto):.0%} | "
                   f"{ah / max(sum(auto), 1):.0%} |")
        tot = [tot[0] + len(te), tot[1] + sum(hit), tot[2] + sum(auto), tot[3] + ah]
        y_true += [r["dept"] for r in te]
        y_pred += [x.dept for x in res]
    md.append(f"| **all** | {tot[0]} | {tot[1] / tot[0]:.0%} | {tot[2] / tot[0]:.0%} | "
               f"{tot[3] / max(tot[2], 1):.0%} |")

    md += ["", "### 1b. Accuracy by department (all held-out folds pooled)", "",
           "| Department | n | Correct | Accuracy |", "|---|---|---|---|"]
    for d in sorted(set(y_true)):
        n, c = y_true.count(d), sum(t == p == d for t, p in zip(y_true, y_pred))
        md.append(f"| {d} | {n} | {c} | {c / max(n, 1):.0%} |")

    clean, messy = [r for r in rows if r["lang"] in CANONICAL], [r for r in rows if r["lang"] not in CANONICAL]
    if messy:
        res = _route(emb, cfg, clean).route([r["text"] for r in messy])
        hit = [x.dept == r["dept"] for x, r in zip(res, messy)]
        auto = [x.status == "auto" for x in res]
        md += ["", "### 1c. Messy input (typos, Hinglish in Roman letters, code-mixing)", "",
               f"- Router trained only on clean complaints in {', '.join(sorted(CANONICAL))}.",
               f"- Routing accuracy on messy complaints: **{np.mean(hit):.0%}** ({sum(hit)}/{len(hit)})",
               f"- Auto-routed without human review: **{np.mean(auto):.0%}**",
               "- These rows share a group id with their clean translations, so they also "
               "test duplicate detection across scripts (Devanagari vs Roman)."]

    V = emb.embed([r["text"] for r in rows], "doc")
    lang, gid = np.array([r["lang"] for r in rows]), np.array([r["gid"] for r in rows])
    S = V @ V.T
    cross, gold = lang[:, None] != lang[None, :], (gid[:, None] == gid[None, :]) & (lang[:, None] != lang[None, :])
    top = np.where(cross, S, -1).argmax(1)
    md += ["", "## 2. Cross-lingual duplicates (same complaint filed in another language)", "",
           f"- Nearest other-language neighbour is the same complaint: **{np.mean(gid[top] == gid):.0%}** (P@1)",
           "", "### 2b. Threshold sweep", "",
           "| Threshold | Flagged pairs | Precision | Recall | F1 |", "|---|---|---|---|---|"]
    for thr in [0.60 + 0.05 * i for i in range(8)]:
        pred = (S >= thr) & cross
        tp = int((pred & gold).sum())
        p, r = tp / max(int(pred.sum()), 1), tp / max(int(gold.sum()), 1)
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        star = " **(config)**" if abs(thr - cfg["dedupe"]["threshold"]) < 1e-9 else ""
        md.append(f"| {thr:.2f}{star} | {int(pred.sum())} | {p:.0%} | {r:.0%} | {f1:.0%} |")
    md += ["", "_Caveat: rows sharing a group id are translations of one complaint, so section 2 is a "
           "smoke test of cross-lingual matching rather than a real-world spam rate._"]
    return "\n".join(md)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else "config.yaml", encoding="utf-8"))
    out = run(cfg)
    open("results/eval.md", "w", encoding="utf-8").write(out)
    print(out)
