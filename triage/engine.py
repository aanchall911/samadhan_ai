"""Pure-numpy logic. Three embedding uses, one pipeline: route, dedupe, themes.

There is no language-detection model and no classifier model here: everything is
linear algebra over Param 2 Embedding vectors. Language labels shown to users are
derived from Unicode script names only.
"""
from collections import Counter
from dataclasses import dataclass
import unicodedata
import numpy as np


def script_of(text):
    """Writing system by Unicode name (no model). Used only to report language mix."""
    c = Counter(unicodedata.name(ch, "X").split()[0] for ch in text if ch.isalpha())
    return c.most_common(1)[0][0].title() if c else "?"


def _softmax(x, t):
    z = (x - x.max(1, keepdims=True)) / t
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


@dataclass
class Route:
    dept: str
    score: float
    margin: float
    prob: float
    status: str            # "auto" | "review"
    evidence: str          # nearest labelled example (explains the decision)
    evidence_dept: str
    second: str = ""       # runner-up department (shown for transparency)
    second_score: float = 0.0


class Router:
    """Few-shot router: blend of class centroid and nearest-example scores, with abstention."""

    def __init__(self, emb, cfg, texts, labels):
        self.emb, self.c = emb, cfg["routing"]
        self.texts, self.labels = list(texts), np.array(labels)
        self.E = emb.embed(self.texts, "doc")
        self.depts = sorted(set(labels))
        self.idx = [np.where(self.labels == d)[0] for d in self.depts]
        P = np.stack([self.E[i].mean(0) for i in self.idx])
        self.P = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-9)

    def route(self, texts):
        if not texts:
            return []
        Q = self.emb.embed(texts, "query")
        S, proto, a, k = Q @ self.E.T, Q @ self.P.T, self.c["proto_weight"], self.c["knn_k"]
        knn = np.stack([np.sort(S[:, i], 1)[:, -min(k, len(i)):].mean(1) for i in self.idx], 1)
        sc = a * proto + (1 - a) * knn
        prob, order, out = _softmax(sc, self.c["temperature"]), np.argsort(-sc, 1), []
        for r in range(len(texts)):
            b, s = order[r, 0], order[r, 1] if sc.shape[1] > 1 else order[r, 0]
            best, margin = float(sc[r, b]), float(sc[r, b] - sc[r, s])
            ok = best >= self.c["min_score"] and margin >= self.c["min_margin"]
            j = self.idx[b][np.argmax(S[r, self.idx[b]])]
            out.append(Route(self.depts[b], best, margin, float(prob[r, b]),
                             "auto" if ok else "review", self.texts[j], self.depts[b],
                             self.depts[s], float(sc[r, s])))
        return out

    def nearest(self, text):
        """Nearest already-seen case for a single complaint: (index, similarity)."""
        q = self.emb.embed([text], "query")
        sims = (q @ self.E.T)[0]
        j = int(sims.argmax())
        return j, float(sims[j])


def duplicates(new, old, thr):
    """For each row of `new`, nearest earlier item (old rows first, then earlier new rows).
    Returns [(index into old+new, sim) or None]. One matmul, no loops over pairs."""
    allv = np.vstack([old, new]) if len(old) else new
    S = new @ allv.T
    n0 = len(old)
    for i in range(len(new)):
        S[i, n0 + i:] = -1            # only look backwards in time
    j = S.argmax(1)
    return [(int(j[i]), float(S[i, j[i]])) if S[i, j[i]] >= thr else None for i in range(len(new))]


def themes(V, texts, thr, min_size=2):
    """Deterministic leader clustering with running centroids. O(n * clusters)."""
    cents, members = [], []
    for i, v in enumerate(V):
        if cents:
            s = np.stack(cents) @ v
            c = int(s.argmax())
            if s[c] >= thr:
                members[c].append(i)
                m = V[members[c]].mean(0)
                cents[c] = m / np.maximum(np.linalg.norm(m), 1e-9)
                continue
        cents.append(v.copy())
        members.append([i])
    out = []
    for c, m in zip(cents, members):
        if len(m) >= min_size:
            rep = m[int(np.argmax(V[m] @ c))]
            out.append({"size": len(m), "example": texts[rep],
                        "scripts": dict(Counter(script_of(texts[i]) for i in m)), "members": m})
    return sorted(out, key=lambda x: -x["size"])
