"""The ONLY place a model is called. Config-driven, batched, cached, and every call is logged.

SQLite cache: each thread opens its own connection (thread-local) so the object is
safe to use from Streamlit's worker threads without check_same_thread hacks.
"""
import hashlib, json, os, sqlite3, threading, time
import numpy as np
import requests

# Module-level thread-local storage: one SQLite connection per thread per db path.
_tls = threading.local()


def _get_conn(path):
    """Return a SQLite connection for the calling thread, creating one if needed."""
    conns = getattr(_tls, "conns", None)
    if conns is None:
        _tls.conns = {}
    if path not in _tls.conns:
        _tls.conns[path] = sqlite3.connect(path)
        _tls.conns[path].execute("CREATE TABLE IF NOT EXISTS e(k TEXT PRIMARY KEY, v BLOB)")
        _tls.conns[path].commit()
    return _tls.conns[path]


def _fill(t, v):
    if isinstance(t, str):
        return v["texts"] if t == "{texts}" else t.replace("{model}", v["model"])
    if isinstance(t, dict):
        return {k: _fill(x, v) for k, x in t.items()}
    if isinstance(t, list):
        return [_fill(x, v) for x in t]
    return t


def _dig(obj, path):
    cur = [obj]
    for p in path.split("."):
        cur = [y for c in cur for y in (c if p == "*" else [c[int(p)] if isinstance(c, list) else c[p]])]
    return cur[0] if len(cur) == 1 and cur[0] and isinstance(cur[0][0], list) else cur


def _norm(m):
    m = np.asarray(m, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


class Embedder:
    def __init__(self, cfg):
        self.c, self.cache_cfg, self.log_path = cfg["embedder"], cfg["cache"], cfg["call_log"]
        if self.cache_cfg["enabled"]:
            os.makedirs(os.path.dirname(self.cache_cfg["path"]), exist_ok=True)
            # Ensure the table exists (called from the constructor thread).
            _get_conn(self.cache_cfg["path"])

    def _db(self):
        """Thread-local connection; None if caching is disabled."""
        if not self.cache_cfg["enabled"]:
            return None
        return _get_conn(self.cache_cfg["path"])

    def _key(self, text):
        return hashlib.sha1(f'{self.c["backend"]}|{self.c["model"]}|{text}'.encode()).hexdigest()

    def embed(self, texts, kind="doc"):
        """Return L2-normalised float32 matrix (len(texts), d). Only uncached texts hit the model."""
        pre = self.c["query_prefix" if kind == "query" else "doc_prefix"]
        full = [pre + t for t in texts]
        keys = [self._key(t) for t in full]
        got = {}
        db = self._db()
        if db:
            for i in range(0, len(keys), 500):
                ch = keys[i:i + 500]
                q = f'SELECT k,v FROM e WHERE k IN ({",".join("?" * len(ch))})'
                got.update({k: np.frombuffer(v, np.float32) for k, v in db.execute(q, ch)})
        todo = sorted({(k, t) for k, t in zip(keys, full) if k not in got})
        bs = self.c["batch_size"]
        for i in range(0, len(todo), bs):
            batch = todo[i:i + bs]
            vecs = _norm(self._call([t for _, t in batch]))
            for (k, _), v in zip(batch, vecs):
                got[k] = v
                if db:
                    db.execute("INSERT OR REPLACE INTO e VALUES(?,?)", (k, v.tobytes()))
        if db:
            db.commit()
        return np.stack([got[k] for k in keys]) if keys else np.zeros((0, 1), np.float32)

    def _call(self, texts):
        self._log(len(texts))
        if self.c["backend"] == "mock":
            return self._mock(texts)
        body = _fill(self.c["request_template"], {"texts": texts, "model": self.c["model"]})
        h = {"Content-Type": "application/json",
             self.c["auth_header"]: self.c["auth_scheme"] + os.environ[self.c["api_key_env"]]}
        for a in range(self.c["retries"]):
            try:
                r = requests.post(self.c["url"], json=body, headers=h, timeout=self.c["timeout_s"])
                r.raise_for_status()
                return _dig(r.json(), self.c["response_path"])
            except Exception:
                if a == self.c["retries"] - 1:
                    raise
                time.sleep(2 ** a)

    def _log(self, n):
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        with open(self.log_path, "a") as f:
            f.write(json.dumps({"t": int(time.time()), "backend": self.c["backend"],
                                "model": self.c["model"], "n_texts": n}) + "\n")

    @staticmethod
    def _mock(texts, d=512):
        """Dev-only hashed char-trigram vectors so the pipeline runs offline. Not a model."""
        out = np.zeros((len(texts), d), np.float32)
        for i, t in enumerate(texts):
            t = f" {t.lower()} "
            for j in range(len(t) - 2):
                out[i, int(hashlib.md5(t[j:j + 3].encode()).hexdigest(), 16) % d] += 1
        return out
