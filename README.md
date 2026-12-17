# 🪔 Samadhan — समाधान
### One complaint desk for every language a citizen writes in

**BharatGen Embeddathon · Techfest 2026-27 · IIT Bombay**

---
PPT LINK: https://docs.google.com/presentation/d/1hFtI_ajkItQrOE_BtOtHsT2lMvIsLTyc13NnYts_d0o/edit?usp=sharing

## The problem we are solving

India's public grievance desks — municipal corporations, helplines, government portals — receive complaints in dozens of languages and scripts every day. A Water department in Tamil Nadu gets complaints in Tamil, Telugu, Hindi and broken English. A Panchayat office gets voice-to-text messages in Bhojpuri transliterated into Roman letters. A citizen in Maharashtra who only speaks Marathi types her complaint about a broken streetlight and waits weeks because no one routed it correctly.

The gap is not willingness. It is infrastructure. Most routing systems match keywords, so a complaint in Tamil never finds the answer written in Hindi. A repeat complaint filed in Bengali is treated as new because the system cannot see that the same problem in Hindi was already logged last week.

**Samadhan closes that gap.** It routes every complaint to the right department, flags repeats across languages, and groups emerging themes — entirely on the meaning of the text, not the words.

---

## Why this approach is different

Most multilingual government tools either require translation first (adding latency and cost) or only work in one or two languages. Samadhan takes a different path:

**We never translate. We work directly in the language the citizen wrote.**

Param 2 Embedding maps text from 22 Indian languages and English into the same meaning space. A complaint about a broken water pipe in Tamil sits close to the same complaint in Hindi, in Marathi, in Bengali, and in transliterated Hinglish typed on a phone keyboard. No translation step, no language detection, no per-language rules.

This matters for three groups that are almost always left out:

| Who | What they face | How Samadhan helps |
|---|---|---|
| Citizens comfortable only in a regional language | Their complaint gets lost or misrouted because staff can't read it | Routing works directly in their script — Tamil, Bengali, Odia, any of the 22 languages |
| Citizens who type phonetically in Roman letters | "Pani nahi aa raha" in Roman script fails keyword matching | Param 2 Embedding understands meaning, not script — Hinglish routes the same as Devanagari Hindi |
| Citizens who file the same complaint twice | The second complaint wastes staff time | Cross-lingual duplicate detection catches repeats even when filed in a different language |

---

## What it does

### 1. Routes complaints to the right department
A citizen types anything. Samadhan embeds it and scores it against a small set of labelled examples — no retraining, no fine-tuning. The router blends class centroids with nearest-example scores, so a few examples per department are enough. When confidence is low or the top two departments are too close to call, it **abstains and flags for human review** rather than routing wrongly. The nearest known case is shown as evidence so every decision is explainable.

### 2. Flags repeats across languages
One matrix multiply of the new complaint against all earlier ones. If a Tamil speaker files the same broken pipe complaint that a Hindi speaker filed yesterday, Samadhan catches it and links the two. Staff stop solving the same problem twice.

### 3. Groups complaints into themes
At the end of a day, a batch of complaints is clustered into themes with deterministic leader clustering. Each theme shows its size, the language mix of complainants, and a representative example. A manager sees "14 complaints about water supply, 7 scripts" in one line instead of reading 14 tickets.

---

## Departments supported (seed data)
Water · Roads · Electricity · Sanitation · Health · Ration/PDS · Education · Transport

The labelled examples are in `data/seed.csv`. Adding a new department takes one line of labelled data per language — no retraining.

---

## Languages and input types tested

**Clean scripts:** English, Hindi (Devanagari), Tamil, Marathi, Bengali

**Messy real-world input (deliberately included in seed data):**
- Hinglish typed in Roman letters: *"Pani teen din se nahi aa raha hamare ilaake mein"*
- Hindi-English code-mixing: *"Ration ki dukaan roz der se khulti hai aur lambi line lagti hai"*
- English with typos: *"Streetlights on our lane are not wrking since one week"*

These variants share a group id with their clean translations so the evaluation tests whether the model sees through the script difference to the meaning underneath.

---

## Model calls — complete and exhaustive list

Every model call goes through one function: `Embedder._call` in `triage/embedder.py`. Every call is logged with a timestamp, batch size and backend to `results/model_calls.jsonl`, so this table can be verified against the log.

| # | Where | What | Model |
|---|---|---|---|
| 1 | `Embedder._call` | Embed the labelled seed examples at startup | Param 2 Embedding |
| 2 | `Embedder._call` | Embed each incoming complaint at query time | Param 2 Embedding |

No other model is called anywhere in the product. Language labels shown in the UI come from Python's `unicodedata` standard library (script names from Unicode character metadata), not a model. Routing, duplicate detection and clustering are plain NumPy linear algebra over the embedding vectors. The `backend: mock` setting in `config.yaml` is a development stub (hashed character trigrams, not cross-lingual, not a model) used for offline testing. The submitted run uses `backend: http`.

---

## Architecture

```
citizen complaint (any language / script)
        │
        ▼
  Param 2 Embedding          ← only model call
        │
        ▼
  L2-normalised vector
        │
   ┌────┴────────────────────────┐
   │                             │
   ▼                             ▼
Router                     Duplicate check
(centroid + kNN blend)     (cosine sim vs all past vectors)
   │                             │
   ▼                             ▼
Department or REVIEW       Linked to earlier complaint
+ evidence case shown      if sim ≥ threshold
        │
        ▼
  Theme clustering
  (leader algorithm, deterministic)
        │
        ▼
  Themes with language mix
```

**Key files:**

| File | What it does |
|---|---|
| `triage/embedder.py` | The only place the model is called. Config-driven HTTP client, batched, retried with backoff, call log. |
| `triage/engine.py` | Pure NumPy: routing with abstention, backward-looking duplicate detection, leader clustering. |
| `triage/evaluate.py` | Judge-facing evaluation: leave-one-language-out routing, messy-input robustness, threshold sweep for duplicates. |
| `app.py` | Streamlit UI: single complaint triage, batch CSV mode, evaluation tab. |
| `config.yaml` | Every tunable lives here — endpoint, thresholds, prefixes, batch size. No config change requires a code change. |
| `data/seed.csv` | 122 labelled complaints across 8 departments, 5 scripts, plus messy variants. Original, authored for this entry. |
| `data/sample_batch.csv` | Ready-made batch for the demo: 18 mixed-language complaints with repeats planted across scripts. |

---

## Evaluation

`python -m triage.evaluate` writes `results/eval.md` and answers three questions:

1. **Cross-lingual routing** — leave-one-language-out: train on four languages, test on the fifth. Repeated for every language. Also broken down by department.
2. **Messy-input robustness** — router trained only on clean complaints, tested on typos, Hinglish and code-mixing.
3. **Cross-lingual duplicate detection** — P@1 (is the nearest other-language neighbour the same complaint?) plus a precision/recall/F1 sweep across thresholds to justify the configured value.

---

## Run it

```bash
pip install -r requirements.txt

# Set your API key (Windows PowerShell)
$env:PARAM2_API_KEY = "your-key-here"

# Edit config.yaml: set backend: http, url, model, request_template, response_path
# to match the Param 2 Embedding API details from the event email.

python -m triage.evaluate      # writes results/eval.md
python -m streamlit run app.py
```

Everything tunable — endpoint, thresholds, prefixes, batch size — is in `config.yaml`. No code change is needed to wire in the API or adjust routing sensitivity.

---

## Data

`data/seed.csv` was written from scratch for this submission: complaints across 8 departments in English, Hindi, Tamil, Marathi and Bengali, plus deliberately messy variants (Hinglish in Roman, code-mixed Hindi-English, English with typos). Each messy variant shares a `gid` with its clean translation so the evaluation can test cross-script duplicate detection. No external dataset was used. Open-source libraries used: NumPy, PyYAML, requests, Streamlit.

---

## Credits

The only AI model used anywhere in this product is **Param 2 Embedding** by BharatGen.
