"""Samadhan: one complaint desk for every language a citizen writes in.

Routes complaints to departments, flags repeats across languages, and groups
themes. Param 2 Embedding is the only model called anywhere in this app; every
call goes through triage/embedder.py and is logged to results/model_calls.jsonl.
"""
import csv, io, json, os
import streamlit as st
import yaml
from triage.embedder import Embedder
from triage.engine import Router, duplicates, themes, script_of
from triage.evaluate import load

st.set_page_config(page_title="Samadhan", page_icon="🪔", layout="wide")
cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))

SCRIPT_LABEL = {"Latin": "English / Roman script", "Devanagari": "हिंदी / मराठी",
                "Tamil": "தமிழ்", "Bengali": "বাংলা", "?": "mixed"}


def lang_label(text):
    s = script_of(text)
    return SCRIPT_LABEL.get(s, s)


DEMOS = [
    ("English", "No water supply in our area for three days"),
    ("हिंदी", "सरकारी अस्पताल में डॉक्टर उपलब्ध नहीं हैं"),
    ("தமிழ்", "நேற்று இரவு முதல் மின்சாரம் இல்லை"),
    ("বাংলা", "কয়েক দিন ধরে আবর্জনা সরানো হয়নি"),
    ("मराठी", "रस्त्यावर मोठा खड्डा पडला आहे, अपघाताचा धोका आहे"),
    ("Hinglish, typed in Roman letters", "Pani teen din se nahi aa raha hamare ilaake mein"),
    ("Messy English with typos", "Streetlights on our lane are not wrking since one week"),
    ("Hindi-English code-mix", "Ration ki dukaan roz der se khulti hai aur lambi line lagti hai"),
]


@st.cache_resource
def boot():
    rows, emb = load(cfg), Embedder(cfg)
    return rows, emb, Router(emb, cfg, [r["text"] for r in rows], [r["dept"] for r in rows])


rows, emb, router = boot()

with st.sidebar:
    st.header("🪔 Samadhan")
    st.caption("समाधान — the resolution desk")
    st.markdown(
        f"A citizen files a complaint in **any language they type**. Samadhan routes it "
        f"to the right department, spots repeats filed in another language, and groups "
        f"complaints into themes. It never writes text: it finds and shows the right "
        f"existing content.")
    st.divider()
    st.subheader("Corpus in memory")
    st.metric("Complaints", len(rows))
    st.metric("Departments", len({r["dept"] for r in rows}))
    st.metric("Languages", len({r["lang"] for r in rows}))
    st.divider()
    st.subheader("How a complaint flows")
    st.markdown(
        "1. Param 2 Embedding turns it into a vector.\n"
        "2. Department scores come from class centroids and nearest labelled examples.\n"
        "3. Low confidence or a close runner-up sends it to a human, with evidence.\n"
        "4. A similarity matrix flags repeats and clusters themes.")
    st.caption("Only model used: Param 2 Embedding. Every call is logged to "
               "`results/model_calls.jsonl`.")

st.title("Samadhan: complaints in any language, routed, deduplicated, grouped")
t1, t2, t3 = st.tabs(["Single complaint", "Batch & themes", "Evaluation"])

with t1:
    st.caption("Pick a demo or paste anything — the model has never seen this sentence before.")
    choice = st.selectbox("Load a demo complaint", ["(none)"] + [f"{label}: {text}" for label, text in DEMOS])
    default = next((t for l, t in DEMOS if choice == f"{l}: {t}"), "")
    txt = st.text_area("Complaint (any Indian language)", value=default, height=120)
    if st.button("Triage", type="primary") and txt.strip():
        r = router.route([txt])[0]
        j, sim = router.nearest(txt)
        dup = sim >= cfg["dedupe"]["threshold"]
        left, right = st.columns(2)
        with left:
            st.metric("Routed department" if r.status == "auto" else "Needs human review",
                      r.dept if r.status == "auto" else "🧑‍⚖️ review",
                      f"score {r.score:.2f} | margin {r.margin:.2f}")
            st.progress(min(max(r.prob, 0.0), 1.0), text=f"confidence {r.prob:.0%}")
            st.caption(f"Runner-up: {r.second} ({r.second_score:.2f}) · input script: {lang_label(txt)}")
        with right:
            if dup:
                st.info(f"🔁 Likely a **repeat** of an earlier case ({lang_label(rows[j]['text']) if j < len(rows) else ''}):\n\n"
                        f"> {router.texts[j]}\n\nSimilarity {sim:.2f} ≥ threshold {cfg['dedupe']['threshold']}.")
            else:
                st.success(f"Treated as a **new** complaint: closest earlier case is only {sim:.2f} "
                           f"similarity, below the repeat threshold {cfg['dedupe']['threshold']}.")
        st.markdown("**Why this routing** — nearest known case, shown as evidence:")
        st.markdown(f"> {r.evidence}  \n> — labelled *{r.evidence_dept}* · similarity `{sim:.2f}`")
        st.caption("Samadhan suggests and explains; when unsure it abstains so a human decides.")

with t2:
    st.caption("Upload a CSV with a `text` column, e.g. a day of complaints from a helpline.")
    up = st.file_uploader("CSV with a 'text' column", type="csv")
    if up:
        texts = [r["text"] for r in csv.DictReader(io.StringIO(up.getvalue().decode("utf-8"))) if r.get("text")]
        if texts:
            V, routes = emb.embed(texts, "doc"), router.route(texts)
            dup = duplicates(V, V[:0], cfg["dedupe"]["threshold"])
            st.subheader(f"{len(texts)} complaints · "
                         f"{sum(r.status == 'auto' for r in routes)} auto-routed · "
                         f"{sum(d is not None for d in dup)} flagged as repeats")
            st.dataframe([{"text": t[:70], "script": lang_label(t),
                           "dept": r.dept if r.status == "auto" else "REVIEW",
                           "score": round(r.score, 2), "margin": round(r.margin, 2),
                           "repeat_of": (texts[d[0]][:40] if d else "")}
                          for t, r, d in zip(texts, routes, dup)])
            th = themes(V, texts, cfg["themes"]["threshold"], cfg["themes"]["min_size"])
            st.subheader("Themes")
            st.caption("Each theme is a cluster of complaints that mean the same thing, "
                       "across languages. The example is the complaint closest to the centre.")
            for t in th:
                st.markdown(f"**{t['size']} complaints** · languages: "
                            f"{', '.join(f'{k} ×{v}' for k, v in t['scripts'].items())} — "
                            f"“{t['example'][:80]}”")
        else:
            st.warning("No rows with a 'text' column were found.")

with t3:
    ev = "results/eval.md"
    if os.path.exists(ev):
        st.markdown(open(ev, encoding="utf-8").read())
    else:
        st.info("Run `python -m triage.evaluate` first to generate results/eval.md.")
    log = "results/model_calls.jsonl"
    if os.path.exists(log):
        calls = [json.loads(l) for l in open(log, encoding="utf-8") if l.strip()]
        st.markdown("---")
        st.subheader("Model-call log")
        st.markdown(f"`{log}` records **{len(calls)}** calls embedding "
                    f"**{sum(c['n_texts'] for c in calls)}** texts in total. "
                    f"Backends seen: {', '.join(sorted({c['backend'] for c in calls}))}.")
        st.caption("Caching means repeat runs embed only unseen texts. The submission run is done "
                   "with backend: http, so every logged call is a real Param 2 Embedding call.")
