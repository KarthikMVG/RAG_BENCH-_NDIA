"""
Configuration recommender for RAG-Bench India.

Trains a Random Forest that, given linguistic features of a query and its
corpus, predicts the best RAG configuration tuple (chunking__retriever__llm).

UPGRADES over the baseline dropdown recommender:
  1. NLP FEATURES  — instead of raw (corpus, query_type) categorical inputs,
     the model uses quantitative linguistic features computed with spaCy:
       query-level:  sentence length, token count, noun-phrase density,
                     numeric-token density, mean word length
       corpus-level: same statistics computed over the corpus text
     Categorical corpus/query_type are retained as helper features.
  2. TUPLE OUTPUT  — the label is the full pipeline as one packaged class
     "chunking__retriever__llm", so the model learns component dependencies.
  3. SHAP          — TreeExplainer produces a feature-attribution audit trail
     ("noun-phrase density drove this recommendation").

Label source:
  Primary  : real per-corpus RAGAS scores from analysis.py --per-corpus
             (results/analysis/per_corpus_scores.csv)
  Fallback : --proxy flag uses lexical overlap (for end-to-end testing only)

Usage:
    python -m src.analysis --per-corpus     # produce real scores first
    python -m src.recommender               # train on real scores
    python -m src.recommender --proxy        # test mode, lexical labels
    python -m src.recommender --predict legal "What is an intermediary?"
    python -m src.recommender --shap         # train + SHAP explanation plots
"""
from __future__ import annotations
import argparse
import json
import pickle
import sys
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

from config import settings


PREDICTIONS_DIR = settings.RESULTS_DIR / "predictions"
ANALYSIS_DIR = settings.RESULTS_DIR / "analysis"
PER_CORPUS_SCORES = ANALYSIS_DIR / "per_corpus_scores.csv"
RECOMMENDER_DIR = settings.RESULTS_DIR / "recommender"
RECOMMENDER_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = RECOMMENDER_DIR / "recommender.pkl"
TRAINING_DATA_PATH = RECOMMENDER_DIR / "training_data.csv"

# Feature column names — kept as a constant so SHAP plots get readable labels
FEATURE_COLS = [
    "q_n_tokens", "q_mean_sent_len", "q_noun_phrase_density",
    "q_numeric_density", "q_mean_word_len",
    "c_mean_sent_len", "c_noun_phrase_density",
    "c_numeric_density", "c_mean_word_len",
    "corpus_enc", "query_type_enc",
]


# ─────────────────────── spaCy NLP features ──────────────────────────────────

_nlp = None


def _get_nlp():
    """Lazy-load spaCy. Disable parser/NER components we don't need (faster)."""
    global _nlp
    if _nlp is None:
        import spacy
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            raise OSError(
                "spaCy model 'en_core_web_sm' not found. Install it with:\n"
                "    python3 -m spacy download en_core_web_sm"
            )
    return _nlp


def extract_text_features(text: str, prefix: str) -> dict:
    """
    Compute quantitative linguistic features from a piece of text.
    prefix is "q" (query) or "c" (corpus) — used to name the columns.
    """
    text = (text or "").strip()
    if not text:
        # Empty text → zeroed features (avoids divide-by-zero)
        if prefix == "q":
            return {"q_n_tokens": 0, "q_mean_sent_len": 0,
                    "q_noun_phrase_density": 0, "q_numeric_density": 0,
                    "q_mean_word_len": 0}
        return {"c_mean_sent_len": 0, "c_noun_phrase_density": 0,
                "c_numeric_density": 0, "c_mean_word_len": 0}

    nlp = _get_nlp()
    # Cap corpus length so spaCy doesn't choke on huge docs
    doc = nlp(text[:100_000])

    tokens = [t for t in doc if not t.is_space]
    n_tokens = len(tokens) or 1
    sents = list(doc.sents) or [doc[:]]
    n_sents = len(sents) or 1

    mean_sent_len = n_tokens / n_sents
    noun_chunks = list(doc.noun_chunks)
    noun_phrase_density = len(noun_chunks) / n_tokens
    numeric_density = sum(1 for t in tokens if t.like_num) / n_tokens
    mean_word_len = np.mean([len(t.text) for t in tokens]) if tokens else 0.0

    if prefix == "q":
        return {
            "q_n_tokens": float(n_tokens),
            "q_mean_sent_len": float(mean_sent_len),
            "q_noun_phrase_density": float(noun_phrase_density),
            "q_numeric_density": float(numeric_density),
            "q_mean_word_len": float(mean_word_len),
        }
    return {
        "c_mean_sent_len": float(mean_sent_len),
        "c_noun_phrase_density": float(noun_phrase_density),
        "c_numeric_density": float(numeric_density),
        "c_mean_word_len": float(mean_word_len),
    }


# ─────────────────────── Corpus text cache ───────────────────────────────────

def _load_corpus_texts() -> dict:
    """
    Build {corpus_id: corpus_text} the same way runner.py does, so corpus-level
    features match what was actually indexed. Prefers data/corpora/<id>.txt,
    falls back to deduped source sentences from the QA dataset.
    """
    texts = {}
    with open(settings.QA_DATASET_PATH, encoding="utf-8") as f:
        data = json.load(f)

    for corpus in data["corpora"]:
        cid = corpus["corpus_id"]
        corpus_file = settings.CORPORA_DIR / f"{cid}.txt"
        if corpus_file.exists() and corpus_file.read_text(encoding="utf-8").strip():
            texts[cid] = corpus_file.read_text(encoding="utf-8").strip()
        else:
            seen, sents = set(), []
            for qa in corpus["qa_pairs"]:
                s = qa.get("source_sentence", "").strip()
                if s and s not in seen:
                    seen.add(s)
                    sents.append(s)
            texts[cid] = " ".join(sents)
    return texts


def _load_questions() -> dict:
    """Build {(corpus_id, qa_id): question_text} for query-level features."""
    qmap = {}
    with open(settings.QA_DATASET_PATH, encoding="utf-8") as f:
        data = json.load(f)
    for corpus in data["corpora"]:
        cid = corpus["corpus_id"]
        for qa in corpus["qa_pairs"]:
            qmap[(cid, qa["id"])] = qa["question"]
    return qmap


# ─────────────────────── Label building ──────────────────────────────────────

def _best_config_from_real_scores() -> pd.DataFrame:
    """
    Use real per-corpus RAGAS scores. For each corpus, the config with the
    highest faithfulness becomes the label. Returns one row per corpus.
    """
    scores_path = PER_CORPUS_SCORES if PER_CORPUS_SCORES.exists() else (settings.RESULTS_DIR / "scores_by_corpus.csv")
    if not scores_path.exists():
        raise FileNotFoundError(
            f"Neither {PER_CORPUS_SCORES} nor {settings.RESULTS_DIR / 'scores_by_corpus.csv'} was found.\n"
            f"Run `python -m src.analysis --per-corpus` first, or use --proxy "
            f"for a test run with lexical-overlap labels."
        )
    scores = pd.read_csv(scores_path)
    scores["config"] = (scores["chunking"] + "__" +
                        scores["retriever"] + "__" + scores["llm"])

    rows = []
    for cid, grp in scores.groupby("corpus"):
        best = grp.sort_values("faithfulness", ascending=False).iloc[0]
        rows.append({"corpus": cid, "best_config": best["config"]})
    return pd.DataFrame(rows)


def _best_config_from_proxy() -> pd.DataFrame:
    """
    TEST-MODE fallback. Lexical-overlap proxy per (corpus, qa_id).
    Not for paper results — only to exercise the pipeline before real runs.
    """
    if not PREDICTIONS_DIR.exists() or not list(PREDICTIONS_DIR.glob("*.json")):
        raise FileNotFoundError(
            f"No predictions in {PREDICTIONS_DIR}. Run `python -m src.runner` first."
        )

    buckets = defaultdict(list)
    for path in sorted(PREDICTIONS_DIR.glob("*.json")):
        chunking, retriever, llm = path.stem.split("__")
        cfg = f"{chunking}__{retriever}__{llm}"
        with open(path, encoding="utf-8") as f:
            for rec in json.load(f):
                key = (rec["corpus"], rec["qa_id"])
                buckets[key].append({
                    "config": cfg,
                    "answer": rec.get("answer", ""),
                    "contexts": rec.get("contexts", []),
                    "ground_truth": rec.get("ground_truth", ""),
                })

    rows = []
    for (corpus, qa_id), entries in buckets.items():
        gt = set(entries[0]["ground_truth"].lower().split())
        scored = []
        for e in entries:
            ans = set(e["answer"].lower().split())
            ctx = set(" ".join(e["contexts"]).lower().split())
            overlap = len(gt & ans) + 0.5 * len(gt & ctx)
            scored.append((overlap, e["config"]))
        scored.sort(reverse=True)
        rows.append({"corpus": corpus, "qa_id": qa_id,
                     "best_config": scored[0][1]})
    return pd.DataFrame(rows)


# ─────────────────────── Build full training table ───────────────────────────

def build_training_data(use_proxy: bool = False) -> pd.DataFrame:
    """
    Assemble feature matrix + labels.

    Real-score mode: one row per corpus (label = best config by faithfulness),
        query features averaged over that corpus's questions.
    Proxy mode: one row per (corpus, qa_id), query features from that question.
    """
    corpus_texts = _load_corpus_texts()
    questions = _load_questions()

    # Pre-compute corpus-level features once per corpus
    corpus_feats = {
        cid: extract_text_features(text, prefix="c")
        for cid, text in corpus_texts.items()
    }

    rows = []

    if use_proxy:
        labels = _best_config_from_proxy()
        for _, r in labels.iterrows():
            cid, qa_id = r["corpus"], r["qa_id"]
            q_text = questions.get((cid, qa_id), "")
            feats = {**extract_text_features(q_text, "q"), **corpus_feats.get(cid, {})}
            feats["corpus"] = cid
            feats["query_type"] = "factual"  # proxy mode has no clean type split
            feats["best_config"] = r["best_config"]
            rows.append(feats)
    else:
        labels = _best_config_from_real_scores()
        for _, r in labels.iterrows():
            cid = r["corpus"]
            # Average query features across all questions in this corpus
            q_feat_list = [
                extract_text_features(q, "q")
                for (c, _qid), q in questions.items() if c == cid
            ]
            if q_feat_list:
                avg_q = {k: float(np.mean([d[k] for d in q_feat_list]))
                         for k in q_feat_list[0]}
            else:
                avg_q = extract_text_features("", "q")
            feats = {**avg_q, **corpus_feats.get(cid, {})}
            feats["corpus"] = cid
            feats["query_type"] = "mixed"
            feats["best_config"] = r["best_config"]
            rows.append(feats)

    df = pd.DataFrame(rows)
    df.to_csv(TRAINING_DATA_PATH, index=False)
    print(f"Saved training data → {TRAINING_DATA_PATH} ({len(df)} rows)")
    return df


# ─────────────────────── Encode features ─────────────────────────────────────

def _encode(df: pd.DataFrame, encoders: dict | None = None):
    """Build the numeric feature matrix X and label vector y."""
    fit = encoders is None
    if fit:
        encoders = {
            "corpus": LabelEncoder().fit(df["corpus"]),
            "query_type": LabelEncoder().fit(df["query_type"]),
            "best_config": LabelEncoder().fit(df["best_config"]),
        }

    X = df[[c for c in FEATURE_COLS if c not in ("corpus_enc", "query_type_enc")]].copy()
    X["corpus_enc"] = encoders["corpus"].transform(df["corpus"])
    X["query_type_enc"] = encoders["query_type"].transform(df["query_type"])
    X = X[FEATURE_COLS]  # enforce stable column order for SHAP

    y = encoders["best_config"].transform(df["best_config"]) if "best_config" in df else None
    return X, y, encoders


# ─────────────────────── Train ───────────────────────────────────────────────

def train(df: pd.DataFrame, run_shap: bool = False):
    X, y, encoders = _encode(df)
    n_classes = len(set(y))

    print(f"\nTraining on {len(df)} samples, {n_classes} distinct config labels.")
    print("Label distribution:")
    print(df["best_config"].value_counts().to_string())

    clf = RandomForestClassifier(n_estimators=200, random_state=42)

    # Cross-validation only when there's enough data per class
    if n_classes > 1 and len(df) >= 10:
        n_folds = min(5, len(df) // n_classes) or 2
        try:
            cv = cross_val_score(clf, X, y, cv=n_folds)
            print(f"\n{n_folds}-fold CV accuracy: "
                  f"{cv.mean():.3f} (+/- {cv.std():.3f})")
        except Exception as e:
            print(f"\n[CV skipped] {e}")

    # Hold-out report when feasible
    min_class_count = min(pd.Series(y).value_counts()) if len(y) > 0 else 0
    if n_classes > 1 and len(df) >= 2 * n_classes and min_class_count >= 2:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_te)
        present = sorted(set(y_te) | set(y_pred))
        names = [encoders["best_config"].classes_[i] for i in present]
        print("\nHold-out classification report:")
        print(classification_report(y_te, y_pred, labels=present,
                                    target_names=names, zero_division=0))
    else:
        print("\n[Note] Dataset too small for a hold-out split — "
              "training on all data. Expect optimistic accuracy with few corpora.")

    # Final fit on all data
    clf.fit(X, y)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": clf, "encoders": encoders,
                     "feature_cols": FEATURE_COLS}, f)
    print(f"\nSaved model → {MODEL_PATH}")

    # Feature importance (always cheap, good for the paper)
    importances = sorted(zip(FEATURE_COLS, clf.feature_importances_),
                         key=lambda t: t[1], reverse=True)
    print("\nFeature importances:")
    for name, imp in importances:
        print(f"  {name:24s} {imp:.4f}")

    if run_shap:
        _run_shap(clf, X, encoders)

    return clf, encoders


# ─────────────────────── SHAP explainability ─────────────────────────────────

def _run_shap(clf, X: pd.DataFrame, encoders: dict):
    """
    Generate SHAP feature-attribution plots. This is the viva centrepiece:
    it shows WHICH linguistic features drove each configuration choice.
    """
    try:
        import shap
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[SHAP skipped] Install with: pip3 install shap")
        return

    print("\nComputing SHAP values...")
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X)

    # Summary bar plot (global feature importance, all classes)
    plt.figure()
    shap.summary_plot(shap_values, X, feature_names=FEATURE_COLS,
                      plot_type="bar", show=False)
    out_bar = RECOMMENDER_DIR / "shap_summary_bar.png"
    plt.savefig(out_bar, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  saved {out_bar.name}")

    # Per-class beeswarm for the first class (detailed attribution)
    try:
        plt.figure()
        # shap_values is a list (one array per class) for RF multiclass
        vals = shap_values[0] if isinstance(shap_values, list) else shap_values
        shap.summary_plot(vals, X, feature_names=FEATURE_COLS, show=False)
        out_bee = RECOMMENDER_DIR / "shap_beeswarm.png"
        plt.savefig(out_bee, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  saved {out_bee.name}")
    except Exception as e:
        print(f"  [beeswarm skipped] {e}")


# ─────────────────────── Predict ─────────────────────────────────────────────

def predict(corpus: str, query_text: str) -> str:
    """
    Predict best config for a corpus + an actual query string.
    Computes the same NLP features used in training.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Train first.")
    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)
    clf, encoders = bundle["model"], bundle["encoders"]

    corpus_texts = _load_corpus_texts()
    c_text = corpus_texts.get(corpus, "")

    feats = {**extract_text_features(query_text, "q"),
             **extract_text_features(c_text, "c")}
    feats["corpus"] = corpus
    qt_classes = list(getattr(encoders["query_type"], "classes_", ["factual"]))
    feats["query_type"] = "mixed" if "mixed" in qt_classes else qt_classes[0]

    df = pd.DataFrame([feats])
    try:
        X, _, _ = _encode(df, encoders=encoders)
    except ValueError as e:
        return f"Unknown corpus '{corpus}': {e}"

    idx = clf.predict(X)[0]
    config = encoders["best_config"].inverse_transform([idx])[0]

    proba = clf.predict_proba(X)[0]
    return config


# ─────────────────────── Main ────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="RAG-Bench India recommender")
    parser.add_argument("--predict", nargs=2, metavar=("CORPUS", "QUERY_TEXT"),
                        help="Skip training, predict for a corpus + query string.")
    parser.add_argument("--proxy", action="store_true",
                        help="TEST MODE: lexical-overlap labels (not for paper).")
    parser.add_argument("--shap", action="store_true",
                        help="Generate SHAP explainability plots after training.")
    args = parser.parse_args()

    if args.predict:
        corpus, query = args.predict
        print(f"({corpus}) “{query}”")
        print(f"  → {predict(corpus, query)}")
        return

    df = build_training_data(use_proxy=args.proxy)
    train(df, run_shap=args.shap)

    print("\n=== Demo predictions ===")
    demo_queries = {
        "legal":        "What is an intermediary under the IT Act?",
        "educational":  "Explain the process of photosynthesis.",
        "government":   "How many people did PMGDISHA train?",
        "agricultural": "How do I control pink stem borer in wheat?",
    }
    for corpus, q in demo_queries.items():
        try:
            print(f"  ({corpus:13s}) → {predict(corpus, q)}")
        except Exception as e:
            print(f"  ({corpus}) → error: {e}")


if __name__ == "__main__":
    main()
