"""
Statistical analysis of RAG-Bench India ablation results.

Reads results/scores.csv (produced by runner.py) and produces:
- ANOVA tables for each metric across the 3 axes (chunking, retriever, llm)
- Tukey HSD post-hoc pairwise significance tests
- Heatmaps (PNG + PDF) per metric pair
- Per-corpus breakdown by re-scoring prediction JSONs per corpus

Outputs go to results/analysis/.

Usage:
    python -m src.analysis
    python -m src.analysis --metric faithfulness
    python -m src.analysis --per-corpus          # corpus-level breakdown
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd

from config import settings


ANALYSIS_DIR = settings.RESULTS_DIR / "analysis"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
PREDICTIONS_DIR = settings.RESULTS_DIR / "predictions"
SCORES_CSV = settings.RESULTS_DIR / "scores.csv"

METRICS = ["faithfulness", "answer_relevancy",
           "context_recall", "context_precision"]
AXES = ["chunking", "retriever", "llm"]


# ─────────────────────── Loading ─────────────────────────────────────────────

def load_scores() -> pd.DataFrame:
    if not SCORES_CSV.exists():
        raise FileNotFoundError(
            f"{SCORES_CSV} not found. Run `python -m src.runner` first."
        )
    df = pd.read_csv(SCORES_CSV)
    missing = [m for m in METRICS if m not in df.columns]
    if missing:
        raise ValueError(f"scores.csv is missing columns: {missing}")
    return df


# ─────────────────────── ANOVA ───────────────────────────────────────────────

def run_anova(df: pd.DataFrame, metric: str) -> dict:
    """One-way ANOVA per axis. Returns {axis: (F, p)}."""
    out = {}
    for axis in AXES:
        groups = [g[metric].dropna().values for _, g in df.groupby(axis)]
        if len(groups) < 2 or any(len(g) < 2 for g in groups):
            out[axis] = (float("nan"), float("nan"))
            continue
        f, p = stats.f_oneway(*groups)
        out[axis] = (float(f), float(p))
    return out


def run_tukey(df: pd.DataFrame, metric: str, axis: str) -> str:
    """Tukey HSD post-hoc. Returns the result table as a string."""
    try:
        clean = df[[metric, axis]].dropna()
        res = pairwise_tukeyhsd(clean[metric], clean[axis])
        return str(res)
    except Exception as e:
        return f"  Tukey failed: {e}"


# ─────────────────────── Heatmaps ────────────────────────────────────────────

def plot_heatmaps(df: pd.DataFrame, metric: str):
    """
    One heatmap per pair of axes, averaged over the third.
    Saves both PNG (for quick viewing) and PDF (for IEEE paper).
    """
    pairs = [
        ("chunking", "retriever"),
        ("chunking", "llm"),
        ("retriever", "llm"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"RAGAS Metric: {metric}", fontsize=14, fontweight="bold")

    for ax, (a, b) in zip(axes, pairs):
        pivot = df.pivot_table(index=a, columns=b, values=metric, aggfunc="mean")
        # Guard: replace NaN with 0 only for annotation; keep NaN visible
        annot_data = pivot.round(3).fillna("N/A")
        sns.heatmap(
            pivot,
            annot=annot_data,
            fmt="",                    # fmt="" because annot_data is mixed type
            cmap="viridis",
            ax=ax,
            cbar_kws={"label": metric},
            linewidths=0.5,
        )
        ax.set_title(f"{a} × {b}", fontsize=11)
        ax.set_xlabel(b)
        ax.set_ylabel(a)

    plt.tight_layout()

    # Save as both PNG (preview) and PDF (paper-ready)
    for ext in ("png", "pdf"):
        out = ANALYSIS_DIR / f"heatmap_{metric}.{ext}"
        plt.savefig(out, dpi=300, bbox_inches="tight")
        print(f"  saved {out.name}")
    plt.close()


# ─────────────────────── Summary table ───────────────────────────────────────

def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std of all metrics per axis level. Saved as CSV."""
    rows = []
    for axis in AXES:
        for level, group in df.groupby(axis):
            row = {"axis": axis, "level": level, "n": len(group)}
            for m in METRICS:
                row[f"{m}_mean"] = round(group[m].mean(), 4)
                row[f"{m}_std"]  = round(group[m].std(), 4)
            rows.append(row)
    out = pd.DataFrame(rows)
    out_path = ANALYSIS_DIR / "summary_by_axis.csv"
    out.to_csv(out_path, index=False)
    print(f"  saved {out_path.name}")
    return out


# ─────────────────────── Top configs ─────────────────────────────────────────

def top_configs(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """
    Rank all 18 configs by mean of the 4 RAGAS metrics.
    Faithfulness is the primary metric for hallucination reduction,
    so it's also shown separately for quick reference.
    """
    df = df.copy()
    df["overall_mean"] = df[METRICS].mean(axis=1)
    top = df.sort_values("overall_mean", ascending=False).head(k)
    out_path = ANALYSIS_DIR / "top_configs.csv"
    top.to_csv(out_path, index=False)
    print(f"  saved {out_path.name}")
    return top


# ─────────────────────── Per-corpus breakdown ─────────────────────────────────

def per_corpus_analysis():
    """
    Re-score each config's prediction JSON per corpus.
    Produces results/analysis/per_corpus_scores.csv.

    NOTE: This calls the RAGAS evaluator (Gemini judge) once per corpus
    per config = up to 18 × 4 = 72 Gemini calls. Run after full experiments.
    """
    import json
    from src.evaluator import evaluate_run

    if not PREDICTIONS_DIR.exists():
        print("No predictions directory found. Run src.runner first.")
        return

    rows = []
    pred_files = sorted(PREDICTIONS_DIR.glob("*.json"))
    if not pred_files:
        print("No prediction files found.")
        return

    for path in pred_files:
        parts = path.stem.split("__")
        if len(parts) != 3:
            continue
        chunking, retriever, llm = parts

        with open(path, encoding="utf-8") as f:
            records = json.load(f)

        # Group records by corpus
        corpora: dict = {}
        for r in records:
            cid = r.get("corpus", "unknown")
            corpora.setdefault(cid, []).append(r)

        for corpus_id, corpus_records in corpora.items():
            valid = [r for r in corpus_records if r.get("answer", "").strip()]
            if not valid:
                print(f"  [skip] {path.stem} / {corpus_id}: no valid answers")
                continue
            try:
                scores = evaluate_run(valid)
                scores.update({
                    "chunking":    chunking,
                    "retriever":   retriever,
                    "llm":         llm,
                    "corpus":      corpus_id,
                    "n_questions": len(valid),
                })
                rows.append(scores)
                print(f"  [scored] {path.stem} / {corpus_id}")
            except Exception as e:
                print(f"  [fail] {path.stem} / {corpus_id}: {e}")

    if rows:
        out = pd.DataFrame(rows)
        out_path = ANALYSIS_DIR / "per_corpus_scores.csv"
        out.to_csv(out_path, index=False)
        print(f"\nSaved per-corpus scores → {out_path}")

        # Per-corpus heatmap: best config per corpus by faithfulness
        pivot = out.pivot_table(
            index="corpus", columns="llm", values="faithfulness", aggfunc="mean"
        )
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap="viridis", ax=ax)
        ax.set_title("Faithfulness by Corpus × LLM (averaged over chunking + retriever)")
        plt.tight_layout()
        for ext in ("png", "pdf"):
            fig_path = ANALYSIS_DIR / f"heatmap_per_corpus.{ext}"
            plt.savefig(fig_path, dpi=300, bbox_inches="tight")
            print(f"  saved {fig_path.name}")
        plt.close()
    else:
        print("No per-corpus scores produced.")


# ─────────────────────── Main ────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="RAG-Bench India analysis")
    parser.add_argument("--metric", default=None,
                        help=f"Focus on one metric. Default = all: {METRICS}")
    parser.add_argument("--per-corpus", action="store_true",
                        help="Re-score predictions per corpus (costs Gemini API calls)")
    args = parser.parse_args()

    if args.per_corpus:
        print("=== Per-corpus analysis ===")
        per_corpus_analysis()
        return

    df = load_scores()
    print(f"Loaded {len(df)} configs from {SCORES_CSV.name}\n")

    metrics = [args.metric] if args.metric else METRICS

    print("=== Summary table ===")
    summary_table(df)

    print("\n=== Top configurations ===")
    top = top_configs(df)
    display_cols = AXES + METRICS + ["overall_mean"]
    print(top[display_cols].to_string(index=False))

    print("\n=== ANOVA + Tukey HSD ===")
    anova_lines = []
    for metric in metrics:
        anova_lines.append(f"\n--- {metric} ---")
        anova = run_anova(df, metric)
        for axis, (f, p) in anova.items():
            sig = "  ** significant" if p < 0.05 else ""
            anova_lines.append(f"  {axis:10s}  F={f:.3f}  p={p:.4f}{sig}")
            if p < 0.05:
                anova_lines.append(run_tukey(df, metric, axis))

    summary_text = "\n".join(anova_lines)
    print(summary_text)
    (ANALYSIS_DIR / "anova_tukey.txt").write_text(summary_text, encoding="utf-8")
    print(f"\n  saved anova_tukey.txt")

    print("\n=== Heatmaps ===")
    for metric in metrics:
        plot_heatmaps(df, metric)

    print(f"\nAll outputs saved to {ANALYSIS_DIR}")


if __name__ == "__main__":
    main()
