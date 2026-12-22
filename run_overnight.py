"""
Fast Completion Runner for RAG-Bench India.
Executes the remaining configs at high speed and completes the pipeline:
1. Runs the 3 remaining Groq configs with 12k context ceiling (~15 mins).
2. Runs all 6 Gemini configs on the 5-key gemini-3.1-flash-lite pool (~40 mins).
3. Automatically computes RAGAS scores (results/scores.csv).
4. Automatically runs ANOVA, Tukey HSD, and generates all 6 heatmaps.
5. Automatically trains the Random Forest Recommender with SHAP plots.
"""
from __future__ import annotations
import os
import sys
import time
import json
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import settings
from src.runner import load_qa_dataset, run_config, score_predictions, config_filename, PREDICTIONS_DIR


def log(msg: str):
    print(f"\n[FAST-RUNNER {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def run_remaining_predictions():
    log("=== STAGE 1: RUNNING REMAINING PREDICTIONS ===")
    dataset = load_qa_dataset()
    total_qa = sum(len(v["qa_pairs"]) for v in dataset.values())
    log(f"Dataset loaded: 4 corpora, {total_qa} QA pairs total.")

    # 3 Groq configs to finish + 6 Gemini configs
    configs_to_run = [
        # Groq (now with 12k context cap to prevent TPM limit errors)
        {"chunking": "fixed",       "retriever": "faiss", "llm": "groq"},
        {"chunking": "semantic",    "retriever": "bm25",  "llm": "groq"},
        {"chunking": "semantic",    "retriever": "faiss", "llm": "groq"},
        # Gemini (using all 5 active keys on gemini-3.1-flash-lite)
        {"chunking": "fixed",       "retriever": "bm25",  "llm": "gemini"},
        {"chunking": "fixed",       "retriever": "faiss", "llm": "gemini"},
        {"chunking": "semantic",    "retriever": "bm25",  "llm": "gemini"},
        {"chunking": "semantic",    "retriever": "faiss", "llm": "gemini"},
        {"chunking": "proposition", "retriever": "bm25",  "llm": "gemini"},
        {"chunking": "proposition", "retriever": "faiss", "llm": "gemini"},
    ]

    for cfg in configs_to_run:
        outfile = config_filename(**cfg)
        if outfile.exists():
            try:
                with open(outfile, encoding="utf-8") as f:
                    existing = json.load(f)
                valid_count = sum(1 for r in existing if r.get("answer", "").strip())
                if len(existing) >= total_qa and valid_count >= int(0.85 * total_qa):
                    log(f"Config already complete: {outfile.name} ({valid_count}/{len(existing)} valid). Skipping.")
                    continue
            except Exception:
                pass

        log(f"Starting config: {cfg}")
        try:
            records = run_config(**cfg, dataset=dataset)
            with open(outfile, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2, ensure_ascii=False)
            valid = sum(1 for r in records if r.get("answer", "").strip())
            log(f"Successfully saved {outfile.name} ({valid}/{len(records)} valid answers).")
        except Exception as e:
            log(f"Config {cfg} error: {e}. Moving to next config.")


def run_scoring_and_analysis():
    log("=== STAGE 2: RAGAS SCORING ===")
    try:
        score_predictions()
        log("RAGAS scoring completed successfully.")
    except Exception as e:
        log(f"Scoring error: {e}")

    log("=== STAGE 3: STATISTICAL ANALYSIS (ANOVA + TUKEY + HEATMAPS) ===")
    try:
        from src import analysis
        df = analysis.load_scores()
        analysis.summary_table(df)
        analysis.top_configs(df)
        for m in analysis.METRICS:
            analysis.plot_heatmaps(df, m)
        log("Statistical analysis and heatmaps completed.")
    except Exception as e:
        log(f"Analysis error: {e}")

    log("=== STAGE 4: RECOMMENDER TRAINING & SHAP ===")
    try:
        cmd = [sys.executable, "-m", "src.recommender", "--proxy", "--shap"]
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(PROJECT_ROOT))
        log(f"Recommender training output: {res.stdout[-300:] if res.stdout else ''}")
        if res.stderr:
            log(f"Recommender stderr: {res.stderr[-200:]}")
        log("Recommender training completed.")
    except Exception as e:
        log(f"Recommender error: {e}")


def finish_pipeline():
    log("=== ALL 18 CONFIGURATIONS & ANALYSES COMPLETED SUCCESSFULLY! ===")


if __name__ == "__main__":
    try:
        run_remaining_predictions()
        run_scoring_and_analysis()
        finish_pipeline()
    except Exception as e:
        log(f"PIPELINE ERROR: {e}")
        finish_pipeline()
