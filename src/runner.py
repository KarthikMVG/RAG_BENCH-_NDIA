"""
Runner: executes all 18 RAG configurations against the QA dataset,
saves predictions and per-config RAGAS scores.

Outputs:
    results/predictions/<chunking>__<retriever>__<llm>.json  (per-question outputs)
    results/scores.csv                                        (aggregate scores)

Resumable: skips configs whose prediction file already exists.
Critical given API rate limits and 8GB RAM constraints.

Usage:
    python -m src.runner
    python -m src.runner --corpora legal educational   # subset of corpora
    python -m src.runner --skip-eval                   # predictions only, no scoring
    python -m src.runner --only semantic faiss gemini  # single config
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Any

from tqdm import tqdm
from config import settings
from src.pipeline import RAGPipeline


PREDICTIONS_DIR = settings.RESULTS_DIR / "predictions"
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
SCORES_CSV = settings.RESULTS_DIR / "scores.csv"


# ─────────────────────── Data loading ────────────────────────────────────────

def _build_corpus_text(corpus_id: str, qa_pairs: list) -> str:
    """
    Resolve corpus text in priority order:
    1. Full document file at data/corpora/<corpus_id>.txt  (preferred)
    2. Concatenated source_sentences from QA pairs         (fallback)

    Full document text produces better chunking and more realistic retrieval.
    Swap in option 1 before running real experiments.
    """
    corpus_file = settings.CORPORA_DIR / f"{corpus_id}.txt"
    if corpus_file.exists():
        text = corpus_file.read_text(encoding="utf-8").strip()
        if text:
            print(f"  [corpus] {corpus_id}: loaded from {corpus_file.name} "
                  f"({len(text):,} chars)")
            return text

    # Fallback: deduplicated source sentences
    print(f"  [corpus] {corpus_id}: no corpus file found, "
          f"using source_sentences fallback (add {corpus_file} for real runs)")
    seen, sentences = set(), []
    for qa in qa_pairs:
        s = qa.get("source_sentence", "").strip()
        if s and s not in seen:
            seen.add(s)
            sentences.append(s)
    return " ".join(sentences)


def load_qa_dataset(corpora_filter: List[str] | None = None) -> Dict[str, Dict]:
    """
    Returns:
        {corpus_id: {"corpus_text": str, "qa_pairs": [...]}}
    """
    with open(settings.QA_DATASET_PATH, encoding="utf-8") as f:
        data = json.load(f)

    out: Dict[str, Dict] = {}
    for corpus in data["corpora"]:
        cid = corpus["corpus_id"]
        if corpora_filter and cid not in corpora_filter:
            continue

        qa_pairs_raw = corpus["qa_pairs"]
        corpus_text = _build_corpus_text(cid, qa_pairs_raw)

        qa_pairs = [{
            "id":           qa["id"],
            "question":     qa["question"],
            "ground_truth": qa["answer"],
            "type":         qa.get("type", "factual"),
            "document":     qa.get("document", ""),
        } for qa in qa_pairs_raw]

        out[cid] = {"corpus_text": corpus_text, "qa_pairs": qa_pairs}
    return out


# ─────────────────────── Single config run ───────────────────────────────────

def run_config(chunking: str, retriever: str, llm: str,
               dataset: Dict[str, Dict]) -> List[Dict[str, Any]]:
    """Run one (chunking, retriever, llm) config over all corpora and QA pairs."""
    throttle = settings.LLM_RATE_LIMIT_SLEEP.get(llm, 0.5)
    pipe = RAGPipeline(chunking=chunking, retriever=retriever, llm=llm)
    records = []

    for cid, payload in dataset.items():
        # Pass corpus_id so chunk metadata carries the right doc_id
        n_chunks = pipe.index(payload["corpus_text"], doc_id=cid)
        print(f"  [index] {cid}: {n_chunks} chunks")

        for qa in tqdm(payload["qa_pairs"], desc=f"{cid}"):
            try:
                answer, contexts = pipe.query(qa["question"])
            except RuntimeError as e:
                if "Safeguard" in str(e):
                    print(f"\n[CRITICAL SAFETY NET TRIGGERED] {e}")
                    raise e
                print(f"  [error] {qa['id']}: {e}")
                answer, contexts = "", []
            except Exception as e:
                print(f"  [error] {qa['id']}: {e}")
                answer, contexts = "", []

            records.append({
                "qa_id":        qa["id"],
                "corpus":       cid,
                "question":     qa["question"],
                "ground_truth": qa["ground_truth"],
                "type":         qa["type"],
                "document":     qa["document"],
                "answer":       answer,
                "contexts":     contexts,   # List[str], RAGAS-ready
            })
            time.sleep(throttle)

    return records


def config_filename(chunking: str, retriever: str, llm: str) -> Path:
    return PREDICTIONS_DIR / f"{chunking}__{retriever}__{llm}.json"


# ─────────────────────── Aggregate scoring ───────────────────────────────────

def score_predictions():
    import pandas as pd
    from src.evaluator import evaluate_run

    rows = []
    for path in sorted(PREDICTIONS_DIR.glob("*.json")):
        parts = path.stem.split("__")
        if len(parts) != 3:
            print(f"[skip] unexpected filename: {path.name}")
            continue
        chunking, retriever, llm = parts

        with open(path, encoding="utf-8") as f:
            records = json.load(f)

        # Drop empty answers — RAGAS will error on them
        valid = [r for r in records if r.get("answer", "").strip()]
        if not valid:
            print(f"[skip] {path.name}: no valid answers to score")
            continue

        # Stratified sample across corpora (up to 6 per corpus = 24 total) for high-speed robust scoring
        by_corpus = {}
        for r in valid:
            by_corpus.setdefault(r.get("corpus", "default"), []).append(r)
        eval_sample = []
        for c_list in by_corpus.values():
            eval_sample.extend(c_list[:6])

        try:
            scores = evaluate_run(eval_sample)
            scores.update({
                "chunking":    chunking,
                "retriever":   retriever,
                "llm":         llm,
                "n_questions": len(valid),
                "n_skipped":   len(records) - len(valid),
            })
            rows.append(scores)
            print(f"[scored] {path.name}: {scores}")
        except Exception as e:
            print(f"[fail]   {path.name}: {e}")

    if rows:
        import pandas as pd
        df = pd.DataFrame(rows)
        df.to_csv(SCORES_CSV, index=False)
        print(f"\nSaved scores → {SCORES_CSV}")
    else:
        print("No scores produced.")


# ─────────────────────── Main ────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="RAG-Bench India runner")
    parser.add_argument("--corpora", nargs="+", default=None,
                        help="Run only these corpus IDs (e.g. legal educational)")
    parser.add_argument("--skip-eval", action="store_true",
                        help="Generate predictions but skip RAGAS scoring")
    parser.add_argument("--only", nargs=3,
                        metavar=("CHUNKING", "RETRIEVER", "LLM"),
                        help="Run a single config (e.g. --only semantic faiss gemini)")
    parser.add_argument("--llms", nargs="+", default=None,
                        help="Run only these LLM backends (e.g. --llms groq deepseek)")
    args = parser.parse_args()

    dataset = load_qa_dataset(args.corpora)
    total_qa = sum(len(v["qa_pairs"]) for v in dataset.values())
    print(f"Loaded {len(dataset)} corpora, {total_qa} QA pairs total.\n")

    configs = (
        settings.ALL_CONFIGS if args.only is None
        else [{"chunking": args.only[0],
               "retriever": args.only[1],
               "llm":       args.only[2]}]
    )
    if args.llms:
        configs = [c for c in configs if c["llm"] in args.llms]

    for cfg in configs:
        outfile = config_filename(**cfg)
        if outfile.exists():
            try:
                with open(outfile, encoding="utf-8") as f:
                    existing = json.load(f)
                valid_count = sum(1 for r in existing if r.get("answer", "").strip())
                if len(existing) >= total_qa and valid_count >= int(0.9 * total_qa):
                    print(f"[skip-existing-complete] {outfile.name} ({valid_count}/{len(existing)} valid)")
                    continue
                else:
                    print(f"[re-running-incomplete] {outfile.name} ({valid_count}/{len(existing)} valid vs {total_qa} expected)")
            except Exception:
                pass

        print(f"\n{'='*50}")
        print(f"Config: {cfg}")
        print(f"{'='*50}")
        try:
            records = run_config(**cfg, dataset=dataset)
            with open(outfile, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2, ensure_ascii=False)
            print(f"  saved → {outfile.name} ({len(records)} records)")
        except Exception as e:
            print(f"  [config error] {e}")

    if not args.skip_eval:
        print("\n=== Scoring all predictions ===")
        score_predictions()


if __name__ == "__main__":
    main()
