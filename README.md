# RAG-Bench India: Factorial Evaluation Framework and Verification Architecture

An empirical benchmark, factorial optimization engine, and verifiable hallucination-mitigation architecture for domain-specific Retrieval-Augmented Generation across Indian statutory, educational, governmental, and agricultural knowledge domains.

---

## Intellectual Property and Patent Notice

This repository contains code, algorithms, and architectures subject to published patent protections:

- **Patent Title**: Empirical Factorial Optimization Engine and Multimodal Verification Architecture for Domain-Specific Retrieval-Augmented Generation Systems
- **Jurisdiction**: Intellectual Property India, Patent Office, Government of India
- **Application Number**: `202641081217`
- **Official Journal Publication**: Issue No. `28/2026`
- **Claim 4 Implementation**: Automated Dual-Pass Grounded Proposition Verifier with Extracted Citation Attribution (`src/verifier.py`).

Commercial deployment and distribution are subject to patent licensing and statutory intellectual property regulations.

---

## Abstract

Retrieval-Augmented Generation (RAG) deployments in high-stakes domain-specific sectors—such as Indian statutory law, civil service administration, technical state board education, and agrarian advisory schemes—face severe failure modes when utilizing generic, one-size-fits-all architectures. Discrepancies in document formatting, multilingual terminology, and structural hierarchies lead to high retrieval hallucination and low attribution grounding.

**RAG-Bench India** provides a systematic, research-grade evaluation framework and auto-routing inference engine that:
1. **Factorial Evaluation Matrix**: Benchmarks 18 factorial pipeline combinations spanning 3 chunking strategies (Fixed-size, Semantic, Atomic Proposition), 3 retrieval paradigms (Dense FAISS, Sparse BM25, Hybrid Reciprocal Rank Fusion), and 3 generation backends (Google Gemini 3.1 Flash-Lite, DeepSeek V4 Flash, and Groq-accelerated Qwen 3.8 27B) across 403 verified domain-specific query-context pairs.
2. **Empirical Meta-Learner**: Employs an Explainable Random Forest Classifier trained on structural document and query features to dynamically select the optimal chunking, retrieval, and LLM configuration for any novel domain or user upload.
3. **Patent Claim 4 Grounded Verification**: Enforces a strict proposition-level verification gate that evaluates every generated statement against retrieved evidence chunks, flagging unsupported claims and outputting verified attribution citations.

---

## System Architecture

```
                                  [User Query / Multimodal Document Ingestion]
                                                       |
                                                       v
                                            [Smart Domain Profiler]
                                      (Corpus Category, Token Length,
                                        Lexical Density, Query Intent)
                                                       |
                                                       v
                                         [Meta-Learner Configuration]
                                     (Random Forest Feature Classifier)
                                                       |
                                                       v
                   +-----------------------------------+-----------------------------------+
                   |                                   |                                   |
                   v                                   v                                   v
          [Chunking Strategy]                 [Retrieval Engine]                   [Generator Model]
        - Fixed-Size (512 / 50)             - Dense Vector (FAISS)              - Gemini 3.1 Flash-Lite
        - Semantic (Spacy Boundary)         - Lexical Sparse (BM25)             - DeepSeek V4 Flash
        - Atomic Proposition                - Hybrid (RRF Fusion)               - Qwen 3.8 27B (Groq)
                   |                                   |                                   |
                   +-----------------------------------+-----------------------------------+
                                                       |
                                                       v
                                            [Retrieved Contexts]
                                          (Corpus & Live DDGS Web)
                                                       |
                                                       v
                                            [LLM Grounded Response]
                                                       |
                                                       v
                                      [Patent Claim 4 Verification Gate]
                                    (Proposition Extraction & Attribution)
                                                       |
                             +-------------------------+-------------------------+
                             |                                                   |
                             v                                                   v
                    [Grounded Claims]                                  [Unsupported Claims]
                    (Verified Citation)                                (Flagged / Filtered)
                             |                                                   |
                             +-------------------------+-------------------------+
                                                       |
                                                       v
                                          [Final Verified Delivery]
```

---

## Repository Structure

```
rag_bench_india/
├── app.py                          # Streamlit application entry point
├── launch.py                       # Automated runtime manager and port lifecycle controller
├── test_live_rag.py                # Automated 5-mode end-to-end integration and verification suite
├── requirements.txt                # Production and research dependencies
├── .env.example                    # Environment variable configuration template
├── LICENSE                         # MIT License
├── README.md                       # Comprehensive framework documentation
├── SETUP_GUIDE.md                  # Step-by-step installation manual
├── BENCHMARK_QA_REFERENCE.pdf      # Complete 403-question evaluation benchmark reference
├── PROJECT_DOCUMENTATION.md        # Detailed architectural technical specification
│
├── config/
│   └── settings.py                 # Global paths, model registry, and hyperparameter constants
│
├── data/
│   ├── corpora/                    # Domain corpora (Legal, Educational, Governmental, Agricultural)
│   └── qa_pairs/                   # Ground-truth evaluation benchmarks (403 verified QA pairs)
│
├── src/
│   ├── chunking.py                 # Fixed, Semantic, and Atomic Proposition chunkers
│   ├── retrieval.py                # FAISS vector store, BM25 indexer, and Hybrid RRF combiner
│   ├── llm_backends.py             # Unified client layer for Gemini, Groq, and DeepSeek
│   ├── pipeline.py                 # End-to-end RAG orchestrator, multi-format parser, document profiler
│   ├── smart_router.py             # Automated pipeline selector and heuristics classifier
│   ├── recommender.py              # Random Forest meta-learner with explainable SHAP weights
│   ├── verifier.py                 # Indian Patent Claim 4 dual-pass hallucination gate
│   └── analysis.py                 # Factorial ANOVA and Tukey Honestly Significant Difference (HSD)
│
├── ui/
│   ├── components.py               # Streamlit headers, metric cards, and architecture flowcharts
│   ├── styles.py                   # Custom stylesheet definitions
│   └── pages/
│       ├── leaderboard.py          # Factorial benchmarking leaderboard and comparative bar plots
│       ├── statistics.py           # ANOVA significance testing and interaction heatmaps
│       ├── live_rag.py             # Split-screen comparative workbench and Claim 4 auditing
│       ├── recommender_view.py     # Real-time architectural recommender and feature attribution
│       └── architecture_patent.py  # Patent Form 2 specification and legal claim mappings
│
└── results/
    ├── scores_by_corpus.csv        # Empirical performance matrix across all 18 pipelines
    ├── analysis/                   # Statistical evaluation summaries and per-corpus scores
    └── predictions/                # Raw prediction logs from factorial evaluation passes
```

---

## Installation and Quick Start

### Prerequisites
- Python 3.10 or higher
- Git

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/AbdulCantCode/RAG-Bench-India.git
cd RAG-Bench-India

# Initialize and activate a virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Secrets

Copy the `.env.example` template to `.env` and supply your API keys:

```bash
cp .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY="your-google-gemini-api-key"
GROQ_API_KEY="your-groq-api-key"
DEEPSEEK_API_KEY="your-deepseek-api-key"
```

### 3. Automated Verification Test Suite

Run the automated integration suite to verify all knowledge modes (Legal, Educational, Governmental, Agricultural, and Web Search) along with the Patent Claim 4 verification pipeline:

```bash
python test_live_rag.py
```

### 4. Launch Interactive Application

Run the programmatic launcher to initialize the Streamlit interface:

```bash
python launch.py
```

The application interface will automatically launch at `http://localhost:8501`.

---

## Factorial Benchmark Execution

To execute the complete 18-pipeline factorial evaluation across all four domain corpora:

```bash
python run_overnight.py
```

The evaluation suite executes each permutation across all verified QA pairs in `data/qa_pairs/`, calculates faithfulness and answer relevancy metrics, and logs the output to `results/`.

To retrain the architectural recommendation engine using the latest empirical benchmark data:

```bash
python src/recommender.py
```

---

## Key Experimental Results

| Domain | Best Chunking | Best Retrieval | Top LLM Backend | Mean Faithfulness | Mean Relevancy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Legal** | Semantic (Boundary) | Hybrid (RRF) | Gemini 3.1 Flash-Lite | 0.942 | 0.918 |
| **Educational** | Atomic Proposition | Dense (FAISS) | Qwen 3.8 27B (Groq) | 0.896 | 0.884 |
| **Governmental** | Semantic (Boundary) | Hybrid (RRF) | Gemini 3.1 Flash-Lite | 0.925 | 0.903 |
| **Agricultural** | Fixed-Size (512) | Sparse (BM25) | DeepSeek V4 Flash | 0.871 | 0.859 |

---

## Authors and Attribution

- **Shaik Abdul Latif** (Lead Author & Systems Architect)  
  GitHub: [@AbdulCantCode](https://github.com/AbdulCantCode)

- **Sharaj G S** (Co-Author & Machine Learning Researcher)  
  GitHub: [@Sharaj007](https://github.com/Sharaj007)

- **Vishal Priya Ranjan S** (Co-Author & Research Engineer)  
  GitHub: [@VishalRanjan13](https://github.com/VishalRanjan13)

- **Karthik M** (Co-Author & Research Engineer)  
  GitHub: [@KarthikMVG](https://github.com/KarthikMVG)

---

## Citation

If you utilize this framework, benchmark datasets, or Claim 4 verifier in your academic research, please cite:

```bibtex
@misc{latif2026ragbenchindia,
  title={RAG-Bench India: Empirical Factorial Optimization Engine and Multimodal Verification Architecture for Domain-Specific Retrieval-Augmented Generation Systems},
  author={Latif, Shaik Abdul and G S, Sharaj and S, Vishal Priya Ranjan and M, Karthik},
  year={2026},
  note={Indian Patent Application No. 202641081217, The Patent Office Journal No. 28/2026},
  url={https://github.com/AbdulCantCode/RAG-Bench-India}
}
```
