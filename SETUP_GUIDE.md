# RAG-Bench India: Quick Setup & Run Guide

Welcome to **RAG-Bench India** — a comprehensive empirical benchmark and interactive evaluation platform for Retrieval-Augmented Generation across Indian statutory, educational, governmental, and agricultural corpora.

---

## ⚡ Quick Start in 4 Simple Steps

### 1. Prerequisites
- **Python 3.10 or 3.11** installed.
- (Optional) Git installed.

---

### 2. Set Up Virtual Environment

Open your terminal (macOS/Linux) or Command Prompt (Windows) inside the project folder:

**On macOS / Linux:**
```bash
# Create virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate
```

**On Windows:**
```cmd
# Create virtual environment
python -m venv venv

# Activate it
venv\Scripts\activate
```

---

### 3. Install Dependencies

Upgrade `pip` and install all required libraries:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note for Apple Silicon Mac (M1/M2/M3/M4):**  
> If using Anaconda/Miniconda on Apple Silicon, `faiss-cpu` can also be installed via:
> ```bash
> conda install -c conda-forge faiss-cpu
> ```

---

### 4. Configure API Keys

1. Duplicate `.env.example` to create `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` in any text editor and paste your free API keys:
   - **Google Gemini** (Free): [https://aistudio.google.com/](https://aistudio.google.com/)
   - **Groq** (Free): [https://console.groq.com/](https://console.groq.com/)
   - **DeepSeek** (Optional): [https://platform.deepseek.com/](https://platform.deepseek.com/)

*(At minimum, adding a free Gemini key enables the entire pipeline, OCR, and evaluation models).*

> **Co-Developer Quick Note:**  
> If you received this bundle directly from the team, the `.env` file is already included with shared project API keys pre-configured, so you can skip this step and proceed immediately to **Step 5**!

---

## 🚀 How to Run the Project

Run the dedicated one-command launcher:

```bash
python launch.py
```

### What this does automatically:
1. Clears any stale processes holding port `8501`.
2. Launches the Streamlit app.
3. Automatically opens your default web browser to [http://localhost:8501](http://localhost:8501).
4. Press `Ctrl + C` in your terminal anytime to shut down cleanly without leaving background processes.

Alternatively, you can also launch directly via:
```bash
streamlit run app.py
```

---

## 🧪 Optional: Run Automated Test Suite

To verify all 5 knowledge modes, multimodal OCR, and Claim 4 verification programmatically:

```bash
python test_live_rag.py
```

Enjoy exploring RAG-Bench India!
