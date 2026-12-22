"""
Corpus ingestion script for RAG-Bench India.

Fetches text from source URLs → data/corpora/*.txt

Strategy:
- Legal:       IndianKanoon (HTML) + CIC PDF
- Educational: NCERT PDFs (direct download)
- Government:  Wikipedia (reliable HTML) + pmkisan.gov.in + digitalindia.gov.in
- Agricultural: ICAR PDF + dac.gov.in + Wikipedia

Usage:
    python3 ingest_corpus.py
    python3 ingest_corpus.py --corpus government
"""
from __future__ import annotations
import argparse, io, re, time
from pathlib import Path
import requests

PROJECT_ROOT = Path(__file__).resolve().parent
CORPORA_DIR  = PROJECT_ROOT / "data" / "corpora"
CORPORA_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}
TIMEOUT = 45
DELAY   = 1.5


def fetch_html(url: str, min_words: int = 80) -> str:
    from bs4 import BeautifulSoup
    resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script","style","nav","footer","header",
                     "aside","form","noscript","iframe","table"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [l.strip() for l in text.splitlines() if len(l.strip()) > 25]
    result = "\n".join(lines)
    return result if len(result.split()) >= min_words else ""


def fetch_pdf(url: str) -> str:
    import pdfplumber
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    parts = []
    with pdfplumber.open(io.BytesIO(resp.content)) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                parts.append(t)
    return "\n".join(parts)


def fetch(url: str, label: str) -> str:
    print(f"  Fetching: {label}")
    try:
        text = fetch_pdf(url) if url.lower().endswith(".pdf") else fetch_html(url)
        if not text or len(text.split()) < 50:
            print(f"    ✗ Too little text")
            time.sleep(DELAY)
            return ""
        print(f"    ✓ {len(text.split()):,} words")
        time.sleep(DELAY)
        return text
    except Exception as e:
        print(f"    ✗ {e}")
        time.sleep(DELAY)
        return ""


def clean(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text).strip()


SOURCES = {

    "legal": [
        ("IT Act 2000",
         "https://indiankanoon.org/doc/1965344/"),
        ("RTI Act 2005 — IndianKanoon",
         "https://indiankanoon.org/doc/671631/"),
        ("RTI Act 2005 — CIC PDF",
         "https://cic.gov.in/sites/default/files/RTI-Act_English.pdf"),
        ("Consumer Protection Act 2019",
         "https://indiankanoon.org/doc/116852038/"),
        ("Insolvency and Bankruptcy Code 2016",
         "https://indiankanoon.org/doc/116681489/"),
        ("Bharatiya Nyaya Sanhita 2023",
         "https://indiankanoon.org/doc/164702107/"),
        ("Digital Personal Data Protection Act 2023",
         "https://indiankanoon.org/doc/154091537/"),
    ],

    "educational": [
        ("NCERT Class 10 Science Ch4 — Carbon",
         "https://ncert.nic.in/textbook/pdf/jesc104.pdf"),
        ("NCERT Class 10 Science Ch4 — Exemplar",
         "https://ncert.nic.in/pdf/publication/exemplarproblem/classX/science/jeep104.pdf"),
        ("NCERT Class 9 History Ch1 — French Revolution",
         "https://ncert.nic.in/textbook/pdf/iess101.pdf"),
        ("NCERT Class 10 Science Ch2 — Acids Bases Salts",
         "https://ncert.nic.in/textbook/pdf/jesc102.pdf"),
        ("NCERT Class 12 Biology Ch11 — Biotechnology",
         "https://ncert.nic.in/textbook/pdf/lebo111.pdf"),
        ("NCERT Class 10 Economics Ch4 — Globalisation",
         "https://ncert.nic.in/textbook/pdf/jess104.pdf"),
        ("NCERT Class 10 Geography Ch4 — Agriculture",
         "https://ncert.nic.in/textbook/pdf/jess204.pdf"),
    ],

    # PIB is JS-rendered and Wayback unavailable.
    # Using Wikipedia (comprehensive, text-based HTML) + working gov portals.
    # Corpus is for chunking/retrieval experiments — Wikipedia is appropriate.
    "government": [
        ("Wikipedia — PM-KISAN",
         "https://en.wikipedia.org/wiki/PM-KISAN"),
        ("Wikipedia — Digital India",
         "https://en.wikipedia.org/wiki/Digital_India"),
        ("Wikipedia — PMGDISHA",
         "https://en.wikipedia.org/wiki/Pradhan_Mantri_Gram_Digital_Saksharta_Abhiyan"),
        ("Wikipedia — PM Gatishakti",
         "https://en.wikipedia.org/wiki/PM_Gati_Shakti"),
        ("Wikipedia — PMAY",
         "https://en.wikipedia.org/wiki/Pradhan_Mantri_Awaas_Yojana"),
        ("Wikipedia — National Green Hydrogen Mission",
         "https://en.wikipedia.org/wiki/National_Green_Hydrogen_Mission"),
        ("Wikipedia — PMMSY Fisheries",
         "https://en.wikipedia.org/wiki/Pradhan_Mantri_Matsya_Sampada_Yojana"),
        ("Wikipedia — e-NAM",
         "https://en.wikipedia.org/wiki/National_Agriculture_Market"),
        ("Wikipedia — Food Security India",
         "https://en.wikipedia.org/wiki/Food_security_in_India"),
        ("Wikipedia — Minimum Support Price India",
         "https://en.wikipedia.org/wiki/Minimum_support_price"),
        ("Wikipedia — Insolvency Bankruptcy Code",
         "https://en.wikipedia.org/wiki/Insolvency_and_Bankruptcy_Code,_2016"),
        ("PM-KISAN Portal",
         "https://pmkisan.gov.in/"),
        ("Digital India Portal",
         "https://www.digitalindia.gov.in/"),
    ],

    "agricultural": [
        ("ICAR-IIWBR Wheat Advisory Jan 2024",
         "https://iiwbr.org.in/wp-content/uploads/2024/01/Forth-Major-Advisory-16-30-Jan-2024.pdf"),
        ("Wikipedia — ICAR",
         "https://en.wikipedia.org/wiki/Indian_Council_of_Agricultural_Research"),
        ("Wikipedia — Krishi Vigyan Kendra",
         "https://en.wikipedia.org/wiki/Krishi_Vigyan_Kendra"),
        ("Wikipedia — Zero Budget Natural Farming",
         "https://en.wikipedia.org/wiki/Zero_budget_natural_farming"),
        ("Wikipedia — Wheat cultivation India",
         "https://en.wikipedia.org/wiki/Wheat_production_in_India"),
        ("Wikipedia — NICRA",
         "https://en.wikipedia.org/wiki/National_Innovations_in_Climate_Resilient_Agriculture"),
        ("Wikipedia — Indian Agriculture",
         "https://en.wikipedia.org/wiki/Agriculture_in_India"),
        ("Wikipedia — Kharif Crops",
         "https://en.wikipedia.org/wiki/Kharif_crop"),
        ("Wikipedia — Rabi Crops",
         "https://en.wikipedia.org/wiki/Rabi_crop"),
        ("Ministry of Agriculture",
         "https://agricoop.gov.in/en"),
        ("ICAR Main Site",
         "https://icar.org.in/"),
    ],
}


def ingest(corpus_id: str):
    print(f"\n{'='*55}")
    print(f"Ingesting: {corpus_id.upper()}")
    print(f"{'='*55}")

    parts = []
    for label, url in SOURCES[corpus_id]:
        text = fetch(url, label)
        if text.strip():
            parts.append(f"### SOURCE: {label}\n\n{text}")

    if not parts:
        print(f"  [WARNING] No text fetched for {corpus_id}!")
        return

    combined = clean("\n\n".join(parts))
    out = CORPORA_DIR / f"{corpus_id}.txt"
    out.write_text(combined, encoding="utf-8")
    print(f"\n  ✓ Saved {corpus_id}.txt — {len(combined.split()):,} words")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=None, choices=list(SOURCES.keys()))
    args = parser.parse_args()

    try:
        from bs4 import BeautifulSoup  # noqa
    except ImportError:
        print("Run: pip3 install beautifulsoup4")
        return

    corpora = [args.corpus] if args.corpus else list(SOURCES.keys())
    for cid in corpora:
        ingest(cid)

    print("\n\nAll done. data/corpora/ contents:")
    for f in sorted(CORPORA_DIR.glob("*.txt")):
        kb = f.stat().st_size / 1024
        words = len(f.read_text(encoding="utf-8").split())
        print(f"  {f.name:25s}  {kb:6.0f} KB  {words:,} words")


if __name__ == "__main__":
    main()
