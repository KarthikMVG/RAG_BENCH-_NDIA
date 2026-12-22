#!/usr/bin/env python3
"""
build_complete_nhce_report.py
-----------------------------
Master build orchestrator for New Horizon College of Engineering (NHCE) Phase-II Major Project Report:
"RAG-Bench India: RAG Evaluation on Indian Corpora"

Safety and Integrity Enforcement:
1. Leaves `ragbench1.docx` completely untouched.
2. Preserves all front matter, NHCE logos, certificates, margins, headers, footers, and embedded figures in Ch 1-5.
3. Replaces leftover 'Namma Medic' front matter tables (TOC, LOF, LOT) with complete RAG-Bench India entries.
4. Trims old Chapter 6 to Bibliography and generates a publication-grade, 25-28 page expansion across
   Chapters 6, 7, 8, 9, and References [1] to [25].
5. Embeds high-DPI figures and formatted code blocks with line numbers.
6. Outputs `RAG_Bench_India_Final_NHCE_Report.docx`.
"""

import sys
import os
import shutil
from pathlib import Path
import docx

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from report_builder.front_matter import update_front_matter
from report_builder.chapter6 import build_chapter_6
from report_builder.chapter7 import build_chapter_7
from report_builder.chapter8 import build_chapter_8
from report_builder.chapter9 import build_chapter_9_and_refs

INPUT_FILE = PROJECT_ROOT / "ragbench1.docx"
OUTPUT_FILE = PROJECT_ROOT / "RAG_Bench_India_Final_NHCE_Report.docx"

def trim_old_chapters_after_chapter_5(doc):
    """
    Finds the start of CHAPTER 6 and removes all elements up to the final sectPr,
    leaving Chapters 1 to 5 completely intact.
    """
    body = doc._body._element
    ch6_idx = None

    for idx, child in enumerate(body):
        if child.tag.endswith('p'):
            txt = ''.join(r.text for r in child.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t')).strip()
            if 'CHAPTER 6' in txt:
                ch6_idx = idx
                break

    if ch6_idx is None:
        raise RuntimeError("Could not locate 'CHAPTER 6' in the document body!")

    print(f"[*] Found start of CHAPTER 6 at body child index {ch6_idx}.")
    print(f"[*] Preserving body elements 0 to {ch6_idx - 1} (Chapters 1 to 5 & Front Matter)...")

    # Remove elements from ch6_idx up to len(body) - 1, keeping body[-1] (the final sectPr)
    removed_count = 0
    while len(body) > ch6_idx + 1:
        body.remove(body[ch6_idx])
        removed_count += 1

    print(f"[✓] Removed {removed_count} old/stub elements. Preserved final sectPr: {body[-1].tag}")

def main():
    print("=" * 80)
    print("RAG-BENCH INDIA: NHCE PHASE-II FINAL MAJOR PROJECT REPORT BUILDER")
    print("=" * 80)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found at {INPUT_FILE}")

    print(f"[*] Loading input template: {INPUT_FILE} ({INPUT_FILE.stat().st_size / (1024*1024):.2f} MB)...")
    doc = docx.Document(str(INPUT_FILE))

    # 1. Update Front Matter (TOC, LOF, LOT, clean Namma Medic)
    print("\n[Step 1/6] Cleansing and updating Front Matter (TOC, LOF, LOT)...")
    update_front_matter(doc)

    # 2. Trim old Chapters 6 to 9 and Bibliography
    print("\n[Step 2/6] Trimming old Chapters 6 through 9 up to final sectPr...")
    trim_old_chapters_after_chapter_5(doc)

    # 3. Generate Chapter 6: Implementation
    print("\n[Step 3/6] Generating Chapter 6: Implementation (Engineering Walkthrough, Listings 6.1-6.6, Fig 6.1, Tables 6.1-6.2)...")
    build_chapter_6(doc)

    # 4. Generate Chapter 7: Testing
    print("\n[Step 4/6] Generating Chapter 7: Testing (Unit Suites 7.1-7.4, Integration 7.5, Figs 7.1-7.2, Tables 7.1-7.3)...")
    build_chapter_7(doc)

    # 5. Generate Chapter 8: Results and Snapshots
    print("\n[Step 5/6] Generating Chapter 8: Results and Snapshots (Eqs 8.1-8.6, Tables 8.1-8.7, Figs 8.1-8.5)...")
    build_chapter_8(doc)

    # 6. Generate Chapter 9 & Bibliography
    print("\n[Step 6/6] Generating Chapter 9: Conclusion & Future Scope (9.1.1-9.1.6, 9.2.1-9.2.6) & References [1]-[25]...")
    build_chapter_9_and_refs(doc)

    # Save output document
    print(f"\n[*] Serializing final report to {OUTPUT_FILE}...")
    doc.save(str(OUTPUT_FILE))

    out_size_mb = OUTPUT_FILE.stat().st_size / (1024 * 1024)
    print(f"\n[✓] SUCCESS: Report successfully generated at {OUTPUT_FILE}")
    print(f"    Output File Size: {out_size_mb:.2f} MB")

    # Verification inspection
    verify_doc = docx.Document(str(OUTPUT_FILE))
    print(f"    Total Paragraphs: {len(verify_doc.paragraphs)}")
    print(f"    Total Tables:     {len(verify_doc.tables)}")
    print(f"    Total Sections:   {len(verify_doc.sections)}")
    print("=" * 80)

if __name__ == "__main__":
    main()
