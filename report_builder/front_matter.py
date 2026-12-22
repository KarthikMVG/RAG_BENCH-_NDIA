import docx
from docx.shared import Pt, Inches, RGBColor
from report_builder.helpers import set_cell_background, set_cell_margins

def update_front_matter(doc):
    """
    Cleans up the front matter in ragbench1.docx by populating Table of Contents,
    List of Figures, and List of Tables with complete RAG-Bench India entries,
    and removing all leftover 'Namma Medic' placeholders while preserving sectPr.
    """
    body = doc._body._element

    # 1. Update Table 0 (TOC Part 1: Ch 1-4)
    t0 = doc.tables[0]
    for tr in list(t0._tbl.xpath('./w:tr')):
        t0._tbl.remove(tr)

    toc_part1 = [
        ("CHAPTER 1", "INTRODUCTION", "1", True),
        ("1.1", "Domain Introduction", "1", False),
        ("1.2", "Problem Definition", "2", False),
        ("1.3", "Objectives", "4", False),
        ("CHAPTER 2", "LITERATURE SURVEY", "7", True),
        ("2.1", "Evolution of RAG Architectures", "7", False),
        ("2.2", "Text Segmentation & Chunking Methodologies", "10", False),
        ("2.3", "Information Retrieval: Lexical vs. Dense Vector", "13", False),
        ("2.4", "Empirical Review of Cornerstone Research Papers", "17", False),
        ("CHAPTER 3", "ANALYSIS OF REVIEWED PAPERS", "22", True),
        ("3.1", "Comparative Analysis of Reviewed Works", "22", False),
        ("3.2", "Technical Gap Identification & Proposed Innovations", "25", False),
        ("CHAPTER 4", "REQUIREMENT ANALYSIS", "29", True),
        ("4.1", "Functional Requirements", "29", False),
        ("4.2", "Non-Functional Requirements", "39", False),
        ("4.3", "Domain & UI Requirements", "48", False),
        ("4.4", "Hardware & Software Requirements", "50", False),
    ]

    col_widths = [Inches(1.25), Inches(3.8), Inches(0.8)]
    for num, title, page, is_major in toc_part1:
        row = t0.add_row()
        for i, val in enumerate([num, title, page]):
            cell = row.cells[i]
            cell.width = col_widths[i]
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2 if not is_major else 4)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15
            run = p.add_run(val)
            run.font.name = "Times New Roman"
            run.font.size = Pt(11 if is_major else 10.5)
            run.font.bold = is_major
            if is_major:
                run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    # 2. Update Table 3 (TOC Part 2: Ch 5-9 & Refs)
    t3 = doc.tables[3]
    for tr in list(t3._tbl.xpath('./w:tr')):
        t3._tbl.remove(tr)

    toc_part2 = [
        ("CHAPTER 5", "SYSTEM DESIGN", "53", True),
        ("5.1", "Architectural Design Goals", "53", False),
        ("5.2", "Overall System Architecture", "54", False),
        ("5.3", "Data Flow and Pipeline Modeling", "57", False),
        ("5.4", "Sequence Modeling & Runtime Gating", "59", False),
        ("5.5", "Syntactic Profiling & Recommender Architecture", "61", False),
        ("5.6", "Patent Form 2 Specification Alignment", "63", False),
        ("CHAPTER 6", "IMPLEMENTATION", "65", True),
        ("6.1", "Corpus Ingestion & Multi-Strategy Chunking", "65", False),
        ("6.2", "Dual Retrieval & Hybrid RRF Implementation", "68", False),
        ("6.3", "Multi-LLM Gateway & Persistent Caching", "70", False),
        ("6.4", "Patent Claim 4 Hallucination Verification Gate", "72", False),
        ("6.5", "Patent Claim 3 ML Configuration Recommender", "74", False),
        ("6.6", "Implementation Challenges and Mitigations", "76", False),
        ("6.7", "Technology Stack Summary", "78", False),
        ("CHAPTER 7", "TESTING", "79", True),
        ("7.1", "Unit Testing Framework & Code Coverage", "79", False),
        ("7.2", "Integration Testing & Multi-Mode Verification", "82", False),
        ("7.3", "Performance, Determinism & Security Testing", "85", False),
        ("7.4", "Testing Summary", "86", False),
        ("CHAPTER 8", "RESULTS AND SNAPSHOTS", "87", True),
        ("8.1", "Empirical Benchmark Evaluation (18 Configs)", "87", False),
        ("8.2", "Statistical Factorial Analysis (ANOVA & Tukey)", "90", False),
        ("8.3", "Machine Learning Recommender & SHAP Metrics", "92", False),
        ("8.4", "Application Snapshots & Interface Walkthrough", "93", False),
        ("CHAPTER 9", "CONCLUSION AND FUTURE SCOPE", "97", True),
        ("9.1", "Conclusion", "97", False),
        ("9.2", "Future Scope", "101", False),
        ("", "REFERENCES / BIBLIOGRAPHY", "103 - 105", True),
    ]
    for num, title, page, is_major in toc_part2:
        row = t3.add_row()
        for i, val in enumerate([num, title, page]):
            cell = row.cells[i]
            cell.width = col_widths[i]
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2 if not is_major else 4)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15
            run = p.add_run(val)
            run.font.name = "Times New Roman"
            run.font.size = Pt(11 if is_major else 10.5)
            run.font.bold = is_major
            if is_major:
                run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    # 3. Update Table 4 (List of Figures)
    t4 = doc.tables[4]
    for tr in list(t4._tbl.xpath('./w:tr')):
        t4._tbl.remove(tr)

    figures_list = [
        ("F No.", "Figure Description", "PAGE NO.", True),
        ("Fig 2.1", "Three-Stage Modular Architecture of Retrieval-Augmented Generation", "10", False),
        ("Fig 3.1", "Architectural Innovation & Patent Formulation Flowchart (Claims 1–4)", "24", False),
        ("Fig 5.1", "Overall Three-Tier System Architecture of RAG-Bench India", "54", False),
        ("Fig 5.2", "Level-0 Context Data Flow Diagram (DFD)", "57", False),
        ("Fig 5.3", "Level-1 Detailed Pipeline Data Flow Diagram", "58", False),
        ("Fig 5.4", "Live Interactive RAG & Claim 4 Verification Sequence Diagram", "60", False),
        ("Fig 5.5", "Syntactic Feature Profiling & Random Forest Architecture (Claim 3)", "62", False),
        ("Fig 5.6", "Indian Patent Application Form 2 Specification Header (202641081217)", "64", False),
        ("Fig 6.1", "Class Implementation Structure of Retrieval & Chunking Subsystems", "68", False),
        ("Fig 7.1", "Subsystem Unit Test Code Coverage Breakdown Across Modules", "81", False),
        ("Fig 7.2", "End-to-End Multi-Mode Integration Testing Framework Workflow", "83", False),
        ("Fig 8.1", "Streamlit Dashboard: Factorial Leaderboard Grouped Bar Chart", "88", False),
        ("Fig 8.2", "Cross-Factor Interaction Heatmap of Answer Relevancy across Backends", "91", False),
        ("Fig 8.3", "Live Interactive RAG Interface with Patent Claim 4 Verification Badges", "94", False),
        ("Fig 8.4", "Random Forest Configuration Recommender: Mean Absolute SHAP Values", "95", False),
        ("Fig 8.5", "Form 2 Complete Specification Architecture & Patent Workflow View", "96", False),
    ]
    f_widths = [Inches(1.0), Inches(4.2), Inches(0.8)]
    for fno, fdesc, fpage, is_head in figures_list:
        row = t4.add_row()
        for i, val in enumerate([fno, fdesc, fpage]):
            cell = row.cells[i]
            cell.width = f_widths[i]
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2 if not is_head else 4)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15
            run = p.add_run(val)
            run.font.name = "Times New Roman"
            run.font.size = Pt(10.5 if not is_head else 11)
            run.font.bold = is_head

    # 4. Update Table 6 (List of Tables)
    t6 = doc.tables[6]
    for tr in list(t6._tbl.xpath('./w:tr')):
        t6._tbl.remove(tr)

    tables_list = [
        ("T No.", "Table Description", "PAGE NO.", True),
        ("Table 2.1", "Architectural Evolution of Retrieval-Augmented Generation Frameworks", "8", False),
        ("Table 2.2", "Comparative Characteristics of Text Segmentation Methodologies", "11", False),
        ("Table 2.3", "Technical Comparison: Sparse BM25 vs. Dense FAISS Retrieval", "14", False),
        ("Table 2.4", "Comprehensive Literature Survey Matrix of Cornerstone Papers", "18", False),
        ("Table 3.1", "Comparative Analysis of Reviewed Research Papers", "23", False),
        ("Table 3.2", "Gap Identification and Proposed Architectural Improvements Matrix", "26", False),
        ("Table 4.1", "Functional Requirements Summary Specification Matrix", "30", False),
        ("Table 4.2", "Non-Functional Requirements Summary Specification Matrix", "40", False),
        ("Table 4.3", "Software and Framework Requirements Specification", "49", False),
        ("Table 4.4", "Hardware Requirements Specification", "51", False),
        ("Table 6.1", "Implementation Engineering Challenges and Mitigations", "76", False),
        ("Table 6.2", "Core Technology Stack Breakdown Across Architecture Layers", "78", False),
        ("Table 7.1", "Module Unit Test Cases and Code Coverage Metrics", "80", False),
        ("Table 7.2", "Integration Test Scenarios Matrix (INT-001 to INT-010)", "83", False),
        ("Table 7.3", "Empirical Live Integration Audit Log (test_live_rag.py Modes 1 to 5)", "84", False),
        ("Table 8.1", "Complete Empirical Evaluation Leaderboard Across 18 Configurations", "88", False),
        ("Table 8.2", "Domain-Wise RAG Performance Across Legal, Educational, Govt, Agri", "89", False),
        ("Table 8.3", "Summary Performance Grouped by Architectural Factor Axis", "90", False),
        ("Table 8.4", "Two-Way Factorial ANOVA Results Across Evaluation Metrics", "90", False),
        ("Table 8.5", "Tukey HSD Post-Hoc Multiple Comparisons for Answer Relevancy", "91", False),
        ("Table 8.6", "Recommender Model Classification Performance Metrics", "92", False),
        ("Table 8.7", "spaCy Linguistic Feature Importance & SHAP Attribution Ranking", "93", False),
    ]
    t_widths = [Inches(1.2), Inches(4.0), Inches(0.8)]
    for tno, tdesc, tpage, is_head in tables_list:
        row = t6.add_row()
        for i, val in enumerate([tno, tdesc, tpage]):
            cell = row.cells[i]
            cell.width = t_widths[i]
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2 if not is_head else 4)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15
            run = p.add_run(val)
            run.font.name = "Times New Roman"
            run.font.size = Pt(10.5 if not is_head else 11)
            run.font.bold = is_head

    # 5. Clear all leftover Namma Medic text paragraphs between P58 and P90 that don't have sectPr
    for p in doc.paragraphs[58:90]:
        if p._element.find('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}sectPr') is None:
            p.text = ""
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)

    # 6. Remove unused Namma Medic tables (Table 1, Table 2, Table 5)
    t1 = doc.tables[1]
    t2 = doc.tables[2]
    t5 = doc.tables[5]
    for tbl in [t1, t2, t5]:
        tbl._tbl.getparent().remove(tbl._tbl)

    print("[✓] Front matter successfully updated: TOC, LOF, and LOT cleansed of Namma Medic.")
