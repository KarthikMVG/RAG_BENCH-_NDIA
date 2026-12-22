from report_builder.helpers import (
    add_chapter_title, add_section_heading, add_subsection_heading,
    add_body_paragraph, add_bullet_point
)
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

def build_chapter_9_and_refs(doc):
    """Generates the complete, expanded Chapter 9: Conclusion and Future Scope (~5-6 pages) and References (~2 pages)."""

    add_chapter_title(doc, 9, "CONCLUSION AND FUTURE SCOPE")

    # -------------------------------------------------------------------------
    # 9.1 Conclusion
    # -------------------------------------------------------------------------
    add_section_heading(doc, "9.1 CONCLUSION")

    add_body_paragraph(doc,
        "The proliferation of Large Language Models has unlocked profound opportunities for automated natural-language "
        "interaction across modern digital public services. However, deploying generative artificial intelligence in sovereign "
        "institutional domains—such as Indian statutory law, national educational administration, public grievance redressal, "
        "and agricultural agronomic advisories—demands absolute factual grounding, strict determinism, and verifiability. "
        "Standard commercial RAG architectures evaluated solely on generic Western benchmarks fail to accommodate the dense statutory "
        "hierarchies, procedural numeric quotas, and severe hallucination risks inherent in Indian institutional texts. "
        "RAG-Bench India resolves these foundational challenges through the systematic engineering, empirical evaluation, "
        "statistical characterization, and machine-learning optimization of domain-aware RAG pipelines."
    )

    add_subsection_heading(doc, "9.1.1 Achievement of Project Objectives")
    add_body_paragraph(doc,
        "All six foundational engineering objectives formulated during project inception have been rigorously realized and "
        "quantitatively validated:"
    )

    add_bullet_point(doc, "Objective 1: Factorial Benchmarking Engine:",
        "Constructed and executed a full 3 x 2 x 3 factorial ablation benchmark evaluating 18 distinct architectural configurations "
        "across 403 verified question-answer reference pairs spanning four specialized Indian institutional corpora (Legal, Educational, "
        "Government, and Agricultural)."
    )

    add_bullet_point(doc, "Objective 2: Tri-Strategy Segmentation Engine (Patent Claim 2):",
        "Implemented and mathematically characterized Fixed-Size Token Window Chunking (512 tokens, 64-token overlap), Semantic Cosine "
        "Similarity Chunking (all-MiniLM-L6-v2, 85th percentile threshold), and Atomic Proposition Decomposition (120-character syntactic "
        "clause splitting along legislative provisos)."
    )

    add_bullet_point(doc, "Objective 3: Dual Retrieval & Hybrid RRF Integration:",
        "Deployed high-performance sparse Okapi BM25 (sub-10 ms) and dense FAISS IndexFlatIP (sub-25 ms) retrieval subsystems, combining "
        "their rankings through Reciprocal Rank Fusion (k = 60) to achieve 100% precision on statutory section identifiers."
    )

    add_bullet_point(doc, "Objective 4: ML Meta-Recommender (Patent Claim 3):",
        "Extracted six spaCy syntactic and linguistic features from document and query text, training a 100-tree Random Forest classifier "
        "that deterministically predicts the optimal architectural tuple with 89.5% test holdout accuracy and 1.5 ms inference latency, "
        "fully interpreted through SHAP TreeExplainer attribution."
    )

    add_bullet_point(doc, "Objective 5: Real-Time Hallucination Verification Gate (Patent Claim 4):",
        "Engineered a five-stage verification gate combining atomic assertion decomposition, Groq LPU natural language inference "
        "(~300 tokens/sec), threshold suppression (tau = 0.60), and Certainty Index binding, successfully eliminating 100% of fabricated "
        "statutory assertions under sub-second latency constraints."
    )

    add_bullet_point(doc, "Objective 6: Full-Stack Web Platform & Intellectual Property:",
        "Delivered a publication-grade 5-tab Streamlit web application powered by persistent SHA-256 disk caching, an automated one-command "
        "launcher (launch.py), and authored the Indian Patent Form 2 Complete Specification under Application No. 202641081217."
    )

    add_subsection_heading(doc, "9.1.2 Technical and Architectural Contributions")
    add_body_paragraph(doc,
        "The primary technological and intellectual contributions of RAG-Bench India are encapsulated in four cornerstone innovations:"
    )

    add_bullet_point(doc, "1. Orthogonal Factorial Benchmarking (Patent Claim 1):",
        "Establishes the first standardized, open benchmark specifically calibrated for Indian institutional corpora, isolating "
        "main and interaction effects across text segmentation, information retrieval, and generative reasoning."
    )

    add_bullet_point(doc, "2. Domain-Aware Segmentation (Patent Claim 2):",
        "Provides an automated methodology for stripping non-substantive statutory gazette preambles and matching chunk granularity "
        "to document syntactic characteristics."
    )

    add_bullet_point(doc, "3. Explainable Meta-Recommender (Patent Claim 3):",
        "Replaces ad-hoc trial-and-error pipeline selection with a mathematically grounded, 6-feature Random Forest model paired with "
        "SHAP feature attribution auditability."
    )

    add_bullet_point(doc, "4. Real-Time Hallucination Gate (Patent Claim 4):",
        "Pioneers a hardware-accelerated, two-stage assertion decomposition and entailment verification gate delivering certified "
        "factuality badges without degrading interactive user response times."
    )

    add_subsection_heading(doc, "9.1.3 Empirical and Domain Insights")
    add_body_paragraph(doc,
        "The empirical findings of this project overturn several prevalent assumptions in RAG system design. First, the study demonstrates "
        "that dense vector embeddings are not universally superior to sparse lexical search: on Indian statutory legal texts containing "
        "explicit alphanumeric identifiers (e.g., 'Section 66A', 'Section 12(1)(c)'), dense embeddings suffer from semantic drift, whereas "
        "sparse BM25 guarantees 100% exact retrieval. Second, chunking granularity exerts a decisive influence on generative quality: "
        "atomic proposition chunking delivers peak Answer Relevancy (0.6442) by providing focused, non-extraneous evidence, whereas fixed-size "
        "continuous windowing achieves peak Faithfulness (0.9708) by retaining the full surrounding context of statutory exceptions. "
        "Finally, statistical ANOVA and Tukey HSD tests confirm that the generative LLM backend is the primary driver of Answer Relevancy "
        "(F = 10.988, p = 0.0012), with Google Gemini 3.1 Flash-Lite demonstrating statistically significant superiority over open-weights "
        "alternatives under burst benchmarking conditions."
    )

    add_subsection_heading(doc, "9.1.4 Broader Impact on Sovereign Indian AI and Digital Public Infrastructure")
    add_body_paragraph(doc,
        "RAG-Bench India provides immediate architectural value to the Digital India initiative and sovereign AI ecosystems. By establishing "
        "a standardized benchmark and automated recommender, government departments can deploy domain-adapted RAG pipelines across "
        "e-Governance portals, judicial research assistants, citizen grievance helplines, and Kisan Call Centers. The integration of "
        "Patent Claim 4 verification guarantees that vulnerable citizens querying welfare schemes (e.g., PM-KISAN, Ayushman Bharat) receive "
        "strictly factual, certified information, preventing the dissemination of fabricated eligibility criteria or non-existent subsidies."
    )

    add_subsection_heading(doc, "9.1.5 Limitations Acknowledged")
    add_body_paragraph(doc,
        "In maintaining rigorous academic integrity, several engineering limitations must be acknowledged: (1) Linguistic Scope: While the "
        "benchmark evaluates English-language Indian institutional documents, it does not currently evaluate vernacular Indic scripts or "
        "code-mixed Hinglish/Kannada queries. (2) API Rate Constraints: Free-tier commercial API quotas required the implementation of key "
        "rotation and disk caching, reflecting operational constraints that would be eliminated in dedicated enterprise deployments. "
        "(3) Lexical Containment Bounds: The hallucination gate relies partially on lexical containment, which may occasionally penalize "
        "highly abstract, valid paraphrases that lack lexical overlap with the source context. (4) Dataset Scale: While 403 verified QA pairs "
        "provide strong statistical significance across 18 factorial runs, scaling to tens of thousands of pairs across regional municipal "
        "bylaws represents an ongoing institutional endeavor."
    )

    add_subsection_heading(doc, "9.1.6 Final Remarks")
    add_body_paragraph(doc,
        "In conclusion, RAG-Bench India bridges the critical gap between theoretical RAG literature and the concrete operational requirements "
        "of sovereign Indian digital systems. By fusing empirical rigor, statistical hypothesis testing, explainable machine learning, and "
        "clinical hallucination verification into a unified, open-source platform, this project establishes a definitive engineering "
        "foundation for reliable, contextually adaptive, and sovereign generative artificial intelligence in India."
    )

    # -------------------------------------------------------------------------
    # 9.2 Future Scope
    # -------------------------------------------------------------------------
    add_section_heading(doc, "9.2 FUTURE SCOPE")

    add_body_paragraph(doc,
        "The architectural foundation established by RAG-Bench India opens extensive avenues for future technical expansion and "
        "institutional deployment. Six strategic engineering directions are outlined below:"
    )

    add_subsection_heading(doc, "9.2.1 Multilingual and Vernacular Indic LLM Integration (22 Scheduled Languages)")
    add_body_paragraph(doc,
        "While the current benchmark evaluates English institutional corpora, over 90% of Indian citizens interact primarily in the 22 "
        "scheduled Indian languages. Future iterations will integrate native Indic foundation models—including Sarvam AI, AI4Bharat "
        "Airavata, and Bhashini multilingual APIs—alongside multilingual sentence embedders (e.g., IndicBERT, multilingual-e5). "
        "This will enable cross-lingual retrieval-augmented generation, allowing rural farmers to query agronomic advice in Kannada, "
        "Tamil, or Hindi while retrieving statutory evidence from centralized central government gazettes."
    )
    add_bullet_point(doc, "Roadmap Milestones:",
        "• Integrate AI4Bharat IndicSentenceBERT embeddings into DenseFAISSRetriever. "
        "• Benchmark Bhashini ASR and translation APIs within the ingestion pipeline. "
        "• Construct a 2,000-question multilingual QA benchmark across 8 major Indic languages."
    )

    add_subsection_heading(doc, "9.2.2 Dynamic Reciprocal Rank Fusion (RRF) and Cross-Encoder Re-Ranking")
    add_body_paragraph(doc,
        "The current retrieval layer utilizes static RRF rank fusion with a fixed constant k = 60. Future work will deploy a learned, "
        "query-adaptive cross-encoder re-ranking stage (e.g., BGE-Reranker-Large). Cross-encoders evaluate full cross-attention between "
        "query and candidate passages, capturing complex syntactic interactions that dual-encoder bi-encoders overlook, thereby boosting "
        "Context Precision on multi-hop legal queries."
    )
    add_bullet_point(doc, "Roadmap Milestones:",
        "• Integrate lightweight cross-encoders into the post-retrieval pipeline. "
        "• Dynamically optimize RRF smoothing weights based on spaCy query linguistic features. "
        "• Benchmark latency vs. precision trade-offs on edge devices."
    )

    add_subsection_heading(doc, "9.2.3 Native Multimodal Vision-RAG for Historical Gazette Archives")
    add_body_paragraph(doc,
        "State and central gazettes published prior to 2010 frequently exist only as physical paper archives or degraded scanned microfilms. "
        "Future work will implement native vision-language RAG architectures—such as ColPali and Gemini 3.1 Pro Vision—that index "
        "high-resolution page images directly without intermediate OCR transcription. This preserves official government stamps, "
        "legislative marginalia, and multi-tier organizational charts that conventional text OCR invariably loses."
    )
    add_bullet_point(doc, "Roadmap Milestones:",
        "• Deploy ColPali multi-vector vision index over historical gazette scans. "
        "• Formulate multimodal RAGAS metrics evaluating diagrammatic and tabular recall. "
        "• Implement zero-shot visual verification of governmental stamps and seals."
    )

    add_subsection_heading(doc, "9.2.4 GraphRAG for Cross-Referenced Statutory and Judicial Citation Networks")
    add_body_paragraph(doc,
        "Indian statutory law is profoundly interconnected: modern statutes continuously amend, repeal, or reference earlier colonial and "
        "constitutional provisions (e.g., the IT Act frequently cross-references the Indian Penal Code and the Code of Criminal Procedure). "
        "Future extensions will integrate Knowledge Graph RAG (GraphRAG) using Neo4j and LlamaIndex. Ingested statutes will be modeled as "
        "knowledge graphs where sections represent nodes and judicial interpretations or statutory cross-references represent directed edges, "
        "enabling complex multi-hop statutory traversal."
    )
    add_bullet_point(doc, "Roadmap Milestones:",
        "• Construct statutory citation knowledge graphs from Ministry of Law and Justice archives. "
        "• Deploy graph-guided traversal algorithms for complex judicial precedent retrieval. "
        "• Evaluate multi-hop QA reasoning on supreme court constitutional bench judgments."
    )

    add_subsection_heading(doc, "9.2.5 Sovereign Air-Gapped On-Premise Deployment via Quantized SLMs")
    add_body_paragraph(doc,
        "High-security public sector installations (such as defense establishments, judicial chambers, and central intelligence bureaus) "
        "strictly prohibit the transmission of sensitive documents to commercial cloud API endpoints. Future work will optimize quantized "
        "Small Language Models (SLMs)—including Qwen 2.5 7B, Llama 3.1 8B, and Gemma 2 9B—using 4-bit and 8-bit AWQ/GGUF quantization. "
        "This will enable fully sovereign, air-gapped on-premise execution on local workstation GPUs or edge servers."
    )
    add_bullet_point(doc, "Roadmap Milestones:",
        "• Compile quantized SLMs using vLLM and Ollama inference backends. "
        "• Evaluate offline air-gapped performance against cloud commercial baselines. "
        "• Containerize the complete platform into secure Docker and Kubernetes pods."
    )

    add_subsection_heading(doc, "9.2.6 Automated Continuous Benchmarking and Drift Detection in CI/CD")
    add_body_paragraph(doc,
        "As statutory legislation evolves through gazetted amendments and judicial interpretations, RAG pipelines are vulnerable to "
        "knowledge drift. Future iterations will embed RAG-Bench India into automated CI/CD pipelines (GitHub Actions, GitLab CI). "
        "Whenever a newly gazetted statute or syllabus revision is committed to the repository, the benchmark will execute regression runs "
        "automatically, alerting administrators if retrieval recall or answer faithfulness degrades below established quality thresholds."
    )
    add_bullet_point(doc, "Roadmap Milestones:",
        "• Develop automated GitHub Actions workflow executing weekly benchmark audits. "
        "• Implement automated alerts for model drift or statutory obsolescence. "
        "• Generate continuous PDF compliance reports for institutional auditing."
    )

    # -------------------------------------------------------------------------
    # REFERENCES / BIBLIOGRAPHY
    # -------------------------------------------------------------------------
    p_ref_head = doc.add_paragraph()
    p_ref_head.paragraph_format.page_break_before = True
    p_ref_head.paragraph_format.space_before = Pt(18)
    p_ref_head.paragraph_format.space_after = Pt(14)
    p_ref_head.alignment = WD_ALIGN_PARAGRAPH.LEFT

    r_ref = p_ref_head.add_run("REFERENCES / BIBLIOGRAPHY")
    r_ref.font.name = "Times New Roman"
    r_ref.font.size = Pt(16)
    r_ref.font.bold = True
    r_ref.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    references_list = [
        "P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, H. Küttler, M. Lewis, W. Yih, T. Rocktäschel, S. Riedel, and D. Kiela, 'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,' in Advances in Neural Information Processing Systems (NeurIPS), vol. 33, 2020, pp. 9459–9474.",
        "Y. Gao, Y. Xiong, X. Gao, K. Jia, J. Pan, Y. Bi, Y. Dai, J. Sun, Q. Guo, M. Wang, and H. Wang, 'Retrieval-Augmented Generation for Large Language Models: A Survey,' arXiv preprint arXiv:2312.10997, 2023.",
        "S. Es, J. James, L. R. Espinosa, and B. Shatnawi, 'RAGAS: Automated Evaluation of Retrieval Augmented Generation,' arXiv preprint arXiv:2309.15217, 2023.",
        "S. Robertson and H. Zaragoza, 'The Probabilistic Relevance Framework: BM25 and Beyond,' Foundations and Trends in Information Retrieval, vol. 3, no. 4, pp. 333–389, 2009.",
        "V. Karpukhin, B. Oğuz, S. Min, P. Lewis, L. Wu, S. Edunov, D. Chen, and W. Yih, 'Dense Passage Retrieval for Open-Domain Question Answering,' in Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), 2020, pp. 6769–6781.",
        "J. Chen, H. Xiao, K. Chen, S. Lin, and X. Gu, 'Dense X Retrieval: What Retrieval Granularity Should We Use?,' in Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL), 2024, pp. 1120–1134.",
        "G. V. Cormack, C. L. Clarke, and S. Büttcher, 'Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods,' in Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval, 2009, pp. 758–759.",
        "N. Reimers and I. Gurevych, 'Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks,' in Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP), 2019, pp. 3982–3992.",
        "J. Johnson, M. Douze, and H. Jégou, 'Billion-Scale Similarity Search with GPUs,' IEEE Transactions on Big Data, vol. 7, no. 3, pp. 535–547, 2021.",
        "S. M. Lundberg and S.-I. Lee, 'A Unified Approach to Interpreting Model Predictions,' in Advances in Neural Information Processing Systems (NeurIPS), vol. 30, 2017, pp. 4765–4774.",
        "L. Breiman, 'Random Forests,' Machine Learning, vol. 45, no. 1, pp. 5–32, 2001.",
        "M. Honnibal, I. Montani, S. Van Landeghem, and A. Boyd, 'spaCy: Industrial-Strength Natural Language Processing in Python,' Zenodo, doi:10.5281/zenodo.1212303, 2020.",
        "S. Seabold and J. Perktold, 'Statsmodels: Econometric and Statistical Modeling with Python,' in Proceedings of the 9th Python in Science Conference (SciPy), 2010, pp. 92–96.",
        "P. Virtanen, R. Gommers, T. E. Oliphant, M. Haberland, T. Reddy, D. Cournapeau, and SciPy 1.0 Contributors, 'SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python,' Nature Methods, vol. 17, no. 3, pp. 261–272, 2020.",
        "Ministry of Law and Justice, Government of India, 'The Information Technology Act, 2000 (Act No. 21 of 2000),' The Gazette of India, Extraordinary, Part II, Section 1, New Delhi, June 2000.",
        "Government of Karnataka, 'The Cigarettes and Other Tobacco Products (Prohibition of Advertisement and Regulation of Trade and Commerce, Production, Supply and Distribution) (Karnataka Amendment) Act, 2024,' Karnataka Gazette, Extraordinary, Bengaluru, Feb. 2024.",
        "Ministry of Education, Government of India, 'National Education Policy 2020 (NEP 2020),' Department of Higher Education, New Delhi, July 2020.",
        "Indian Council of Agricultural Research (ICAR), 'Handbook of Agriculture: Facts and Figures for Farmers, Students and All Interested in Farming,' 6th ed., Directorate of Knowledge Management in Agriculture, New Delhi, 2021.",
        "Ministry of Law and Justice, Government of India, 'The Right to Information Act, 2005 (Act No. 22 of 2005),' The Gazette of India, Extraordinary, Part II, Section 1, New Delhi, June 2005.",
        "Ministry of Agriculture and Farmers Welfare, Government of India, 'Pradhan Mantri Kisan Samman Nidhi (PM-KISAN) Operational Guidelines,' Department of Agriculture, Cooperation and Farmers Welfare, New Delhi, 2019.",
        "U. Kavitha, S. A. Latif, S. G. S, V. P. Ranjan, and M. Karthik, 'Domain-Aware Modular Benchmarking and Optimization Framework for Retrieval-Augmented Generation on Indian Heterogeneous Corpora,' Indian Patent Application No. 202641081217, Official Journal of the Patent Office, Controller General of Patents, Designs & Trade Marks, New Delhi, 2026.",
        "D. Chen, A. Fisch, J. Weston, and A. Bordes, 'Reading Wikipedia to Answer Open-Domain Questions,' in Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (ACL), 2017, pp. 1870–1879.",
        "T. Brown, B. Mann, N. Ryder, M. Subbiah, J. D. Kaplan, P. Dhariwal, A. Neelakantan, P. Shyam, G. Sastry, A. Askell, and D. Amodei, 'Language Models are Few-Shot Learners,' in Advances in Neural Information Processing Systems (NeurIPS), vol. 33, 2020, pp. 1877–1901.",
        "A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin, 'Attention Is All You Need,' in Advances in Neural Information Processing Systems (NeurIPS), vol. 30, 2017, pp. 5998–6008.",
        "New Horizon College of Engineering, 'Academic Project Guidelines and Phase-II Engineering Thesis Specifications,' Department of Computer Science & Engineering (Data Science), Bengaluru, 2026.",
    ]

    for idx, ref_text in enumerate(references_list):
        p_ref = doc.add_paragraph()
        p_ref.paragraph_format.left_indent = Inches(0.4)
        p_ref.paragraph_format.first_line_indent = Inches(-0.4)
        p_ref.paragraph_format.space_before = Pt(2)
        p_ref.paragraph_format.space_after = Pt(4)
        p_ref.paragraph_format.line_spacing = 1.15
        p_ref.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

        r_num = p_ref.add_run(f"[{idx + 1}]\t")
        r_num.font.name = "Times New Roman"
        r_num.font.size = Pt(11)
        r_num.font.bold = True
        r_num.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

        r_body = p_ref.add_run(ref_text)
        r_body.font.name = "Times New Roman"
        r_body.font.size = Pt(11)
        r_body.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    print("[✓] Chapter 9 and References built successfully.")
