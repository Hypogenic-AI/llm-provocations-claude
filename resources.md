# Resources Catalog

## Summary

This document catalogs all resources gathered for the LLM Provocations research project — building an LLM agent that can identify and empirically demonstrate overclaims in academic papers.

**Total papers downloaded**: 28
**Total datasets downloaded**: 2 (SciFact, SPOT) + 2 in code repos (CLAIMCHECK, FLAWS)
**Total repositories cloned**: 4

---

## Papers

| # | Title | Year | File | Key Info |
|---|-------|------|------|----------|
| 1 | RIGOURATE: Quantifying Scientific Exaggeration | 2026 | 2601.04350_RIGOURATE.pdf | **Most relevant** — overclaim scoring with evidence retrieval, 10K claims |
| 2 | CLAIMCHECK: How Grounded are LLM Critiques? | 2025 | 2503.21717_CLAIMCHECK.pdf | LLM critique grounding benchmark, 168 weaknesses |
| 3 | FLAWS: Error Identification Benchmark | 2025 | 2511.21843_FLAWS.pdf | 713 paper-error pairs, GPT-5 best at 39% |
| 4 | SPOT: Automated Verification Benchmark | 2025 | 2505.11855_SPOT_Benchmark.pdf | 91 real verified errors, o3 best at 21% recall |
| 5 | SciFact: Fact or Fiction | 2020 | 2004.14974_SciFact_Wadden2020.pdf | Foundational: 1.4K claims, 5.2K abstracts |
| 6 | Can LLMs Identify Critical Limitations? | 2025 | 2507.02694_Can_LLMs_Critical_Limitations.pdf | LimitGen benchmark for limitation identification |
| 7 | PaperAudit-Bench | 2026 | 2601.19916_PaperAudit_Bench.pdf | Error detection benchmark |
| 8 | ReviewerGPT | 2023 | 2306.00622_ReviewerGPT.pdf | Early LLM review exploration |
| 9 | LLMs Assist Critique Meta-Reviewing | 2024 | 2406.16253_LLMs_Assist_Critique_MetaReview.pdf | LLM peer review assistance |
| 10 | DeepReview | 2025 | 2503.08569_DeepReview.pdf | Deep thinking for LLM reviews |
| 11 | Reviewing Critical Problems with Reasoning LLMs | 2025 | 2505.23824_Reviewing_Critical_Problems_LLM.pdf | Reasoning LLMs for review |
| 12 | ReviewEval | 2025 | 2502.11736_ReviewEval.pdf | AI review evaluation framework |
| 13 | AAAR-1.0 | 2024 | 2410.22394_AAAR_1_0.pdf | AI research assistance benchmark |
| 14 | Automatic Reviewers Fail | 2025 | 2508.21422v2_Automatic_Reviewers_Fail.pdf | Faulty reasoning detection failure |
| 15 | Automated Peer Review LLMs | 2024 | 2405.02130_Automated_Peer_Review_LLMs.pdf | LLM peer review |
| 16 | Claim Verification Survey | 2024 | 2408.14317_Claim_Verification_Survey.pdf | Comprehensive survey |
| 17 | Gen LLM Fact-Checking Survey | 2024 | 2407.02351_GenLLM_FactChecking_Survey.pdf | Fact-checking survey |
| 18 | Scientific Fact-Checking Survey | 2023 | 2305.16859_SciFact_Survey_Vladika2023.pdf | Resources/approaches survey |
| 19 | Explainable Claim Verification | 2023 | 2310.12216_Explainable_Claim_Verification.pdf | Knowledge-grounded reasoning |
| 20 | Open-Domain Scientific Claim Verification | 2024 | 2401.05453_SciFact_Open_Vladika2024.pdf | Comparing knowledge sources |
| 21 | ClaimGen (Zero-Shot Scientific Fact Checking) | 2022 | 2205.12008_ClaimGen_Wright2022.pdf | Claim generation for verification |
| 22 | OpenFactCheck | 2024 | 2405.05583_OpenFactCheck.pdf | Factuality evaluation framework |
| 23 | SelfCheckGPT | 2023 | 2303.08896_SelfCheckGPT.pdf | Zero-resource hallucination detection |
| 24 | Valsci | 2025 | 2502.18557_Valsci.pdf | Self-hostable claim verification |
| 25 | FactLens | 2024 | 2411.01930_FactLens.pdf | Fine-grained fact verification |
| 26 | Grounding Fallacies in Evidence | 2024 | 2408.12812_Grounding_Fallacies.pdf | Fallacy grounding in scientific pubs |
| 27 | SciClaimHunt | 2025 | 2502.10003_SciClaimHunt.pdf | Large evidence-based claim verification |

See [papers/README.md](papers/README.md) for detailed descriptions.

---

## Datasets

| Name | Source | Size | Task | Location |
|------|--------|------|------|----------|
| SciFact | Allen AI | 1.4K claims, 5.2K abstracts | Claim verification | datasets/scifact/ |
| SPOT | HuggingFace | 91 errors, 83 papers | Error verification | datasets/spot/ |
| CLAIMCHECK | GitHub | 168 weaknesses, 41 papers | Critique grounding | code/claimcheck/data/ |
| FLAWS | GitHub | 713 paper-error pairs | Error identification | code/flaws/ |

See [datasets/README.md](datasets/README.md) for download instructions and data format details.

---

## Code Repositories

| Name | URL | Purpose | Location |
|------|-----|---------|----------|
| SciFact | github.com/allenai/scifact | Claim verification baseline (VERISCI) | code/scifact/ |
| CLAIMCHECK | github.com/JHU-CLSP/CLAIMCHECK | Critique grounding benchmark + data | code/claimcheck/ |
| FLAWS | github.com/xasayi/FLAWS | Error identification benchmark | code/flaws/ |
| Exaggeration Detection | github.com/copenlu/scientific-exaggeration-detection | Press release exaggeration detection | code/scientific-exaggeration-detection/ |

See [code/README.md](code/README.md) for detailed descriptions.

---

## Resource Gathering Notes

### Search Strategy
1. **Paper-finder** (diligent mode) with queries: "LLM automated claim verification overclaims academic papers", "fact checking scientific claims NLP", "LLM automated peer review scientific paper critique weaknesses"
2. **Semantic Scholar API** for resolving paper metadata and arXiv IDs
3. **Web search** for confirming arXiv IDs of recent papers
4. Total papers found across searches: ~160 (deduplicated), 28 downloaded based on relevance

### Selection Criteria
- **Relevance score >= 1** from paper-finder
- **Priority given to**: overclaim/overstatement detection, scientific claim verification, LLM peer review, error detection in papers
- **Recency**: 2023-2026 preferred for state-of-the-art methods
- **Code/data availability**: Strong preference for papers with released resources

### Challenges Encountered
- RIGOURATE code/data not yet publicly released (paper from Jan 2026)
- Some arXiv IDs initially resolved incorrectly via Semantic Scholar (RIGOURATE, FLAWS, Can LLMs); corrected via direct arXiv search
- Semantic Scholar API rate limiting required retry logic
- SciFact HuggingFace loading deprecated; used direct S3 download instead

### Gaps and Workarounds
- **RIGOURATE dataset unavailable**: The most directly relevant dataset (10K+ overclaim annotations) is not yet released. We use SciFact and SPOT as alternatives and monitor for release.
- **LimitGen (Can LLMs Critical Limitations)**: Paper downloaded but dataset availability TBD
- **No existing "overclaim demonstration" system**: Our hypothesis proposes a novel capability not yet attempted in literature

---

## Recommendations for Experiment Design

### 1. Primary Dataset(s)
- **SciFact** for training/evaluating claim-evidence matching capability
- **SPOT metadata** for evaluating error detection on real verified errors
- **CLAIMCHECK data** for evaluating critique grounding quality
- **Custom dataset**: Consider creating a small annotated dataset of overclaims from recent ML papers (following RIGOURATE's methodology)

### 2. Baseline Methods
- **Zero-shot LLM prompting**: Have GPT-4o/Claude/o1 directly identify overclaims in paper abstracts given full paper text
- **RIGOURATE-style pipeline**: Evidence retrieval + overstatement scoring (can be implemented without their dataset)
- **VERISCI adaptation**: Adapt SciFact pipeline for intra-paper claim-evidence verification

### 3. Evaluation Metrics
- **Overclaim identification**: Precision, Recall, F1, pass@K
- **Evidence grounding quality**: MAP, Recall@K for retrieved supporting evidence
- **Overstatement severity**: CCC if using continuous scoring
- **Human evaluation**: Expert assessment of identified overclaims (essential for novel task)

### 4. Code to Adapt/Reuse
- **code/scifact/verisci/**: Claim verification pipeline (retrieval + classification)
- **code/flaws/src/**: Error identification and evaluation methodology
- **code/claimcheck/**: Data annotation format and critique evaluation
- **code/scientific-exaggeration-detection/**: Exaggeration classification approach

### 5. Experimental Approach Recommendation

**Phase 1: Overclaim Identification**
- Select 20-50 recent ML papers from arXiv
- Use LLM to extract claims from abstract/introduction
- Use LLM to retrieve supporting evidence from methods/results sections
- Score each claim for overstatement (evidence alignment)
- Human evaluation of identified overclaims

**Phase 2: Overclaim Demonstration (Novel)**
- For top-K identified overclaims, attempt to demonstrate the gap:
  - Re-run simplified versions of claimed experiments
  - Apply statistical tests to reported results
  - Check if claimed improvements hold under different conditions
  - Compare with simpler baselines not tested in the paper
- This phase is the novel contribution — providing empirical evidence that a claim is overstated

**Phase 3: Evaluation**
- Compare LLM-identified overclaims against expert assessment
- Measure whether "demonstrations" effectively reveal overclaims
- Compare cost/effort vs. full replication studies
