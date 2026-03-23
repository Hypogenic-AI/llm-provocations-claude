# Research Plan: LLM Overclaim Detection Agent

## Motivation & Novelty Assessment

### Why This Research Matters
Academic papers frequently contain claims that overreach beyond their evidence — e.g., claiming generalizability from narrow experiments, drawing causal conclusions from correlational data, or implying broad impact from limited benchmarks. Full replication studies are expensive and time-consuming. An automated overclaim detection system could serve as a scalable "first pass" to identify papers most likely to contain unsupported claims, assisting reviewers, meta-researchers, and readers.

### Gap in Existing Work
From the literature review:
- **RIGOURATE** (2026) scores overstatement but doesn't *demonstrate* the gap empirically
- **CLAIMCHECK** (2025) shows LLMs struggle to ground critiques — but doesn't attempt structured overclaim identification with evidence alignment
- **SPOT** (2025) and **FLAWS** (2025) focus on factual errors, not overclaims
- **No existing system** attempts the full pipeline: extract claims → identify evidence gaps → generate empirical tests to demonstrate the overclaim

### Our Novel Contribution
We build and evaluate a two-stage LLM agent:
1. **Overclaim Identifier**: Extracts claims from a paper, retrieves supporting evidence from the same paper, and scores the evidence gap
2. **Empirical Challenger**: For identified overclaims, generates concrete, testable challenges — simple experiments or analyses that could expose the gap between claim and evidence

This is novel because no prior work attempts automated *empirical demonstration* of overclaims.

### Experiment Justification
- **Experiment 1 (SciFact Validation)**: Validate that our agent can distinguish supported vs. unsupported claims on a benchmark with known labels. This establishes baseline capability.
- **Experiment 2 (Real Paper Overclaim Detection)**: Apply the agent to real ML papers to identify overclaims, scored by evidence alignment. This tests the core hypothesis.
- **Experiment 3 (Empirical Challenge Generation)**: For detected overclaims, generate concrete empirical challenges. Evaluate quality via automated and structured assessment.

## Research Question
Can an LLM agent identify claims in academic papers that are not sufficiently supported by the presented evidence, and generate concrete empirical challenges to demonstrate these overclaims?

## Hypothesis Decomposition
1. **H1**: An LLM can extract claims from paper abstracts/introductions and match them to supporting evidence in methods/results sections with reasonable accuracy
2. **H2**: An LLM can identify claims where the evidence gap is large (overclaims) with precision significantly above random
3. **H3**: An LLM can generate concrete, actionable empirical challenges for identified overclaims that experts would judge as valid tests

## Proposed Methodology

### Approach
Use GPT-4.1 as the backbone LLM via OpenAI API. Design a multi-stage pipeline:

**Stage 1: Claim Extraction** — Parse paper text, extract key claims from abstract and introduction
**Stage 2: Evidence Retrieval** — For each claim, find the most relevant evidence passages from methods/results/discussion
**Stage 3: Overclaim Scoring** — Score the gap between claim strength and evidence strength (0-1 scale)
**Stage 4: Empirical Challenge Generation** — For high-scoring overclaims, generate concrete tests that could expose the gap

### Experimental Steps
1. **SciFact Validation** (H1): Run claim-evidence matching on SciFact dev set (300 claims). Measure precision/recall against gold labels.
2. **Real Paper Analysis** (H2): Select 10 real ML papers (mix of well-cited and retracted/criticized). Run full overclaim detection pipeline. Analyze distribution of overclaim scores.
3. **Challenge Generation** (H3): For top-5 overclaims per paper, generate empirical challenges. Evaluate via structured rubric (specificity, feasibility, relevance).

### Baselines
- **Zero-shot prompting**: Simple "find overclaims in this paper" prompt without structured pipeline
- **Random baseline**: Random assignment of overclaim scores
- **Claim-only baseline**: Score claims without evidence retrieval (just based on claim language)

### Evaluation Metrics
- **Claim extraction**: Precision, Recall vs SciFact labels
- **Overclaim detection**: Precision@K, distribution analysis, agreement with known issues
- **Challenge quality**: Structured rubric scores (specificity 1-5, feasibility 1-5, relevance 1-5)
- **Pipeline vs baselines**: Paired comparisons on overclaim detection quality

### Statistical Analysis Plan
- McNemar's test for comparing pipeline vs baselines on binary overclaim detection
- Wilcoxon signed-rank test for comparing overclaim scores across conditions
- Cohen's kappa for inter-method agreement
- Significance level: α = 0.05

## Expected Outcomes
- H1: LLM achieves F1 > 0.5 on SciFact claim-evidence matching (literature shows ~0.47 for VERISCI)
- H2: Pipeline identifies meaningful overclaims in real papers, with higher scores for known-problematic papers
- H3: Generated challenges are judged specific and feasible (mean rubric score > 3/5)

## Timeline
- Planning: 30 min ✓
- Environment + Data: 15 min
- Implementation: 90 min
- Experiments: 90 min
- Analysis: 30 min
- Documentation: 30 min

## Potential Challenges
- API rate limits → batch requests, use caching
- Paper text extraction quality → use pre-processed text when available
- Subjectivity in overclaim assessment → use structured rubric, multiple prompts
- SciFact is biomedical while target is ML → validate cross-domain transfer

## Success Criteria
1. System produces structured, evidence-grounded overclaim assessments
2. Detected overclaims align with known issues in test papers
3. Generated empirical challenges are concrete and actionable
4. Pipeline outperforms zero-shot baseline on overclaim detection quality
