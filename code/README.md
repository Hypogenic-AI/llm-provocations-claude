# Cloned Repositories

## Repo 1: SciFact (Allen AI)
- **URL**: https://github.com/allenai/scifact
- **Purpose**: Reference implementation for scientific claim verification (VERISCI pipeline)
- **Location**: code/scifact/
- **Key files**:
  - `verisci/` — VERISCI model implementation (TF-IDF + BERT pipeline)
  - `script/` — Training and evaluation scripts
  - `doc/` — Documentation
  - `requirements.txt` — Dependencies
- **Notes**: Foundational system for scientific claim verification. Pipeline: abstract retrieval → rationale selection → label prediction

## Repo 2: CLAIMCHECK (JHU-CLSP)
- **URL**: https://github.com/JHU-CLSP/CLAIMCHECK
- **Purpose**: Benchmark for evaluating groundedness of LLM critiques of scientific papers
- **Location**: code/claimcheck/
- **Key files**:
  - `data/texts/` — Paper texts and review annotations
  - `data/images/` — Extracted figures and tables from papers
- **Notes**: Contains annotated data for 41 NeurIPS papers with 168 identified weaknesses and 154 target claims. Data is CC-BY 4.0.

## Repo 3: FLAWS
- **URL**: https://github.com/xasayi/FLAWS
- **Purpose**: Benchmark for error identification and localization in scientific papers
- **Location**: code/flaws/
- **Key files**:
  - `src/pipeline/` — Error generation and filtering pipeline
  - `src/evaluate_llm.py` — LLM evaluation scripts
  - `src/download_papers.py` — Paper download utilities
  - `src/utils/` — Utility functions
- **Notes**: 713 paper-error pairs from ICML 2025. Requires downloading source papers separately.

## Repo 4: Scientific Exaggeration Detection (CopenLU)
- **URL**: https://github.com/copenlu/scientific-exaggeration-detection
- **Purpose**: Semi-supervised exaggeration detection in health science press releases (EMNLP 2021)
- **Location**: code/scientific-exaggeration-detection/
- **Key files**:
  - `run_cls.py` — Classification training script
  - `create_pet_unlabelled_sentences_file.py` — PET data preparation
- **Notes**: Earlier work on scientific exaggeration detection. Focuses on press release ↔ paper exaggeration gap rather than intra-paper overclaiming.
