# Downloaded Datasets

This directory contains datasets for the LLM Provocations research project.
Data files are NOT committed to git due to size. Follow download instructions below.

## Dataset 1: SciFact

### Overview
- **Source**: https://scifact.apps.allenai.org / Allen AI
- **Size**: 1,409 claims, 5,183 abstracts (~11 MB)
- **Format**: JSONL
- **Task**: Scientific claim verification (SUPPORT/REFUTE/NOINFO)
- **Splits**: train (809), dev (300), test (300 claims)
- **License**: Apache 2.0

### Download Instructions

```bash
# Direct download (recommended)
mkdir -p datasets/scifact
wget https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz -O datasets/scifact/data.tar.gz
tar -xzf datasets/scifact/data.tar.gz -C datasets/scifact/
```

### Loading the Dataset

```python
import json

# Load claims
with open("datasets/scifact/data/claims_dev.jsonl") as f:
    claims = [json.loads(line) for line in f]

# Load corpus
with open("datasets/scifact/data/corpus.jsonl") as f:
    corpus = [json.loads(line) for line in f]
```

### Data Format

Claims JSONL:
```json
{
  "id": 3,
  "claim": "1,000 genomes project enables mapping...",
  "evidence": {
    "14717500": [{"sentences": [2, 5], "label": "SUPPORT"}]
  },
  "cited_doc_ids": [14717500]
}
```

Corpus JSONL:
```json
{
  "doc_id": 14717500,
  "title": "Paper title",
  "abstract": ["Sentence 1.", "Sentence 2.", ...],
  "structured": false
}
```

### Notes
- Foundational dataset for scientific claim verification
- Biomedical domain focus
- Claims derived from citation sentences (citances)
- Evidence provided at sentence level with rationale annotations

---

## Dataset 2: SPOT (Scientific Paper Verification Benchmark)

### Overview
- **Source**: https://huggingface.co/datasets/amphora/SPOT-MetaData
- **Size**: 91 errors across 83 papers (~50 KB metadata)
- **Format**: HuggingFace Dataset (Arrow)
- **Task**: Scientific error detection and verification
- **License**: See HuggingFace page

### Download Instructions

```python
from datasets import load_dataset

ds = load_dataset("amphora/SPOT-MetaData")
ds.save_to_disk("datasets/spot")
```

### Loading the Dataset

```python
from datasets import load_from_disk

ds = load_from_disk("datasets/spot")
train = ds['train']  # 91 entries
```

### Data Format

Each entry contains:
- `title`: Paper title
- `paper_category`: Domain (Mathematics, Physics, Biology, etc.)
- `error_category`: Error type (Equation/proof, Figure duplication, Data inconsistency, etc.)
- `error_location`: Where in paper the error occurs
- `error_severity`: "retract" or "errata"
- `error_annotation`: Description of the error

### Notes
- All errors are author-acknowledged (via errata or retraction)
- Spans 10 scientific domains
- Full paper PDFs available separately from HuggingFace
- Metadata only — actual papers need separate download

---

## Dataset 3: CLAIMCHECK (via code repo)

### Overview
- **Source**: https://github.com/JHU-CLSP/CLAIMCHECK
- **Size**: 60 reviews from 41 papers, 168 weaknesses, 154 target claims
- **Format**: Text files + images in code/claimcheck/data/
- **Task**: Critique grounding — associating reviewer weaknesses with paper claims

### Download Instructions

```bash
git clone https://github.com/JHU-CLSP/CLAIMCHECK.git code/claimcheck
```

### Notes
- Data included directly in code repository
- Focused on NLP papers from NeurIPS 2023-2024
- Only rejected papers included
- Includes paper texts and extracted images

---

## Dataset 4: FLAWS (via code repo)

### Overview
- **Source**: https://github.com/xasayi/FLAWS
- **Size**: 713 paper-error pairs from ICML 2025
- **Format**: Code + data pipeline
- **Task**: Error identification and localization in scientific papers

### Download Instructions

```bash
git clone https://github.com/xasayi/FLAWS.git code/flaws
# Follow instructions in code/flaws/README.md to download papers
```

### Notes
- Errors are synthetically inserted (claim-invalidating)
- Requires downloading ICML 2025 papers separately
- Includes evaluation scripts

---

## Sample Data

Small sample files are available in `datasets/samples/` for quick reference:
- `scifact_claims_sample.json` — 5 SciFact claims with evidence
- `spot_sample.json` — 5 SPOT error entries
