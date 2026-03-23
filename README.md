# LLM Overclaim Detection Agent

An LLM-based agent that identifies overclaims in academic papers — claims not sufficiently supported by the presented evidence — and generates concrete empirical challenges to demonstrate these gaps.

## Key Findings

- **84% accuracy** on SciFact claim-evidence validation (F1=0.90, Cohen's d=2.69)
- Pipeline correctly discriminates papers: well-supported papers score 0.12, extreme overclaim papers score 0.84
- **88 empirical challenges** generated with mean quality 4.13/5 (specificity, feasibility, relevance)
- Structured pipeline is better calibrated than zero-shot prompting (fewer false positives on well-supported papers)
- Evidence retrieval stage is critical — grounds assessments in the paper's own content

## How It Works

1. **Claim Extraction**: Extracts claims from abstract/intro with strength and type ratings
2. **Evidence Retrieval**: Finds supporting evidence from methods/results sections
3. **Overclaim Scoring**: Scores the gap between claim and evidence (0-1 scale)
4. **Challenge Generation**: Generates concrete empirical tests for high-scoring overclaims

## Reproduction

```bash
# Set up environment
uv venv && source .venv/bin/activate
uv add openai numpy pandas matplotlib seaborn scipy datasets tqdm

# Set API key
export OPENAI_API_KEY="your-key"

# Run experiments
python src/run_experiments.py

# Generate plots
python src/generate_plots.py
```

## File Structure

```
├── REPORT.md                    # Full research report with results
├── planning.md                  # Research plan and methodology
├── src/
│   ├── overclaim_agent.py       # Core pipeline implementation
│   ├── run_experiments.py       # Experiment runner (3 experiments)
│   └── generate_plots.py        # Visualization and statistical analysis
├── results/
│   ├── exp1_scifact.json        # SciFact validation results
│   ├── exp2_papers.json         # Paper overclaim detection results
│   ├── exp3_challenges.json     # Challenge quality evaluations
│   ├── comparison.json          # Pipeline vs baseline comparison
│   ├── statistical_analysis.json
│   ├── config.json
│   ├── cache/                   # API response cache
│   └── plots/                   # All figures
├── datasets/                    # SciFact, SPOT datasets
├── papers/                      # 28 downloaded research papers
├── code/                        # Cloned baseline repositories
└── literature_review.md         # Literature review
```

See [REPORT.md](REPORT.md) for full methodology, results, and analysis.
