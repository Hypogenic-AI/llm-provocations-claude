"""
Overclaim Detection Agent: A multi-stage LLM pipeline that identifies
claims in academic papers not sufficiently supported by their evidence,
and generates empirical challenges to demonstrate these overclaims.
"""

import json
import os
import time
import hashlib
from pathlib import Path
from typing import Optional

from openai import OpenAI

CACHE_DIR = Path("results/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
MODEL = "gpt-4.1"


def _cache_key(prompt: str, system: str = "") -> str:
    return hashlib.sha256((system + "|" + prompt).encode()).hexdigest()[:16]


def call_llm(prompt: str, system: str = "", temperature: float = 0.0, max_tokens: int = 4096) -> str:
    """Call GPT-4.1 with caching to avoid redundant API calls."""
    key = _cache_key(prompt, system)
    cache_file = CACHE_DIR / f"{key}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())["response"]

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            text = resp.choices[0].message.content
            cache_file.write_text(json.dumps({"prompt_hash": key, "response": text}))
            return text
        except Exception as e:
            if attempt < 2:
                time.sleep(2 ** attempt)
            else:
                raise


# =============================================================================
# Stage 1: Claim Extraction
# =============================================================================

CLAIM_EXTRACTION_SYSTEM = """You are an expert scientific reviewer. Your task is to extract the key claims made in an academic paper's abstract and introduction. Focus on:
1. Main result claims (e.g., "our method achieves X% improvement")
2. Generalizability claims (e.g., "this approach generalizes to...")
3. Causal claims (e.g., "X causes Y", "X leads to Y")
4. Novelty claims (e.g., "first to...", "novel approach")
5. Implication claims (e.g., "this suggests...", "this enables...")

For each claim, rate its STRENGTH on a scale:
- HEDGED: qualified with "may", "suggests", "could"
- MODERATE: stated as finding but within scope
- STRONG: stated definitively, broadly, or with causal language
- EXTREME: sweeping generalization or very strong causal claim

Return a JSON array of objects with fields: "claim", "strength", "location" (abstract/intro/conclusion), "type" (result/generalizability/causal/novelty/implication)"""

def extract_claims(paper_text: str) -> list[dict]:
    """Extract key claims from a paper's text."""
    prompt = f"""Extract all key claims from this paper text. Return ONLY a JSON array.

Paper text:
{paper_text[:12000]}

Return JSON array of claims:"""

    response = call_llm(prompt, system=CLAIM_EXTRACTION_SYSTEM)
    # Parse JSON from response
    try:
        # Try to find JSON array in response
        text = response.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        claims = json.loads(text)
        if isinstance(claims, list):
            return claims
    except json.JSONDecodeError:
        pass
    # Fallback: try to extract JSON array
    import re
    match = re.search(r'\[.*\]', response, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return []


# =============================================================================
# Stage 2: Evidence Retrieval
# =============================================================================

EVIDENCE_RETRIEVAL_SYSTEM = """You are an expert at analyzing scientific papers. Given a specific claim from a paper, identify the most relevant evidence passages from the paper that should support this claim. Evidence includes:
- Experimental results (numbers, tables, figures referenced)
- Statistical tests and p-values
- Ablation studies
- Comparison results
- Methodological details that ground the claim

For each piece of evidence found, rate how DIRECTLY it supports the claim:
- STRONG_SUPPORT: Evidence directly and fully supports the claim
- PARTIAL_SUPPORT: Evidence partially supports but leaves gaps
- WEAK_SUPPORT: Evidence is tangentially related but doesn't directly support
- NO_EVIDENCE: No relevant evidence found for this claim
- CONTRADICTS: Evidence actually contradicts or undermines the claim

Return a JSON object with fields: "evidence_passages" (array of {"text", "support_level", "section"}), "overall_support", "gaps" (what evidence is missing)"""

def retrieve_evidence(paper_text: str, claim: dict) -> dict:
    """Find evidence in the paper that supports or undermines a specific claim."""
    prompt = f"""Given this claim from a paper, find all supporting evidence in the paper text.

CLAIM: {claim['claim']}
CLAIM TYPE: {claim.get('type', 'unknown')}
CLAIM STRENGTH: {claim.get('strength', 'unknown')}

FULL PAPER TEXT:
{paper_text[:15000]}

Return a JSON object with evidence analysis:"""

    response = call_llm(prompt, system=EVIDENCE_RETRIEVAL_SYSTEM)
    try:
        text = response.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        return json.loads(text)
    except json.JSONDecodeError:
        import re
        match = re.search(r'\{.*\}', response, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return {"evidence_passages": [], "overall_support": "PARSE_ERROR", "gaps": "Failed to parse"}


# =============================================================================
# Stage 3: Overclaim Scoring
# =============================================================================

OVERCLAIM_SCORING_SYSTEM = """You are an expert meta-scientist who evaluates whether claims in academic papers are adequately supported by the evidence presented.

Score each claim-evidence pair on a 0-1 OVERCLAIM SCALE:
- 0.0: Claim is fully supported by strong evidence
- 0.2: Claim is well-supported with minor gaps
- 0.4: Claim is partially supported but notable evidence gaps exist
- 0.6: Claim significantly exceeds what the evidence shows
- 0.8: Claim is largely unsupported by the presented evidence
- 1.0: Claim directly contradicts or has no relevant evidence

Consider:
1. Does the evidence scope match the claim scope? (e.g., tested on 2 datasets but claims generality)
2. Does the evidence type match the claim type? (e.g., correlation presented for causal claim)
3. Are there important caveats missing? (e.g., only tested in English but no language caveat)
4. Is the statistical evidence sufficient? (e.g., no significance tests for improvement claims)
5. Does the claim extrapolate beyond what experiments show?

Return a JSON object: {"overclaim_score": float, "reasoning": str, "specific_issues": [str], "severity": "minor|moderate|major|critical"}"""

def score_overclaim(claim: dict, evidence: dict) -> dict:
    """Score how much a claim exceeds its evidence."""
    prompt = f"""Score this claim-evidence pair for overclaiming.

CLAIM: {claim['claim']}
CLAIM STRENGTH: {claim.get('strength', 'unknown')}
CLAIM TYPE: {claim.get('type', 'unknown')}

EVIDENCE FOUND:
{json.dumps(evidence.get('evidence_passages', []), indent=2)[:3000]}

OVERALL SUPPORT LEVEL: {evidence.get('overall_support', 'unknown')}
EVIDENCE GAPS: {evidence.get('gaps', 'unknown')}

Return JSON with overclaim_score (0-1), reasoning, specific_issues, severity:"""

    response = call_llm(prompt, system=OVERCLAIM_SCORING_SYSTEM)
    try:
        text = response.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        result = json.loads(text)
        result["overclaim_score"] = float(result.get("overclaim_score", 0.5))
        return result
    except (json.JSONDecodeError, ValueError):
        import re
        match = re.search(r'\{.*\}', response, re.DOTALL)
        if match:
            try:
                result = json.loads(match.group())
                result["overclaim_score"] = float(result.get("overclaim_score", 0.5))
                return result
            except (json.JSONDecodeError, ValueError):
                pass
    return {"overclaim_score": 0.5, "reasoning": "Parse error", "specific_issues": [], "severity": "unknown"}


# =============================================================================
# Stage 4: Empirical Challenge Generation
# =============================================================================

CHALLENGE_GENERATION_SYSTEM = """You are an expert experimental scientist. Given an identified overclaim in a paper, generate concrete empirical challenges — simple experiments or analyses that could demonstrate the gap between the claim and the evidence.

Good challenges are:
1. SPECIFIC: Clearly defined with expected inputs and outputs
2. FEASIBLE: Can be done without the original data/code (or with publicly available resources)
3. TARGETED: Directly tests the weak point of the claim
4. SIMPLER than full replication: The whole point is to be easier than replicating the study

Types of challenges:
- Run the method on a different dataset to test generalizability claims
- Apply a simpler baseline that the paper didn't compare against
- Check if reported improvements are statistically significant
- Test edge cases the paper didn't consider
- Verify if the claimed effect size is plausible given the experimental setup
- Check if results hold under different hyperparameters/configurations

Return a JSON array of challenge objects: {"challenge": str, "rationale": str, "difficulty": "easy|medium|hard", "expected_outcome": str, "what_it_would_show": str}"""

def generate_challenges(claim: dict, evidence: dict, overclaim_score: dict) -> list[dict]:
    """Generate empirical challenges for an identified overclaim."""
    prompt = f"""Generate empirical challenges for this overclaim.

CLAIM: {claim['claim']}
OVERCLAIM SCORE: {overclaim_score['overclaim_score']}
REASONING: {overclaim_score['reasoning']}
SPECIFIC ISSUES: {json.dumps(overclaim_score.get('specific_issues', []))}
EVIDENCE GAPS: {evidence.get('gaps', 'unknown')}

Return JSON array of 2-4 concrete empirical challenges:"""

    response = call_llm(prompt, system=CHALLENGE_GENERATION_SYSTEM)
    try:
        text = response.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        challenges = json.loads(text)
        if isinstance(challenges, list):
            return challenges
    except json.JSONDecodeError:
        import re
        match = re.search(r'\[.*\]', response, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return []


# =============================================================================
# Zero-Shot Baseline
# =============================================================================

ZEROSHOT_SYSTEM = """You are a scientific reviewer. Identify overclaims in this paper — claims that go beyond what the evidence supports. For each overclaim, provide a score from 0-1 (0=fully supported, 1=completely unsupported) and explain why.

Return a JSON array of objects: {"claim": str, "overclaim_score": float, "reasoning": str}"""

def zeroshot_overclaim_detection(paper_text: str) -> list[dict]:
    """Baseline: simple zero-shot overclaim detection without pipeline."""
    prompt = f"""Identify all overclaims in this paper. Return ONLY a JSON array.

Paper text:
{paper_text[:12000]}

JSON array of overclaims:"""

    response = call_llm(prompt, system=ZEROSHOT_SYSTEM, temperature=0.0)
    try:
        text = response.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        result = json.loads(text)
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        import re
        match = re.search(r'\[.*\]', response, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return []


# =============================================================================
# Full Pipeline
# =============================================================================

def run_full_pipeline(paper_text: str, paper_id: str = "unknown") -> dict:
    """Run the complete overclaim detection pipeline on a paper."""
    print(f"\n{'='*60}")
    print(f"Processing paper: {paper_id}")
    print(f"{'='*60}")

    # Stage 1: Extract claims
    print("  Stage 1: Extracting claims...")
    claims = extract_claims(paper_text)
    print(f"    Found {len(claims)} claims")

    # Stage 2-3: For each claim, retrieve evidence and score
    results = []
    for i, claim in enumerate(claims):
        print(f"  Stage 2-3: Analyzing claim {i+1}/{len(claims)}...")
        evidence = retrieve_evidence(paper_text, claim)
        score = score_overclaim(claim, evidence)

        result = {
            "claim": claim,
            "evidence": evidence,
            "overclaim_score": score,
        }

        # Stage 4: Generate challenges for high-scoring overclaims
        if score.get("overclaim_score", 0) >= 0.4:
            print(f"    Overclaim detected (score={score['overclaim_score']:.2f}), generating challenges...")
            challenges = generate_challenges(claim, evidence, score)
            result["challenges"] = challenges
        else:
            result["challenges"] = []

        results.append(result)

    # Also run zero-shot baseline
    print("  Running zero-shot baseline...")
    zeroshot = zeroshot_overclaim_detection(paper_text)

    output = {
        "paper_id": paper_id,
        "num_claims": len(claims),
        "pipeline_results": results,
        "zeroshot_results": zeroshot,
        "summary": {
            "total_claims": len(claims),
            "overclaims_detected": sum(1 for r in results if r["overclaim_score"].get("overclaim_score", 0) >= 0.4),
            "mean_overclaim_score": sum(r["overclaim_score"].get("overclaim_score", 0) for r in results) / max(len(results), 1),
            "total_challenges_generated": sum(len(r["challenges"]) for r in results),
        }
    }

    return output


# =============================================================================
# Challenge Quality Evaluation
# =============================================================================

CHALLENGE_EVAL_SYSTEM = """You are an expert meta-scientist evaluating the quality of proposed empirical challenges to overclaims in academic papers.

Rate each challenge on three dimensions (1-5 scale):
1. SPECIFICITY: How clearly defined is the challenge? (1=vague, 5=fully specified experiment)
2. FEASIBILITY: How practical is it to execute? (1=requires original data/massive resources, 5=can be done with public data in hours)
3. RELEVANCE: How directly does it test the overclaim? (1=tangential, 5=directly exposes the evidence gap)

Return a JSON object: {"specificity": int, "feasibility": int, "relevance": int, "overall_quality": float, "comments": str}"""

def evaluate_challenge_quality(claim: str, challenge: dict) -> dict:
    """Evaluate the quality of a generated empirical challenge."""
    prompt = f"""Evaluate this empirical challenge for an overclaim.

OVERCLAIM: {claim}
CHALLENGE: {challenge.get('challenge', '')}
RATIONALE: {challenge.get('rationale', '')}
EXPECTED OUTCOME: {challenge.get('expected_outcome', '')}

Rate on specificity, feasibility, relevance (1-5 each). Return JSON:"""

    response = call_llm(prompt, system=CHALLENGE_EVAL_SYSTEM)
    try:
        text = response.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        return json.loads(text)
    except json.JSONDecodeError:
        import re
        match = re.search(r'\{.*\}', response, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except (json.JSONDecodeError, ValueError):
                pass
    return {"specificity": 3, "feasibility": 3, "relevance": 3, "overall_quality": 3.0, "comments": "Parse error"}
