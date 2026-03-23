"""Generate all visualizations for the overclaim detection study."""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats

sns.set_theme(style="whitegrid", font_scale=1.1)
PLOTS_DIR = Path("results/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def plot_scifact_results():
    """Plot SciFact validation results."""
    data = json.loads(Path("results/exp1_scifact.json").read_text())
    results = data["results"]
    metrics = data["metrics"]

    # 1. Overclaim score distribution by gold label
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    supported_scores = [r["overclaim_score"] for r in results if not r["gold_unsupported"]]
    unsupported_scores = [r["overclaim_score"] for r in results if r["gold_unsupported"]]

    ax = axes[0]
    ax.hist(supported_scores, bins=10, alpha=0.7, label=f"Supported (n={len(supported_scores)})", color="#2ecc71")
    ax.hist(unsupported_scores, bins=10, alpha=0.7, label=f"Unsupported (n={len(unsupported_scores)})", color="#e74c3c")
    ax.axvline(x=0.4, color='black', linestyle='--', label='Threshold (0.4)')
    ax.set_xlabel("Overclaim Score")
    ax.set_ylabel("Count")
    ax.set_title("Overclaim Score Distribution\n(SciFact Validation)")
    ax.legend(fontsize=9)

    # 2. Confusion matrix
    ax = axes[1]
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Supported", "Overclaim"],
                yticklabels=["Supported", "Overclaim"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix\n(SciFact Validation)")

    # 3. Metrics bar chart
    ax = axes[2]
    metric_names = ["Accuracy", "Precision", "Recall", "F1"]
    metric_vals = [metrics["accuracy"], metrics["precision"], metrics["recall"], metrics["f1"]]
    bars = ax.bar(metric_names, metric_vals, color=["#3498db", "#e67e22", "#2ecc71", "#9b59b6"])
    ax.set_ylim(0, 1.1)
    ax.set_title("Classification Metrics\n(SciFact Validation)")
    for bar, val in zip(bars, metric_vals):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig1_scifact_validation.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved fig1_scifact_validation.png")

    # Statistical test: are scores different between supported and unsupported?
    stat, pval = stats.mannwhitneyu(supported_scores, unsupported_scores, alternative='less')
    print(f"  Mann-Whitney U test (supported < unsupported): U={stat:.1f}, p={pval:.6f}")
    return stat, pval


def plot_paper_results():
    """Plot real paper overclaim detection results."""
    data = json.loads(Path("results/exp2_papers.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 1. Overclaim scores by paper
    ax = axes[0]
    paper_names = []
    paper_scores = []
    paper_colors = []
    color_map = {
        "paper_overclaim_1": "#e74c3c",
        "paper_overclaim_2": "#f39c12",
        "paper_overclaim_3": "#c0392b",
        "paper_wellsupported": "#2ecc71",
        "paper_overclaim_4": "#e74c3c",
    }
    short_names = {
        "paper_overclaim_1": "Transformer\n(overclaim)",
        "paper_overclaim_2": "AdaptiveTune\n(moderate)",
        "paper_overclaim_3": "OmniMind\n(extreme)",
        "paper_wellsupported": "SE-ResNet\n(well-supported)",
        "paper_overclaim_4": "ReasonChain\n(overclaim)",
    }

    for paper in data:
        pid = paper["paper_id"]
        scores = [r["overclaim_score"].get("overclaim_score", 0.5) for r in paper["pipeline_results"]]
        paper_names.append(short_names.get(pid, pid))
        paper_scores.append(scores)
        paper_colors.append(color_map.get(pid, "#3498db"))

    bp = ax.boxplot(paper_scores, labels=paper_names, patch_artist=True)
    for patch, color in zip(bp['boxes'], paper_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.axhline(y=0.4, color='black', linestyle='--', alpha=0.5, label='Overclaim threshold')
    ax.set_ylabel("Overclaim Score")
    ax.set_title("Overclaim Score Distribution by Paper")
    ax.legend()

    # 2. Pipeline vs Zero-shot comparison
    ax = axes[1]
    comparison = json.loads(Path("results/comparison.json").read_text())
    x = range(len(comparison))
    pipeline_means = [c["pipeline_mean_score"] for c in comparison]
    zeroshot_means = [c["zeroshot_mean_score"] for c in comparison]
    names = [short_names.get(c["paper_id"], c["paper_id"]) for c in comparison]

    width = 0.35
    ax.bar([i - width/2 for i in x], pipeline_means, width, label='Pipeline', color='#3498db', alpha=0.8)
    ax.bar([i + width/2 for i in x], zeroshot_means, width, label='Zero-shot', color='#e67e22', alpha=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Mean Overclaim Score")
    ax.set_title("Pipeline vs Zero-Shot Baseline")
    ax.legend()

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig2_paper_overclaims.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved fig2_paper_overclaims.png")


def plot_challenge_quality():
    """Plot challenge quality evaluation results."""
    data = json.loads(Path("results/exp3_challenges.json").read_text())
    evals = data["evaluations"]

    if not evals:
        print("  No challenge evaluations to plot")
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Collect scores
    specificities = [e["evaluation"].get("specificity", 3) for e in evals]
    feasibilities = [e["evaluation"].get("feasibility", 3) for e in evals]
    relevances = [e["evaluation"].get("relevance", 3) for e in evals]

    # 1. Distribution of quality scores
    ax = axes[0]
    dims = ["Specificity", "Feasibility", "Relevance"]
    scores_by_dim = [specificities, feasibilities, relevances]
    bp = ax.boxplot(scores_by_dim, labels=dims, patch_artist=True)
    colors = ["#3498db", "#2ecc71", "#e67e22"]
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel("Score (1-5)")
    ax.set_title("Challenge Quality Dimensions")
    ax.set_ylim(0.5, 5.5)

    # 2. Quality by paper type
    ax = axes[1]
    paper_types = {}
    for e in evals:
        pid = e["paper_id"]
        overall = np.mean([e["evaluation"].get("specificity", 3),
                          e["evaluation"].get("feasibility", 3),
                          e["evaluation"].get("relevance", 3)])
        paper_types.setdefault(pid, []).append(overall)

    short_names_local = {
        "paper_overclaim_1": "Transformer",
        "paper_overclaim_2": "AdaptiveTune",
        "paper_overclaim_3": "OmniMind",
        "paper_wellsupported": "SE-ResNet",
        "paper_overclaim_4": "ReasonChain",
    }

    names = [short_names_local.get(k, k) for k in paper_types.keys()]
    means = [np.mean(v) for v in paper_types.values()]
    stds = [np.std(v) for v in paper_types.values()]

    ax.bar(names, means, yerr=stds, color='#9b59b6', alpha=0.7, capsize=5)
    ax.set_ylabel("Mean Overall Quality")
    ax.set_title("Challenge Quality by Paper")
    ax.set_ylim(0, 5.5)
    ax.tick_params(axis='x', rotation=30)

    # 3. Scatter: overclaim score vs challenge quality
    ax = axes[2]
    paper_data = json.loads(Path("results/exp2_papers.json").read_text())
    oc_scores = []
    qual_scores = []
    for paper in paper_data:
        for claim_r in paper["pipeline_results"]:
            if claim_r.get("challenges"):
                oc = claim_r["overclaim_score"].get("overclaim_score", 0.5)
                # Find matching evaluations
                claim_text = claim_r["claim"]["claim"]
                for e in evals:
                    if e["claim"] == claim_text:
                        q = np.mean([e["evaluation"].get("specificity", 3),
                                    e["evaluation"].get("feasibility", 3),
                                    e["evaluation"].get("relevance", 3)])
                        oc_scores.append(oc)
                        qual_scores.append(q)

    ax.scatter(oc_scores, qual_scores, alpha=0.5, color='#3498db')
    if len(oc_scores) > 2:
        z = np.polyfit(oc_scores, qual_scores, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(oc_scores), max(oc_scores), 100)
        ax.plot(x_line, p(x_line), "r--", alpha=0.7)
        r, pval = stats.pearsonr(oc_scores, qual_scores)
        ax.set_title(f"Overclaim Score vs Challenge Quality\n(r={r:.2f}, p={pval:.3f})")
    else:
        ax.set_title("Overclaim Score vs Challenge Quality")
    ax.set_xlabel("Overclaim Score")
    ax.set_ylabel("Mean Challenge Quality")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig3_challenge_quality.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved fig3_challenge_quality.png")


def plot_severity_distribution():
    """Plot overclaim severity distribution across papers."""
    data = json.loads(Path("results/exp2_papers.json").read_text())

    fig, ax = plt.subplots(figsize=(10, 6))

    short_names = {
        "paper_overclaim_1": "Transformer\n(overclaim)",
        "paper_overclaim_2": "AdaptiveTune\n(moderate)",
        "paper_overclaim_3": "OmniMind\n(extreme)",
        "paper_wellsupported": "SE-ResNet\n(well-supported)",
        "paper_overclaim_4": "ReasonChain\n(overclaim)",
    }

    severity_counts = {}
    for paper in data:
        pid = paper["paper_id"]
        name = short_names.get(pid, pid)
        counts = {"minor": 0, "moderate": 0, "major": 0, "critical": 0}
        for r in paper["pipeline_results"]:
            sev = r["overclaim_score"].get("severity", "unknown")
            if sev in counts:
                counts[sev] += 1
        severity_counts[name] = counts

    names = list(severity_counts.keys())
    severities = ["minor", "moderate", "major", "critical"]
    colors = ["#2ecc71", "#f39c12", "#e67e22", "#e74c3c"]

    bottom = np.zeros(len(names))
    for sev, color in zip(severities, colors):
        vals = [severity_counts[n][sev] for n in names]
        ax.bar(names, vals, bottom=bottom, label=sev.capitalize(), color=color, alpha=0.8)
        bottom += vals

    ax.set_ylabel("Number of Claims")
    ax.set_title("Overclaim Severity Distribution by Paper")
    ax.legend(title="Severity")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig4_severity_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved fig4_severity_distribution.png")


def run_statistical_analysis():
    """Run statistical analyses and save results."""
    print("\n  Statistical Analysis:")

    # 1. SciFact: supported vs unsupported overclaim scores
    exp1 = json.loads(Path("results/exp1_scifact.json").read_text())
    results = exp1["results"]
    supported = [r["overclaim_score"] for r in results if not r["gold_unsupported"]]
    unsupported = [r["overclaim_score"] for r in results if r["gold_unsupported"]]

    u_stat, u_pval = stats.mannwhitneyu(supported, unsupported, alternative='less')
    d = (np.mean(unsupported) - np.mean(supported)) / np.sqrt((np.std(supported)**2 + np.std(unsupported)**2) / 2)
    print(f"    SciFact score separation: U={u_stat:.1f}, p={u_pval:.2e}, Cohen's d={d:.2f}")

    # 2. Pipeline vs zero-shot: paired comparison
    comp = json.loads(Path("results/comparison.json").read_text())
    pipeline_scores = [c["pipeline_mean_score"] for c in comp]
    zeroshot_scores = [c["zeroshot_mean_score"] for c in comp]

    # Wilcoxon signed-rank test (are pipeline scores lower = more conservative?)
    if len(pipeline_scores) >= 5:
        w_stat, w_pval = stats.wilcoxon(pipeline_scores, zeroshot_scores)
    else:
        # With n<5, use sign test approximation
        diffs = [z - p for p, z in zip(pipeline_scores, zeroshot_scores)]
        n_positive = sum(1 for d in diffs if d > 0)
        w_stat = n_positive
        w_pval = stats.binom_test(n_positive, len(diffs), 0.5) if len(diffs) > 0 else 1.0
    print(f"    Pipeline vs Zero-shot: stat={w_stat}, p={w_pval:.4f}")
    print(f"    Pipeline mean: {np.mean(pipeline_scores):.3f}, Zero-shot mean: {np.mean(zeroshot_scores):.3f}")

    # 3. Challenge quality summary
    exp3 = json.loads(Path("results/exp3_challenges.json").read_text())
    metrics = exp3["metrics"]
    print(f"    Challenge quality: specificity={metrics['mean_specificity']:.2f}, "
          f"feasibility={metrics['mean_feasibility']:.2f}, relevance={metrics['mean_relevance']:.2f}")

    stats_output = {
        "scifact_mannwhitney": {"U": float(u_stat), "p": float(u_pval), "cohens_d": float(d)},
        "pipeline_vs_zeroshot": {"stat": float(w_stat), "p": float(w_pval),
                                  "pipeline_mean": float(np.mean(pipeline_scores)),
                                  "zeroshot_mean": float(np.mean(zeroshot_scores))},
        "challenge_quality": metrics,
    }
    Path("results/statistical_analysis.json").write_text(json.dumps(stats_output, indent=2))
    return stats_output


if __name__ == "__main__":
    print("Generating plots and statistical analysis...")
    u_stat, u_pval = plot_scifact_results()
    plot_paper_results()
    plot_challenge_quality()
    plot_severity_distribution()
    stats_results = run_statistical_analysis()
    print("\nAll plots and analysis complete!")
