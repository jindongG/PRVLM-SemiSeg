"""Create supplementary reliability figures for a completed analysis run."""

import argparse
import csv
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tools.analyze_reliability import (
    build_scores,
    get_spleen_cases,
    load_checkpoint_into_trainer,
    make_trainer_args,
    reconstruct_volume_scores,
)
from trainer import Trainer


OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "gray": "#999999",
    "black": "#222222",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate quantitative and qualitative reliability figures."
    )
    parser.add_argument("--data_path", default="./data_3D")
    parser.add_argument("--dataset", default="/Spleen")
    parser.add_argument("--checkpoint", default="./Model_iter_24600.pth")
    parser.add_argument(
        "--analysis_dir", default="./Results/reliability_analysis_spleen_iter24600"
    )
    parser.add_argument(
        "--comparison_dir",
        default=None,
        help="Optional corrected five-checkpoint analysis directory.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n_ctx", type=int, default=4)
    parser.add_argument("--prompt_mode", default="medical_multi")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_bootstrap", type=int, default=10000)
    return parser.parse_args()


def read_csv(path):
    with Path(path).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_mean_ci(values, n_bootstrap, seed):
    values = np.asarray(values, dtype=np.float64)
    generator = np.random.default_rng(seed)
    samples = generator.choice(values, size=(n_bootstrap, values.size), replace=True)
    means = samples.mean(axis=1)
    return values.mean(), np.quantile(means, 0.025), np.quantile(means, 0.975)


def configure_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig, path):
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_quantitative_evidence(analysis_dir, n_bootstrap, seed):
    metrics = read_csv(analysis_dir / "cross_checkpoint_native_metrics.csv")
    summary = read_csv(analysis_dir / "full_error_rejection_summary.csv")[0]

    stages = [
        ("Pseudo", "pseudo_foreground_precision", OKABE_ITO["gray"]),
        ("Selected", "retained_foreground_precision", OKABE_ITO["orange"]),
        ("Weighted", "weighted_foreground_precision", OKABE_ITO["blue"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2))

    ax = axes[0]
    x = np.arange(len(stages))
    for row in metrics:
        values = [100.0 * float(row[column]) for _, column, _ in stages]
        ax.plot(x, values, color="#B8B8B8", linewidth=0.8, alpha=0.75, zorder=1)
        ax.scatter(x, values, color=[color for _, _, color in stages], s=16, zorder=2)
    means = []
    ci_low = []
    ci_high = []
    for index, (_, column, color) in enumerate(stages):
        values = [100.0 * float(row[column]) for row in metrics]
        mean, low, high = bootstrap_mean_ci(values, n_bootstrap, seed + index)
        means.append(mean)
        ci_low.append(mean - low)
        ci_high.append(high - mean)
        ax.errorbar(
            index,
            mean,
            yerr=np.asarray([[mean - low], [high - mean]]),
            fmt="D",
            color=OKABE_ITO["black"],
            markerfacecolor=color,
            markersize=5,
            capsize=3,
            linewidth=1.0,
            zorder=3,
        )
    ax.set_xticks(x, [stage[0] for stage in stages])
    ax.set_ylabel("Pseudo-foreground precision (%)")
    ax.set_ylim(55, 101)
    ax.set_title("Case-wise reliability gains")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(0.0, 1.05, "A", transform=ax.transAxes, fontweight="bold", fontsize=10)

    ax = axes[1]
    rejected = np.asarray(
        [
            float(summary["pooled_removed_voxel_fraction"]),
            float(summary["pooled_error_removal_recall"]),
        ]
    )
    retained = 1.0 - rejected
    labels = ["Pseudo-foreground\nvoxels", "Pseudo-label\nerrors"]
    y = np.arange(2)
    ax.barh(y, 100.0 * retained, color=OKABE_ITO["blue"], label="Retained")
    ax.barh(
        y,
        100.0 * rejected,
        left=100.0 * retained,
        color=OKABE_ITO["orange"],
        label="Rejected by $R^u$",
    )
    for index, value in enumerate(rejected):
        ax.text(
            100.0 * (retained[index] + 0.5 * value),
            index,
            f"{100.0 * value:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=8,
        )
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Pooled proportion (%)")
    ax.invert_yaxis()
    ax.set_title("Error-enriched rejection")
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.28),
        ncol=2,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(0.0, 1.05, "B", transform=ax.transAxes, fontweight="bold", fontsize=10)

    fig.tight_layout(w_pad=2.0, rect=(0, 0.10, 1, 1))
    save_figure(fig, analysis_dir / "Figure_S1_reliability_evidence")


def plot_ablation_comparison(comparison_dir, n_bootstrap, seed):
    rows = read_csv(comparison_dir / "cross_checkpoint_native_metrics.csv")
    order = ["None", "Conf.", "Conf.+Neg.", "Conf.+Align.", "Full $R^u$"]
    labels = ["None", "Conf.", "Conf.+Neg.", "Conf.+Align.", "Full $R^u$"]
    colors = [
        OKABE_ITO["gray"],
        OKABE_ITO["sky"],
        OKABE_ITO["orange"],
        OKABE_ITO["green"],
        OKABE_ITO["blue"],
    ]
    grouped = {variant: [row for row in rows if row["variant"] == variant] for variant in order}

    summary_rows = []
    for variant_index, variant in enumerate(order):
        summary = {"variant": variant, "n_cases": len(grouped[variant])}
        for column in [
            "pseudo_foreground_precision",
            "foreground_coverage",
            "retained_foreground_precision",
            "weighted_foreground_precision",
        ]:
            values = [100.0 * float(row[column]) for row in grouped[variant]]
            mean, low, high = bootstrap_mean_ci(
                values, n_bootstrap, seed + 10 * variant_index + len(summary)
            )
            summary[f"{column}_mean"] = mean
            summary[f"{column}_sd"] = float(np.std(values, ddof=1))
            summary[f"{column}_ci95_low"] = low
            summary[f"{column}_ci95_high"] = high
        summary_rows.append(summary)
    write_csv(comparison_dir / "native_ablation_summary.csv", summary_rows)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    ax = axes[0]
    annotation_offsets = {
        "None": (-24, -2),
        "Conf.": (5, -13),
        "Conf.+Neg.": (-46, -12),
        "Conf.+Align.": (-50, 7),
        "Full $R^u$": (5, 7),
    }
    for index, (variant, color) in enumerate(zip(order, colors)):
        summary = summary_rows[index]
        x = summary["foreground_coverage_mean"]
        y = summary["retained_foreground_precision_mean"]
        xerr = np.asarray(
            [[x - summary["foreground_coverage_ci95_low"]],
             [summary["foreground_coverage_ci95_high"] - x]]
        )
        yerr = np.asarray(
            [[y - summary["retained_foreground_precision_ci95_low"]],
             [summary["retained_foreground_precision_ci95_high"] - y]]
        )
        ax.errorbar(
            x,
            y,
            xerr=xerr,
            yerr=yerr,
            fmt="o",
            color=color,
            markeredgecolor=OKABE_ITO["black"],
            markeredgewidth=0.6,
            markersize=6,
            capsize=2.5,
            linewidth=1.0,
        )
        ax.annotate(
            labels[index],
            (x, y),
            xytext=annotation_offsets[variant],
            textcoords="offset points",
            fontsize=7,
        )
    ax.set_xlabel("Retained pseudo-foreground coverage (%)")
    ax.set_ylabel("Retained pseudo-foreground precision (%)")
    ax.set_xlim(75, 102)
    ax.set_ylim(74, 99)
    ax.set_title("Native coverage--precision trade-off")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(0.0, 1.05, "A", transform=ax.transAxes, fontweight="bold", fontsize=10)

    ax = axes[1]
    generator = np.random.default_rng(seed)
    for index, (variant, color) in enumerate(zip(order, colors)):
        values = np.asarray(
            [100.0 * float(row["weighted_foreground_precision"]) for row in grouped[variant]]
        )
        jitter = generator.uniform(-0.08, 0.08, size=values.size)
        ax.scatter(
            np.full(values.size, index) + jitter,
            values,
            color=color,
            edgecolor="white",
            linewidth=0.35,
            s=24,
            alpha=0.85,
            zorder=2,
        )
        summary = summary_rows[index]
        mean = summary["weighted_foreground_precision_mean"]
        low = summary["weighted_foreground_precision_ci95_low"]
        high = summary["weighted_foreground_precision_ci95_high"]
        ax.errorbar(
            index,
            mean,
            yerr=np.asarray([[mean - low], [high - mean]]),
            fmt="D",
            color=OKABE_ITO["black"],
            markerfacecolor=color,
            markersize=5,
            capsize=3,
            linewidth=1.0,
            zorder=3,
        )
    ax.set_xticks(np.arange(len(order)), labels, rotation=20, ha="right")
    ax.set_ylabel("Weighted pseudo-foreground precision (%)")
    ax.set_ylim(50, 101)
    ax.set_title("Native weighted precision")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(0.0, 1.05, "B", transform=ax.transAxes, fontweight="bold", fontsize=10)

    fig.tight_layout(w_pad=2.2)
    save_figure(fig, comparison_dir / "Figure_S3_ablation_reliability_comparison")


def select_difficulty_cases(metrics):
    ordered = sorted(metrics, key=lambda row: float(row["pseudo_foreground_precision"]))
    return [
        ("Hard", ordered[0]),
        ("Median", ordered[len(ordered) // 2]),
        ("Easy", ordered[-1]),
    ]


def rotate(array):
    return np.rot90(array)


def plot_qualitative_examples(args, analysis_dir):
    metrics = read_csv(analysis_dir / "cross_checkpoint_native_metrics.csv")
    selected = select_difficulty_cases(metrics)
    case_paths = dict(get_spleen_cases(args.data_path, args.dataset))

    trainer_args = make_trainer_args(args)
    trainer = Trainer(trainer_args)
    load_checkpoint_into_trainer(trainer, args.checkpoint)

    figure_rows = []
    manifest_rows = []
    for difficulty, metric_row in selected:
        case_id = metric_row["case_id"]
        with h5py.File(case_paths[case_id], "r") as handle:
            image = handle["image"][:]
            label = handle["label"][:].astype(np.uint8)
        probability, alignment, margin = reconstruct_volume_scores(
            trainer, image, [96, 96, 96], 32, 32
        )
        pseudo, _, _, _, gate, scores = build_scores(
            trainer, probability, alignment, margin
        )
        reliability = scores["Full $R^u$"]
        slice_index = int(label.sum(axis=(1, 2)).argmax())
        figure_rows.append(
            {
                "difficulty": difficulty,
                "case_id": case_id,
                "slice_index": slice_index,
                "image": image[slice_index],
                "label": label[slice_index].astype(bool),
                "pseudo": (pseudo[slice_index] == 1),
                "gate": (gate[slice_index] > 0),
                "reliability": reliability[slice_index],
                "pseudo_precision": 100.0
                * float(metric_row["pseudo_foreground_precision"]),
                "retained_precision": 100.0
                * float(metric_row["retained_foreground_precision"]),
            }
        )
        manifest_rows.append(
            {
                "difficulty": difficulty,
                "case_id": case_id,
                "axial_slice_index": slice_index,
                "pseudo_foreground_precision": metric_row[
                    "pseudo_foreground_precision"
                ],
                "retained_foreground_precision": metric_row[
                    "retained_foreground_precision"
                ],
                "weighted_foreground_precision": metric_row[
                    "weighted_foreground_precision"
                ],
                "retained_coverage": metric_row["foreground_coverage"],
                "image_source": str(case_paths[case_id].resolve()),
                "checkpoint_source": str(Path(args.checkpoint).resolve()),
            }
        )

    write_csv(analysis_dir / "qualitative_case_manifest.csv", manifest_rows)

    fig, axes = plt.subplots(3, 4, figsize=(8.0, 6.2))
    column_titles = ["Image + GT mask", "Teacher pseudo-label", "$R^u$", "Selection outcome"]
    category_colors = [
        "#00000000",
        OKABE_ITO["green"],
        OKABE_ITO["gray"],
        OKABE_ITO["purple"],
        OKABE_ITO["orange"],
    ]
    category_cmap = ListedColormap(category_colors)
    category_norm = BoundaryNorm(np.arange(-0.5, 5.5, 1.0), category_cmap.N)

    reliability_artist = None
    for row_index, row in enumerate(figure_rows):
        image = rotate(row["image"])
        label = rotate(row["label"])
        pseudo = rotate(row["pseudo"])
        gate = rotate(row["gate"])
        reliability = rotate(row["reliability"])
        low, high = np.percentile(image, [1, 99])

        ax = axes[row_index, 0]
        ax.imshow(image, cmap="gray", vmin=low, vmax=high)
        if label.any():
            gt_overlay = np.ma.masked_where(~label, label.astype(float))
            ax.imshow(
                gt_overlay,
                cmap=ListedColormap([OKABE_ITO["sky"]]),
                alpha=0.34,
                vmin=0,
                vmax=1,
            )
            ax.contour(
                label.astype(float), levels=[0.5], colors=["white"], linewidths=2.4
            )
            ax.contour(
                label.astype(float),
                levels=[0.5],
                colors=[OKABE_ITO["sky"]],
                linewidths=1.7,
            )

        ax = axes[row_index, 1]
        ax.imshow(image, cmap="gray", vmin=low, vmax=high)
        pseudo_overlay = np.ma.masked_where(~pseudo, pseudo.astype(float))
        ax.imshow(pseudo_overlay, cmap=ListedColormap([OKABE_ITO["orange"]]), alpha=0.48, vmin=0, vmax=1)
        if label.any():
            ax.contour(
                label.astype(float), levels=[0.5], colors=["white"], linewidths=2.1
            )
            ax.contour(
                label.astype(float),
                levels=[0.5],
                colors=[OKABE_ITO["sky"]],
                linewidths=1.4,
            )

        ax = axes[row_index, 2]
        ax.imshow(image, cmap="gray", vmin=low, vmax=high)
        reliability_masked = np.ma.masked_where(~pseudo, reliability)
        reliability_artist = ax.imshow(
            reliability_masked,
            cmap="cividis",
            vmin=0,
            vmax=1,
            alpha=0.88,
        )

        ax = axes[row_index, 3]
        ax.imshow(image, cmap="gray", vmin=low, vmax=high)
        correct = pseudo & label
        error = pseudo & ~label
        categories = np.zeros_like(pseudo, dtype=np.uint8)
        categories[correct & gate] = 1
        categories[correct & ~gate] = 2
        categories[error & gate] = 3
        categories[error & ~gate] = 4
        categories_masked = np.ma.masked_where(categories == 0, categories)
        ax.imshow(categories_masked, cmap=category_cmap, norm=category_norm, alpha=0.78)

        for column_index in range(4):
            axes[row_index, column_index].set_axis_off()
            if row_index == 0:
                axes[row_index, column_index].set_title(column_titles[column_index], pad=5)
        axes[row_index, 0].text(
            -0.08,
            0.5,
            (
                f"{row['difficulty']}\n{row['case_id']}\n"
                f"{row['pseudo_precision']:.1f}% $\\rightarrow$ "
                f"{row['retained_precision']:.1f}%"
            ),
            transform=axes[row_index, 0].transAxes,
            ha="right",
            va="center",
            fontsize=7.5,
        )

    colorbar_ax = fig.add_axes([0.925, 0.23, 0.012, 0.48])
    colorbar = fig.colorbar(reliability_artist, cax=colorbar_ax)
    colorbar.set_label("Reliability", fontsize=7)
    colorbar.ax.tick_params(labelsize=6)

    legend_handles = [
        Line2D([0], [0], color=OKABE_ITO["sky"], linewidth=2.0, label="GT mask/contour"),
        Patch(facecolor=OKABE_ITO["green"], label="Correct retained"),
        Patch(facecolor=OKABE_ITO["gray"], label="Correct rejected"),
        Patch(facecolor=OKABE_ITO["purple"], label="Error retained"),
        Patch(facecolor=OKABE_ITO["orange"], label="Error rejected"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.015),
        ncol=5,
        frameon=False,
        fontsize=7,
    )
    fig.subplots_adjust(left=0.13, right=0.91, top=0.91, bottom=0.10, wspace=0.04, hspace=0.08)
    save_figure(fig, analysis_dir / "Figure_S2_pseudo_label_reliability")


def main():
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for qualitative 3D inference.")
    analysis_dir = Path(args.analysis_dir)
    required = [
        analysis_dir / "cross_checkpoint_native_metrics.csv",
        analysis_dir / "full_error_rejection_summary.csv",
        analysis_dir / "risk_coverage_curve.csv",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing analysis files:\n" + "\n".join(missing))
    configure_style()
    plot_quantitative_evidence(analysis_dir, args.n_bootstrap, args.seed)
    plot_qualitative_examples(args, analysis_dir)
    if args.comparison_dir is not None:
        comparison_dir = Path(args.comparison_dir)
        if not (comparison_dir / "cross_checkpoint_native_metrics.csv").is_file():
            raise FileNotFoundError(
                f"Missing corrected comparison metrics: {comparison_dir}"
            )
        plot_ablation_comparison(comparison_dir, args.n_bootstrap, args.seed)
    print(f"Reliability figures completed: {analysis_dir.resolve()}")


if __name__ == "__main__":
    main()
