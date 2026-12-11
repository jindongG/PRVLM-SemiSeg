"""Offline pseudo-label reliability analysis for PRVLM-SemiSeg checkpoints.

The evaluator never uses ground-truth labels when constructing pseudo-labels or
reliability scores. Ground truth is read only after score construction to
measure whether a score separates correct from incorrect pseudo-labels.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

# Allow direct execution from the repository root without packaging the tools
# directory as a Python module.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from trainer import Trainer


CHECKPOINT_SPECS = (
    ("None", "Model_iter_9309", "none"),
    ("Conf.", "Model_iter_9322", "conf"),
    ("Conf.+Neg.", "Model_iter_9339", "conf_neg"),
    ("Conf.+Align.", "Model_iter_9358", "conf_align"),
    ("Full $R^u$", "Model_iter_9452", "full"),
)
COMPONENT_ORDER = ("Conf.", "Conf.+Align.", "Conf.+Neg.", "Full $R^u$")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate pseudo-label reliability without retraining."
    )
    parser.add_argument("--data_path", default="./data_3D")
    parser.add_argument("--dataset", default="/Spleen")
    parser.add_argument("--checkpoint_dir", default=".")
    parser.add_argument("--checkpoint", type=Path, help="Analyze one full-model checkpoint")
    parser.add_argument(
        "--output_dir", default="./Results/reliability_analysis_spleen"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--patch_size", type=int, nargs=3, default=[96, 96, 96])
    parser.add_argument("--stride_xy", type=int, default=32)
    parser.add_argument("--stride_z", type=int, default=32)
    parser.add_argument("--n_ctx", type=int, default=4)
    parser.add_argument("--prompt_mode", default="medical_multi")
    parser.add_argument("--n_bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=[variant for _, _, variant in CHECKPOINT_SPECS],
        default=None,
        help="Checkpoint variants to evaluate; defaults to all five.",
    )
    return parser.parse_args()


def select_checkpoint_specs(cli_args):
    if cli_args.checkpoint is not None:
        if cli_args.variants not in (None, ["full"]):
            raise ValueError("--checkpoint is for the full model")
        return (("Full $R^u$", str(cli_args.checkpoint.resolve()), "full"),)
    requested = set(cli_args.variants) if cli_args.variants else None
    specs = tuple(
        spec for spec in CHECKPOINT_SPECS if requested is None or spec[2] in requested
    )
    if not specs:
        raise ValueError("At least one checkpoint variant must be selected.")
    return specs


def make_trainer_args(cli_args):
    """Supply every Trainer field used by reliability construction."""
    return SimpleNamespace(
        device=cli_args.device,
        dataset=cli_args.dataset,
        prompt_mode=cli_args.prompt_mode,
        n_ctx=cli_args.n_ctx,
        in_channels=1,
        num_classes=2,
        base_lr=0.01,
        ema_decay=0.99,
        soft_pseudo_temperature=1.0,
        hard_negative_mode="hard",
        hard_negative_margin=0.0,
        hard_negative_fg_conf_thresh=0.60,
        hard_negative_bg_conf_thresh=0.80,
        tur_fg_conf_thresh=0.50,
        tur_bg_conf_thresh=0.70,
        tur_reliability_thresh=0.0,
        tur_bg_to_fg_ratio=3.0,
        tur_bg_fallback_ratio=0.01,
        tur_fg_ce_weight=1.0,
        tur_bg_ce_weight=0.1,
        rtcl_proto_momentum=0.9,
        rtcl_text_alpha=0.5,
        rtcl_temperature=0.2,
        rtcl_fg_weight=2.0,
        rtcl_bg_weight=0.25,
        consistency=0.1,
        consistency_rampup=200.0,
    )


def checkpoint_state(checkpoint):
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a checkpoint dictionary.")
    teacher = checkpoint.get("ema_model_dict", checkpoint.get("model_dict"))
    student = checkpoint.get("student_model_dict", teacher)
    prompt = checkpoint.get("prompt_dict")
    if teacher is None:
        raise KeyError("Missing model_dict/ema_model_dict.")
    if prompt is None:
        raise KeyError("Missing prompt_dict.")
    return teacher, student, prompt


def verify_checkpoints(checkpoint_dir, checkpoint_specs):
    """Fail early on incomplete downloads before allocating GPU memory."""
    verified = OrderedDict()
    for display_name, filename, variant in checkpoint_specs:
        path = Path(checkpoint_dir) / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {path}")
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            teacher, student, prompt = checkpoint_state(checkpoint)
        except Exception as error:
            raise RuntimeError(
                f"{path} cannot be loaded as a complete PyTorch checkpoint. "
                "Re-download it before running the analysis."
            ) from error
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        verified[display_name] = {
            "path": str(path.resolve()),
            "variant": variant,
            "bytes": path.stat().st_size,
            "sha256": digest.hexdigest(),
            "keys": sorted(checkpoint.keys()),
            "teacher_tensors": len(teacher),
            "student_tensors": len(student),
            "prompt_tensors": len(prompt),
        }
    return verified


def load_checkpoint_into_trainer(trainer, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    teacher, student, prompt = checkpoint_state(checkpoint)
    trainer.ema_model.load_state_dict(teacher, strict=True)
    trainer.model.load_state_dict(student, strict=True)
    trainer.prompt_maker.prompt_learner.load_state_dict(prompt, strict=True)
    trainer.model.eval()
    trainer.ema_model.eval()
    trainer.prompt_maker.eval()
    if trainer.negative_prompt_maker is not None:
        trainer.negative_prompt_maker.eval()


def get_spleen_cases(data_path, dataset):
    if dataset != "/Spleen":
        raise ValueError("This evaluator is intentionally scoped to the Spleen ablation.")
    root = Path(data_path) / "Spleen"
    names = [
        line.strip()
        for line in (root / "test.list").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cases = [(name, root / "Spleen_h5" / f"{name}.h5") for name in names]
    missing = [str(path) for _, path in cases if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing H5 test cases:\n" + "\n".join(missing))
    return cases


def patch_coordinates(length, patch, stride):
    n_steps = math.ceil((length - patch) / stride) + 1
    return [min(stride * i, length - patch) for i in range(n_steps)]


def pad_volume(image, patch_size):
    pads = []
    for length, target in zip(image.shape, patch_size):
        total = max(target - length, 0)
        pads.append((total // 2, total - total // 2))
    if any(left or right for left, right in pads):
        return np.pad(image, pads, mode="constant", constant_values=0), pads
    return image, pads


@torch.inference_mode()
def patch_reliability_components(trainer, patch, text_embed, negative_text_embed):
    """Reproduce training-time C, A, and negative-margin computations."""
    student_outputs, student_features = trainer.model(patch, text_embed)
    teacher_outputs, _ = trainer.ema_model(patch, text_embed)

    teacher_prob = 0.5 * (
        F.softmax(teacher_outputs[0], dim=1)
        + F.softmax(teacher_outputs[1], dim=1)
    )
    teacher_prob = teacher_prob / teacher_prob.sum(dim=1, keepdim=True).clamp_min(
        trainer.eps
    )
    _, pseudo = torch.max(teacher_prob, dim=1)

    text_score_1 = trainer.class_text_alignment(
        student_features[0], teacher_prob, text_embed
    )
    text_score_2 = trainer.class_text_alignment(
        student_features[1], teacher_prob, text_embed
    )
    class_text_score = 0.5 * (text_score_1 + text_score_2)
    alignment = trainer.gather_text_score(class_text_score, pseudo)

    margin_1 = trainer.hard_negative_margin_map(
        student_features[0],
        text_embed,
        negative_text_embed,
        teacher_prob.shape[-3:],
    )
    margin_2 = trainer.hard_negative_margin_map(
        student_features[1],
        text_embed,
        negative_text_embed,
        teacher_prob.shape[-3:],
    )
    if margin_1 is None or margin_2 is None:
        raise RuntimeError("Negative prototype margin could not be constructed.")
    margin = 0.5 * (margin_1 + margin_2)

    return teacher_prob, alignment, margin


def reconstruct_volume_scores(trainer, image, patch_size, stride_xy, stride_z):
    """Slide over a held-out volume and average patch-level reliability maps."""
    device = next(trainer.model.parameters()).device
    padded_image, pads = pad_volume(image, patch_size)
    shape = padded_image.shape
    prob_sum = np.zeros((2,) + shape, dtype=np.float32)
    alignment_sum = np.zeros(shape, dtype=np.float32)
    margin_sum = np.zeros(shape, dtype=np.float32)
    count = np.zeros(shape, dtype=np.float32)

    text_embed = trainer.prompt_maker().unsqueeze(0).float()
    negative_text_embed = trainer.negative_prompt_maker().float()

    xs_list = patch_coordinates(shape[0], patch_size[0], stride_xy)
    ys_list = patch_coordinates(shape[1], patch_size[1], stride_xy)
    zs_list = patch_coordinates(shape[2], patch_size[2], stride_z)
    for xs in xs_list:
        for ys in ys_list:
            for zs in zs_list:
                patch = padded_image[
                    xs : xs + patch_size[0],
                    ys : ys + patch_size[1],
                    zs : zs + patch_size[2],
                ]
                patch_tensor = torch.from_numpy(
                    patch[None, None].astype(np.float32, copy=False)
                ).to(device)
                probability, alignment, margin = patch_reliability_components(
                    trainer, patch_tensor, text_embed, negative_text_embed
                )
                prob_sum[
                    :,
                    xs : xs + patch_size[0],
                    ys : ys + patch_size[1],
                    zs : zs + patch_size[2],
                ] += probability.squeeze(0).cpu().numpy()
                alignment_sum[
                    xs : xs + patch_size[0],
                    ys : ys + patch_size[1],
                    zs : zs + patch_size[2],
                ] += alignment.squeeze(0).cpu().numpy()
                margin_sum[
                    xs : xs + patch_size[0],
                    ys : ys + patch_size[1],
                    zs : zs + patch_size[2],
                ] += margin.squeeze(0).cpu().numpy()
                count[
                    xs : xs + patch_size[0],
                    ys : ys + patch_size[1],
                    zs : zs + patch_size[2],
                ] += 1.0

    prob = prob_sum / count[None]
    alignment = alignment_sum / count
    margin = margin_sum / count
    crop = tuple(slice(left, shape[i] - right if right else shape[i]) for i, (left, right) in enumerate(pads))
    return prob[(slice(None),) + crop], alignment[crop], margin[crop]


def build_scores(trainer, probability, alignment, margin):
    """Form the four paper-level reliability variants from the same pseudo-label."""
    confidence = probability.max(axis=0)
    pseudo = probability.argmax(axis=0).astype(np.uint8)
    fg_probability = probability[1]

    confidence_t = torch.from_numpy(confidence[None]).to(trainer.args.device)
    pseudo_t = torch.from_numpy(pseudo[None]).to(trainer.args.device)
    margin_t = torch.from_numpy(margin[None]).to(trainer.args.device)
    fg_prob_t = torch.from_numpy(fg_probability[None]).to(trainer.args.device)

    fg_valid = (
        (pseudo_t > 0)
        & (confidence_t >= trainer.args.hard_negative_fg_conf_thresh)
        & (margin_t >= trainer.args.hard_negative_margin)
    )
    bg_valid = (pseudo_t == 0) & (
        confidence_t >= trainer.args.hard_negative_bg_conf_thresh
    )
    valid = fg_valid | bg_valid
    gate, _ = trainer.cap_background_mask(pseudo_t, valid, fg_prob_t)
    gate = gate.squeeze(0).cpu().numpy().astype(np.float32)

    scores = {
        "Conf.": confidence,
        "Conf.+Align.": confidence * alignment,
        "Conf.+Neg.": confidence * gate,
        "Full $R^u$": confidence * alignment * gate,
    }
    return pseudo, confidence, alignment, margin, gate, scores


def precision(mask, correct):
    count = int(mask.sum())
    if count == 0:
        return float("nan")
    return float(correct[mask].mean())


def weighted_precision(score, correct):
    total = float(score.sum())
    if total <= 0:
        return float("nan")
    return float((score * correct).sum() / total)


def top_fraction_precision(score, correct, fraction):
    if score.size == 0:
        return float("nan")
    count = max(1, int(round(fraction * score.size)))
    count = min(count, score.size)
    indices = np.argpartition(score, -count)[-count:]
    return float(correct[indices].mean())


def canonical_score(variant, scores):
    if variant == "none":
        return np.ones_like(scores["Conf."])
    if variant == "conf":
        return scores["Conf."]
    if variant == "conf_neg":
        return scores["Conf.+Neg."]
    if variant == "conf_align":
        return scores["Conf.+Align."]
    if variant == "full":
        return scores["Full $R^u$"]
    raise ValueError(f"Unknown variant: {variant}")


def canonical_selection(variant, pseudo_positive, confidence, gate):
    if variant in {"conf_neg", "full"}:
        return pseudo_positive & (gate > 0)
    if variant in {"conf", "conf_align"}:
        return pseudo_positive & (confidence >= 0.60)
    return pseudo_positive


def bootstrap_ci(delta, n_bootstrap, seed):
    values = np.asarray(delta, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    generator = np.random.default_rng(seed)
    samples = generator.choice(values, size=(n_bootstrap, values.size), replace=True)
    means = samples.mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_matched_rows(rows, n_bootstrap, seed):
    summaries = []
    for coverage in sorted({row["coverage"] for row in rows}):
        at_coverage = [row for row in rows if row["coverage"] == coverage]
        reference = {
            row["case_id"]: row["foreground_precision"]
            for row in at_coverage
            if row["component"] == "Full $R^u$"
        }
        for component in COMPONENT_ORDER:
            component_rows = [
                row
                for row in at_coverage
                if row["component"] == component
                and np.isfinite(row["foreground_precision"])
            ]
            values = np.asarray(
                [row["foreground_precision"] for row in component_rows], dtype=float
            )
            deltas = [
                reference[row["case_id"]] - row["foreground_precision"]
                for row in component_rows
                if row["case_id"] in reference
            ]
            mean_delta, ci_low, ci_high = bootstrap_ci(
                deltas, n_bootstrap, seed + int(round(coverage * 1000))
            )
            summaries.append(
                {
                    "component": component,
                    "coverage": coverage,
                    "n_cases": int(values.size),
                    "foreground_precision_mean": float(np.nanmean(values)),
                    "foreground_precision_std": float(np.nanstd(values, ddof=1))
                    if values.size > 1
                    else 0.0,
                    "full_minus_component_mean": mean_delta,
                    "full_minus_component_ci95_low": ci_low,
                    "full_minus_component_ci95_high": ci_high,
                }
            )
    return summaries


def summarize_full_error_rejection(native_rows, n_bootstrap, seed):
    full_rows = [row for row in native_rows if row["variant"] == "Full $R^u$"]
    if not full_rows:
        return [], []

    case_rows = []
    retained_deltas = []
    weighted_deltas = []
    totals = {
        "pseudo_voxels": 0.0,
        "retained_voxels": 0.0,
        "errors": 0.0,
        "retained_errors": 0.0,
    }
    for row in full_rows:
        pseudo_voxels = float(row["pseudo_foreground_voxels"])
        retained_voxels = float(row["retained_foreground_voxels"])
        pseudo_precision = float(row["pseudo_foreground_precision"])
        retained_precision = float(row["retained_foreground_precision"])
        weighted_precision_value = float(row["weighted_foreground_precision"])
        errors = pseudo_voxels * (1.0 - pseudo_precision)
        retained_errors = retained_voxels * (1.0 - retained_precision)
        removed_voxels = pseudo_voxels - retained_voxels
        removed_errors = errors - retained_errors
        removed_error_rate = removed_errors / max(removed_voxels, 1.0)
        unfiltered_error_rate = errors / max(pseudo_voxels, 1.0)
        case_rows.append(
            {
                "case_id": row["case_id"],
                "removed_voxel_fraction": removed_voxels / max(pseudo_voxels, 1.0),
                "error_removal_recall": removed_errors / max(errors, 1.0),
                "unfiltered_error_rate": unfiltered_error_rate,
                "removed_error_rate": removed_error_rate,
                "error_enrichment": removed_error_rate
                / max(unfiltered_error_rate, 1e-12),
                "retained_precision_gain": retained_precision - pseudo_precision,
                "weighted_precision_gain": weighted_precision_value
                - pseudo_precision,
            }
        )
        retained_deltas.append(retained_precision - pseudo_precision)
        weighted_deltas.append(weighted_precision_value - pseudo_precision)
        totals["pseudo_voxels"] += pseudo_voxels
        totals["retained_voxels"] += retained_voxels
        totals["errors"] += errors
        totals["retained_errors"] += retained_errors

    retained_mean, retained_low, retained_high = bootstrap_ci(
        retained_deltas, n_bootstrap, seed
    )
    weighted_mean, weighted_low, weighted_high = bootstrap_ci(
        weighted_deltas, n_bootstrap, seed + 1
    )
    removed_voxels = totals["pseudo_voxels"] - totals["retained_voxels"]
    removed_errors = totals["errors"] - totals["retained_errors"]
    pooled_error_rate = totals["errors"] / max(totals["pseudo_voxels"], 1.0)
    pooled_removed_error_rate = removed_errors / max(removed_voxels, 1.0)
    summary_rows = [
        {
            "n_cases": len(full_rows),
            "retained_precision_gain_mean": retained_mean,
            "retained_precision_gain_ci95_low": retained_low,
            "retained_precision_gain_ci95_high": retained_high,
            "weighted_precision_gain_mean": weighted_mean,
            "weighted_precision_gain_ci95_low": weighted_low,
            "weighted_precision_gain_ci95_high": weighted_high,
            "retained_precision_improved_cases": sum(
                value > 0 for value in retained_deltas
            ),
            "weighted_precision_improved_cases": sum(
                value > 0 for value in weighted_deltas
            ),
            "pooled_pseudo_foreground_voxels": int(totals["pseudo_voxels"]),
            "pooled_removed_voxels": int(removed_voxels),
            "pooled_removed_voxel_fraction": removed_voxels
            / max(totals["pseudo_voxels"], 1.0),
            "pooled_pseudo_label_errors": int(round(totals["errors"])),
            "pooled_removed_errors": int(round(removed_errors)),
            "pooled_error_removal_recall": removed_errors
            / max(totals["errors"], 1.0),
            "pooled_unfiltered_error_rate": pooled_error_rate,
            "pooled_removed_error_rate": pooled_removed_error_rate,
            "pooled_error_enrichment": pooled_removed_error_rate
            / max(pooled_error_rate, 1e-12),
        }
    ]
    return case_rows, summary_rows


def make_risk_coverage_curve(full_scores, full_correct):
    full_score = full_scores["Full $R^u$"]
    maximum = float((full_score > 0).mean())
    if maximum <= 0:
        raise RuntimeError("Full reliability score retained no pseudo-positive voxels.")
    minimum = min(0.01, maximum)
    coverage_grid = np.unique(
        np.concatenate(
            [
                np.linspace(minimum, maximum, num=40),
                np.asarray(
                    [value for value in (0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80)
                     if minimum <= value <= maximum]
                ),
            ]
        )
    )
    rows = []
    for coverage in coverage_grid:
        for component in COMPONENT_ORDER:
            selected_precision = top_fraction_precision(
                full_scores[component], full_correct, float(coverage)
            )
            rows.append(
                {
                    "component": component,
                    "coverage": float(coverage),
                    "foreground_precision": selected_precision,
                    "foreground_risk": 1.0 - selected_precision,
                }
            )
    return rows


def save_risk_curve(rows, path):
    plt.figure(figsize=(5.1, 3.6))
    colors = {
        "Conf.": "#6B7280",
        "Conf.+Align.": "#2A9D8F",
        "Conf.+Neg.": "#E76F51",
        "Full $R^u$": "#1D4ED8",
    }
    for component in COMPONENT_ORDER:
        values = [row for row in rows if row["component"] == component]
        plt.plot(
            [100.0 * row["coverage"] for row in values],
            [100.0 * row["foreground_risk"] for row in values],
            marker="o",
            markersize=3,
            linewidth=2,
            label=component,
            color=colors[component],
        )
    plt.xlabel("Retained pseudo-foreground coverage (%)")
    plt.ylabel("Pseudo-label risk (%)")
    plt.grid(alpha=0.25)
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(path.with_suffix(".png"), dpi=300)
    plt.savefig(path.with_suffix(".pdf"))
    plt.close()


def make_native_risk_coverage_rows(score_store, correct_store):
    """Build per-checkpoint curves when the full checkpoint is unavailable."""
    rows = []
    for variant, score_values in score_store.items():
        # The no-reliability control assigns one identical score to every
        # pseudo-positive voxel, so its ranking is arbitrary and has no
        # interpretable risk--coverage curve.
        if variant == "none":
            continue
        scores = np.concatenate(score_values)
        correct = np.concatenate(correct_store[variant]).astype(np.float32)
        maximum = float((scores > 0).mean())
        if maximum <= 0:
            continue
        maximum = min(maximum, 0.25)
        minimum = min(0.01, maximum)
        coverage_grid = np.unique(np.linspace(minimum, maximum, num=20))
        for coverage in coverage_grid:
            precision_value = top_fraction_precision(scores, correct, float(coverage))
            rows.append(
                {
                    "variant": variant,
                    "coverage": float(coverage),
                    "foreground_precision": precision_value,
                    "foreground_risk": 1.0 - precision_value,
                }
            )
    return rows


def save_native_risk_curve(rows, path):
    plt.figure(figsize=(5.1, 3.6))
    colors = {
        "none": "#6B7280",
        "conf": "#2A9D8F",
        "conf_neg": "#E76F51",
        "conf_align": "#1D4ED8",
    }
    labels = {
        "none": "None",
        "conf": "Conf.",
        "conf_neg": "Conf.+Neg.",
        "conf_align": "Conf.+Align.",
    }
    for variant in ["none", "conf", "conf_neg", "conf_align"]:
        values = [row for row in rows if row["variant"] == variant]
        if not values:
            continue
        plt.plot(
            [100.0 * row["coverage"] for row in values],
            [100.0 * row["foreground_risk"] for row in values],
            marker="o",
            markersize=3,
            linewidth=2,
            label=labels[variant],
            color=colors[variant],
        )
    plt.xlabel("Retained pseudo-foreground coverage (%)")
    plt.ylabel("Pseudo-label risk (%)")
    plt.grid(alpha=0.25)
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(path.with_suffix(".png"), dpi=300)
    plt.savefig(path.with_suffix(".pdf"))
    plt.close()


def save_error_rejection_figure(summary_rows, path):
    if not summary_rows:
        return
    summary = summary_rows[0]
    rejected = np.asarray(
        [
            summary["pooled_removed_voxel_fraction"],
            summary["pooled_error_removal_recall"],
        ],
        dtype=float,
    )
    retained = 1.0 - rejected
    labels = ["Pseudo-foreground voxels", "Pseudo-label errors"]
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(4.2, 2.7))
    ax.barh(y, 100.0 * retained, color="#0072B2", label="Retained")
    ax.barh(
        y,
        100.0 * rejected,
        left=100.0 * retained,
        color="#D55E00",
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
            fontsize=8,
            fontweight="bold",
        )
    ax.set_yticks(y, labels)
    ax.set_xlim(0.0, 100.0)
    ax.set_xlabel("Pooled proportion (%)")
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=False,
        fontsize=8,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
    )
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main():
    cli_args = parse_args()
    checkpoint_specs = select_checkpoint_specs(cli_args)
    if not torch.cuda.is_available() and cli_args.device.startswith("cuda"):
        raise RuntimeError("CUDA is required for this 3D checkpoint analysis.")
    torch.manual_seed(cli_args.seed)
    np.random.seed(cli_args.seed)
    torch.backends.cudnn.benchmark = False

    output_dir = Path(cli_args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    verified = verify_checkpoints(cli_args.checkpoint_dir, checkpoint_specs)
    (output_dir / "checkpoint_manifest.json").write_text(
        json.dumps(verified, indent=2), encoding="utf-8"
    )
    hashes = {}
    for display_name, metadata in verified.items():
        hashes.setdefault(metadata["sha256"], []).append(display_name)
    duplicate_checkpoint_groups = [
        names for names in hashes.values() if len(names) > 1
    ]
    for names in duplicate_checkpoint_groups:
        print("WARNING: identical checkpoint files: " + ", ".join(names))

    trainer = Trainer(make_trainer_args(cli_args))
    cases = get_spleen_cases(cli_args.data_path, cli_args.dataset)
    native_rows = []
    full_case_rows = []
    full_score_store = {component: [] for component in COMPONENT_ORDER}
    full_correct_store = []
    native_score_store = {variant: [] for _, _, variant in checkpoint_specs}
    native_correct_store = {variant: [] for _, _, variant in checkpoint_specs}

    for display_name, filename, variant in checkpoint_specs:
        checkpoint_path = Path(cli_args.checkpoint_dir) / filename
        print(f"Loading {display_name}: {checkpoint_path}")
        load_checkpoint_into_trainer(trainer, checkpoint_path)

        for case_id, case_path in cases:
            with h5py.File(case_path, "r") as handle:
                image = handle["image"][:]
            probability, alignment, margin = reconstruct_volume_scores(
                trainer,
                image,
                cli_args.patch_size,
                cli_args.stride_xy,
                cli_args.stride_z,
            )
            pseudo, confidence, _, _, gate, scores = build_scores(
                trainer, probability, alignment, margin
            )
            pseudo_positive = pseudo == 1
            with h5py.File(case_path, "r") as handle:
                correct = handle["label"][:] == 1
            score = canonical_score(variant, scores)
            selected = canonical_selection(
                variant, pseudo_positive, confidence, gate
            )
            predicted_count = int(pseudo_positive.sum())
            selected_count = int(selected.sum())
            native_rows.append(
                {
                    "checkpoint": filename,
                    "variant": display_name,
                    "case_id": case_id,
                    "pseudo_foreground_voxels": predicted_count,
                    "retained_foreground_voxels": selected_count,
                    "foreground_coverage": selected_count / max(predicted_count, 1),
                    "pseudo_foreground_precision": precision(
                        pseudo_positive, correct
                    ),
                    "retained_foreground_precision": precision(selected, correct),
                    "weighted_foreground_precision": weighted_precision(
                        score[pseudo_positive], correct[pseudo_positive]
                    ),
                }
            )
            native_score_store[variant].append(score[pseudo_positive])
            native_correct_store[variant].append(correct[pseudo_positive])

            if variant == "full":
                full_case_rows.append(
                    {
                        "case_id": case_id,
                        "pseudo_positive": pseudo_positive,
                        "correct": correct,
                        "scores": {
                            component: score_map[pseudo_positive]
                            for component, score_map in scores.items()
                        },
                    }
                )
                for component in COMPONENT_ORDER:
                    full_score_store[component].append(scores[component][pseudo_positive])
                full_correct_store.append(correct[pseudo_positive])

    write_csv(output_dir / "cross_checkpoint_native_metrics.csv", native_rows)
    full_rejection_rows, full_rejection_summary = summarize_full_error_rejection(
        native_rows, cli_args.n_bootstrap, cli_args.seed
    )
    write_csv(
        output_dir / "full_error_rejection_per_case.csv", full_rejection_rows
    )
    write_csv(
        output_dir / "full_error_rejection_summary.csv", full_rejection_summary
    )
    save_error_rejection_figure(
        full_rejection_summary, output_dir / "Figure_S1_error_rejection"
    )

    if full_correct_store:
        full_scores = {
            component: np.concatenate(values)
            for component, values in full_score_store.items()
        }
        full_correct = np.concatenate(full_correct_store).astype(np.float32)
        curve_rows = make_risk_coverage_curve(full_scores, full_correct)
        write_csv(output_dir / "risk_coverage_curve.csv", curve_rows)
        save_risk_curve(curve_rows, output_dir / "Figure_S1_risk_coverage")

        max_full_coverage = float((full_scores["Full $R^u$"] > 0).mean())
        matched_coverages = sorted(
            {
                value
                for value in (0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80)
                if value <= max_full_coverage
            }
        )
        if not matched_coverages:
            matched_coverages = [max_full_coverage]
        matched_rows = []
        for case in full_case_rows:
            for coverage in matched_coverages:
                for component in COMPONENT_ORDER:
                    matched_rows.append(
                        {
                            "case_id": case["case_id"],
                            "component": component,
                            "coverage": coverage,
                            "foreground_precision": top_fraction_precision(
                                case["scores"][component],
                                case["correct"][case["pseudo_positive"]],
                                coverage,
                            ),
                        }
                    )
        write_csv(output_dir / "matched_coverage_per_case.csv", matched_rows)
        matched_summary = summarize_matched_rows(
            matched_rows, cli_args.n_bootstrap, cli_args.seed
        )
        write_csv(output_dir / "matched_coverage_summary.csv", matched_summary)
    else:
        native_curve_rows = make_native_risk_coverage_rows(
            native_score_store, native_correct_store
        )
        write_csv(
            output_dir / "native_risk_coverage_curve.csv", native_curve_rows
        )
        save_native_risk_curve(
            native_curve_rows, output_dir / "Figure_S1_native_risk_coverage"
        )

    protocol = {
        "dataset": "MSD-Spleen held-out test set",
        "n_cases": len(cases),
        "ground_truth_usage": (
            "Ground truth labels are not used to construct pseudo-labels, "
            "scores, gates, thresholds, or checkpoints; they are read only "
            "after inference as a diagnostic oracle."
        ),
        "pseudo_label_source": (
            "The EMA teacher averages its two decoder probabilities. "
            "Reliability maps are computed patch-wise with the training-time "
            "operators and stitched using the evaluation sliding-window grid."
        ),
        "risk": "One minus foreground pseudo-label precision.",
        "matched_coverage": (
            "All component scores are ranked on the same full-model "
            "pseudo-positive voxels and evaluated at identical coverage; "
            "this field is not applicable when the full checkpoint is omitted."
        ),
        "selected_variants": [variant for _, _, variant in checkpoint_specs],
        "duplicate_checkpoint_groups": duplicate_checkpoint_groups,
    }
    (output_dir / "analysis_protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    print(f"Reliability analysis completed: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
