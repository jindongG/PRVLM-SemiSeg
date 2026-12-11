import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.CLIP.clip import clip
from model.CoOp import PromptMaker
from model.MC_CLIP import MC_Clip_3D
from prediction import postprocess_prediction, test_single_case
from utils.prompt_bank import get_prompt_groups


def resolve_root(data_path, dataset):
    if dataset == "/ACDC_LV":
        return os.path.join(data_path, "ACDC")
    if dataset == "/MMWHS_LV500":
        return os.path.join(data_path, "MMWHS_LV500")
    if dataset == "/Spleen":
        return os.path.join(data_path, "Spleen")
    if dataset == "/KiTS_Kidney":
        return os.path.join(data_path, "KiTS_Kidney")
    if dataset == "/LA":
        return os.path.join(data_path, "LA")
    return data_path + dataset


def read_list(path):
    with open(path, "r") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def collect_image_paths(args):
    root_path = resolve_root(args.data_path, args.dataset)
    split = args.split

    if args.dataset == "/Pancreas":
        names = read_list(os.path.join(root_path, split + ".list"))
        return [os.path.join(root_path, "Pancreas_h5", name + "_norm.h5") for name in names]
    if args.dataset == "/Lung":
        names = read_list(os.path.join(root_path, split + ".list"))
        return [os.path.join(root_path, "lung_h5", name + ".h5") for name in names]
    if args.dataset == "/ACDC_LV":
        names = read_list(os.path.join(root_path, split + ".list"))
        return [os.path.join(root_path, "data", name + ".h5") for name in names]
    if args.dataset == "/MMWHS_LV500":
        names = read_list(os.path.join(root_path, split + ".list"))
        return [os.path.join(root_path, "MMWHS_h5", name + ".h5") for name in names]
    if args.dataset == "/Spleen":
        names = read_list(os.path.join(root_path, split + ".list"))
        return [os.path.join(root_path, "Spleen_h5", name + ".h5") for name in names]
    if args.dataset == "/KiTS_Kidney":
        names = read_list(os.path.join(root_path, split + ".list"))
        return [os.path.join(root_path, "KiTS_Kidney_h5", name + ".h5") for name in names]
    if args.dataset == "/LA":
        names = read_list(os.path.join(root_path, split + ".list"))
        return [os.path.join(root_path, "LA_h5", name + ".h5") for name in names]
    if "BraTS" in args.dataset:
        names = read_list(os.path.join(root_path, "data", split + ".list"))
        return [os.path.join(root_path, "data", name + ".h5") for name in names]

    names = read_list(os.path.join(root_path, split + ".list"))
    return [os.path.join(root_path, name, "mri_norm2.h5") for name in names]


def get_stride(dataset):
    if "BraTS2019" in dataset:
        return 64, 64
    if "Pancreas" in dataset:
        return 16, 16
    if "Lung" in dataset:
        return 18, 4
    if "ACDC_LV" in dataset:
        return 32, 8
    if "MMWHS_LV500" in dataset:
        return 32, 16
    if "Spleen" in dataset:
        return 32, 32
    if "KiTS_Kidney" in dataset:
        return 32, 16
    if dataset == "/LA":
        return 32, 16
    return 18, 4


def case_name_from_path(path):
    stem = Path(path).stem
    if stem.endswith("_norm"):
        stem = stem[:-5]
    return stem


def sitk_from_volume(volume, dtype=None, spacing=(1.0, 1.0, 1.0)):
    if dtype is not None:
        volume = volume.astype(dtype)
    # SimpleITK expects z, y, x arrays; project tensors are x, y, z.
    image = sitk.GetImageFromArray(np.transpose(volume, (2, 1, 0)))
    image.SetSpacing(tuple(float(v) for v in spacing))
    image.SetOrigin((0.0, 0.0, 0.0))
    image.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    return image


def save_nii(volume, path, dtype=None, spacing=(1.0, 1.0, 1.0)):
    path = str(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sitk.WriteImage(sitk_from_volume(volume, dtype=dtype, spacing=spacing), path)


def read_spacing(attrs):
    value = attrs.get("target_spacing_xyz")
    if value is None:
        return (1.0, 1.0, 1.0)
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    try:
        spacing = json.loads(value)
    except Exception:
        return (1.0, 1.0, 1.0)
    if len(spacing) != 3:
        return (1.0, 1.0, 1.0)
    return tuple(float(v) for v in spacing)


def normalize_for_display(image_slice):
    lo, hi = np.percentile(image_slice, [1.0, 99.0])
    if hi <= lo:
        return np.zeros_like(image_slice, dtype=np.float32)
    return np.clip((image_slice - lo) / (hi - lo), 0.0, 1.0)


def save_overlay_png(image, label, pred, path):
    mask = (label > 0) | (pred > 0)
    if np.any(mask):
        z = int(np.median(np.argwhere(mask)[:, 2]))
    else:
        z = image.shape[2] // 2

    img = normalize_for_display(image[:, :, z])
    lbl = label[:, :, z] > 0
    prd = pred[:, :, z] > 0

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    panels = [
        ("image + label", lbl, "lime"),
        ("image + pred", prd, "red"),
        ("label green / pred red", None, None),
    ]
    for ax, (title, contour, color) in zip(axes, panels):
        ax.imshow(img.T, cmap="gray", origin="lower")
        ax.set_title(title)
        ax.axis("off")
        if contour is not None and contour.any():
            ax.contour(contour.T, levels=[0.5], colors=[color], linewidths=0.8)
    if lbl.any():
        axes[2].contour(lbl.T, levels=[0.5], colors=["lime"], linewidths=0.8)
    if prd.any():
        axes[2].contour(prd.T, levels=[0.5], colors=["red"], linewidths=0.8)
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def build_model_and_prompt(args):
    clip_model, _ = clip.load("ViT-B/32", device=args.device)
    checkpoint = torch.load(args.model_path, map_location=args.device)

    prompt_mode = args.prompt_mode
    if prompt_mode == "auto":
        prompt_mode = checkpoint.get("prompt_mode", "single")
    prompts = get_prompt_groups(args.dataset, prompt_mode)

    prompt_maker = PromptMaker(
        args=args,
        prompts=prompts,
        clip_model=clip_model,
        n_ctx=args.n_ctx,
    ).to(args.device).eval()
    prompt_maker.prompt_learner.load_state_dict(checkpoint["prompt_dict"])

    model = MC_Clip_3D(
        args=args,
        n_channels=args.in_channels,
        n_classes=args.num_classes,
    ).to(args.device).eval()
    model.load_state_dict(checkpoint["model_dict"])
    return model, prompt_maker, prompt_mode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="./data_3D")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--case", type=str, default="", help="optional case-name substring")
    parser.add_argument("--max_cases", type=int, default=-1)
    parser.add_argument("--in_channels", type=int, default=1)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--patch_size", type=int, nargs=3, default=[96, 96, 96])
    parser.add_argument("--stride_xy", type=int, default=-1)
    parser.add_argument("--stride_z", type=int, default=-1)
    parser.add_argument("--n_ctx", type=int, default=4)
    parser.add_argument("--prompt_mode", type=str, default="auto", choices=["auto", "single", "medical_multi"])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--nms", type=int, default=0)
    parser.add_argument("--decoder", choices=["mean", "first", "second"], default="mean")
    parser.add_argument("--save_prob", action="store_true", default=True)
    parser.add_argument("--no_save_prob", action="store_false", dest="save_prob")
    parser.add_argument("--save_png", action="store_true", default=True)
    parser.add_argument("--no_save_png", action="store_false", dest="save_png")
    args = parser.parse_args()

    model, prompt_maker, prompt_mode = build_model_and_prompt(args)
    image_paths = collect_image_paths(args)
    if args.case:
        image_paths = [p for p in image_paths if args.case in case_name_from_path(p)]
    if args.max_cases > 0:
        image_paths = image_paths[:args.max_cases]
    if not image_paths:
        raise RuntimeError("No cases found for dataset={}, split={}, case={}".format(
            args.dataset,
            args.split,
            args.case,
        ))

    stride_xy, stride_z = get_stride(args.dataset)
    if args.stride_xy > 0:
        stride_xy = args.stride_xy
    if args.stride_z > 0:
        stride_z = args.stride_z

    print("export {} cases, dataset={}, split={}, prompt_mode={}".format(
        len(image_paths),
        args.dataset,
        args.split,
        prompt_mode,
    ))
    print("checkpoint={}".format(args.model_path))

    for image_path in image_paths:
        case_name = case_name_from_path(image_path)
        with h5py.File(image_path, "r") as f:
            image = f["image"][:]
            label = f["label"][:]
            spacing = read_spacing(f.attrs)
        if args.dataset == "/ACDC_LV":
            label = (label == 3).astype(np.uint8)

        pred, score_map = test_single_case(
            model,
            prompt_maker,
            image,
            stride_xy,
            stride_z,
            args.patch_size,
            num_classes=args.num_classes,
            decoder=args.decoder,
        )
        pred = postprocess_prediction(args, pred).astype(np.uint8)

        case_dir = Path(args.output_dir) / case_name
        save_nii(image, case_dir / "image.nii.gz", dtype=np.float32, spacing=spacing)
        save_nii(label, case_dir / "label.nii.gz", dtype=np.uint8, spacing=spacing)
        save_nii(pred, case_dir / "pred.nii.gz", dtype=np.uint8, spacing=spacing)
        if args.save_prob and score_map.shape[0] > 1:
            save_nii(score_map[1], case_dir / "prob_fg.nii.gz", dtype=np.float32, spacing=spacing)
        if args.save_png:
            save_overlay_png(image, label, pred, case_dir / "overlay.png")
        print("saved {}".format(case_dir))


if __name__ == "__main__":
    main()
