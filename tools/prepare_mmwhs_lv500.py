import argparse
import json
import re
import shutil
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk


CASE_RE = re.compile(r"^(mr_train_\d+)_image\.nii\.gz$")


def write_lines(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def collect_cases(raw_root):
    train_root = raw_root / "mr_train"
    if not train_root.exists():
        raise FileNotFoundError(f"Expected mr_train under {raw_root}")

    cases = []
    for image_path in sorted(train_root.glob("*_image.nii.gz")):
        match = CASE_RE.match(image_path.name)
        if match is None:
            raise ValueError(f"Unexpected MM-WHS image name: {image_path.name}")
        case_name = match.group(1)
        label_path = train_root / f"{case_name}_label.nii.gz"
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label for {image_path.name}: {label_path}")
        cases.append((case_name, image_path, label_path))
    return cases


def crop_to_label_box(image, label, margin):
    coords = np.argwhere(label > 0)
    if coords.size == 0:
        raise RuntimeError("Cannot crop MM-WHS LV500 case because label is empty.")

    lo = coords.min(axis=0)
    hi = coords.max(axis=0) + 1
    margin = np.asarray(margin, dtype=np.int64)
    lo = np.maximum(lo - margin, 0)
    hi = np.minimum(hi + margin, np.asarray(label.shape))
    slices = tuple(slice(int(lo[i]), int(hi[i])) for i in range(3))
    return image[slices], label[slices], {"lo": lo.tolist(), "hi": hi.tolist()}


def normalize_mr(image, percentiles):
    image = image.astype(np.float32)
    nonzero = image > 0
    if not np.any(nonzero):
        return image

    values = image[nonzero]
    lo, hi = np.percentile(values, percentiles)
    clipped = image.copy()
    clipped[nonzero] = np.clip(clipped[nonzero], lo, hi)
    values = clipped[nonzero]
    std = float(values.std())
    if std < 1e-6:
        clipped[nonzero] = clipped[nonzero] - float(values.mean())
    else:
        clipped[nonzero] = (clipped[nonzero] - float(values.mean())) / std
    clipped[~nonzero] = 0.0
    return clipped.astype(np.float32)


def convert_case(case_name, image_path, label_path, out_path, label_id, margin, percentiles, force=False):
    image_itk = sitk.ReadImage(str(image_path))
    label_itk = sitk.ReadImage(str(label_path))
    image = sitk.GetArrayFromImage(image_itk)
    raw_label = sitk.GetArrayFromImage(label_itk)
    label = (raw_label == label_id).astype(np.uint8)
    if int(label.sum()) == 0:
        raise RuntimeError(f"{label_path.name} does not contain label id {label_id}.")

    image, label, crop_box = crop_to_label_box(image, label, margin)
    image = normalize_mr(image, percentiles)

    if out_path.exists() and not force:
        return None, {
            "shape_zyx": list(raw_label.shape),
            "crop_shape_zyx": list(label.shape),
            "lv500_voxels": int(label.sum()),
            "spacing_xyz": list(image_itk.GetSpacing()),
            "skipped_existing": True,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as h5f:
        h5f.create_dataset("image", data=image, compression="gzip", compression_opts=4)
        h5f.create_dataset("label", data=label, compression="gzip", compression_opts=4)
        h5f.attrs["source_image"] = image_path.name
        h5f.attrs["source_label"] = label_path.name
        h5f.attrs["source_spacing_xyz"] = list(image_itk.GetSpacing())
        h5f.attrs["label_id"] = label_id
        h5f.attrs["organ"] = "left ventricular blood cavity"
        h5f.attrs["modality"] = "MR"
        h5f.attrs["array_order"] = "zyx_from_SimpleITK"
        h5f.attrs["margin_zyx"] = list(margin)
        h5f.attrs["normalization"] = "nonzero_percentile_clip_then_zscore"
        h5f.attrs["percentiles"] = list(percentiles)
        h5f.attrs["crop_lo_zyx"] = crop_box["lo"]
        h5f.attrs["crop_hi_zyx"] = crop_box["hi"]

    return out_path, {
        "shape_zyx": list(raw_label.shape),
        "crop_shape_zyx": list(label.shape),
        "lv500_voxels": int(label.sum()),
        "spacing_xyz": list(image_itk.GetSpacing()),
        "skipped_existing": False,
    }


def labeled_count(train_count, percent):
    return max(1, int(np.floor(train_count * percent / 100.0 + 0.5)))


def make_fixed_split(case_names, train_count, test_count, labeled_percents):
    if len(case_names) != 20:
        raise RuntimeError(f"MM-WHS MR train set should have 20 labeled cases, got {len(case_names)}")
    if train_count + test_count != len(case_names):
        raise RuntimeError(
            f"MM-WHS fixed split should consume all cases, got train={train_count}, "
            f"test={test_count}, total={len(case_names)}."
        )

    train = list(case_names[:train_count])
    test = list(case_names[train_count : train_count + test_count])
    labeled_splits = {}
    for percent in labeled_percents:
        count = labeled_count(train_count, percent)
        labeled_splits[f"{percent}%"] = {
            "labeled_count": count,
            "labeled": train[:count],
            "unlabeled": train[count:],
        }
    return {"train": train, "test": test, "labeled_splits": labeled_splits}


def write_fixed_split_lists(out_root, split):
    for old_fold_dir in out_root.glob("fold_*"):
        if old_fold_dir.is_dir():
            shutil.rmtree(old_fold_dir)

    write_lines(out_root / "train.list", split["train"])
    write_lines(out_root / "test.list", split["test"])
    for label_name, label_split in split["labeled_splits"].items():
        prefix = label_name.replace("%", "")
        write_lines(out_root / f"labeled_{prefix}.list", label_split["labeled"])
        write_lines(out_root / f"unlabeled_{prefix}.list", label_split["unlabeled"])


def write_readme(out_root):
    text = """# MM-WHS LV500

Binary MM-WHS MR task for this baseline:

- foreground: label 500, left ventricular blood cavity
- background: all other voxels
- source: `data_3D/MM-WHS 2017 Dataset/mr_train`
- converted data: `MMWHS_h5/*.h5` with `image` and binary `label`
- split: fixed 15 train / 5 test
- semi-supervised settings: use `--labeled_num 10`, `20`, `30`, or `40`
- labeled case counts: 10%=2, 20%=3, 30%=5, 40%=6

The baseline uses the first N cases in `train.list` as labeled data.
The `labeled_*.list` and `unlabeled_*.list` files are written for readability.
"""
    (out_root / "README.md").write_text(text, encoding="utf-8")


def prepare_mmwhs_lv500(args):
    data_path = Path(args.data_path)
    raw_root = data_path / args.raw_name
    out_root = data_path / "MMWHS_LV500"
    h5_root = out_root / "MMWHS_h5"

    cases = collect_cases(raw_root)
    case_names = [case[0] for case in cases]
    split = make_fixed_split(
        case_names=case_names,
        train_count=args.train_count,
        test_count=args.test_count,
        labeled_percents=args.labeled_percents,
    )

    converted = []
    skipped = []
    case_stats = {}
    for case_name, image_path, label_path in cases:
        out_path = h5_root / f"{case_name}.h5"
        result, stats = convert_case(
            case_name=case_name,
            image_path=image_path,
            label_path=label_path,
            out_path=out_path,
            label_id=args.label_id,
            margin=tuple(args.margin_zyx),
            percentiles=tuple(args.percentiles),
            force=args.force,
        )
        case_stats[case_name] = stats
        if result is None:
            skipped.append(case_name)
        else:
            converted.append(case_name)

    missing = [case_name for case_name in case_names if not (h5_root / f"{case_name}.h5").exists()]
    if missing:
        raise FileNotFoundError(f"Missing converted h5 files: {missing[:10]}")

    write_fixed_split_lists(out_root, split)
    write_readme(out_root)

    lv_counts = [stats["lv500_voxels"] for stats in case_stats.values()]
    manifest = {
        "dataset": "MMWHS_LV500",
        "task": "MR_left_ventricular_blood_cavity_binary",
        "source_root": str(raw_root),
        "output_root": str(out_root),
        "h5_folder": "MMWHS_h5",
        "label_mapping": {
            "background": 0,
            "left_ventricular_blood_cavity": 1,
            "mmwhs_lv_blood_cavity_label_id": args.label_id,
        },
        "preprocessing": {
            "modality": "MR",
            "array_order": "zyx_from_SimpleITK",
            "crop": "LV500 bbox plus margin",
            "margin_zyx": list(args.margin_zyx),
            "normalization": "nonzero percentile clip then z-score, zero background kept at 0",
            "percentiles": list(args.percentiles),
        },
        "split_strategy": {
            "type": "fixed split",
            "counts": {"train": args.train_count, "test": args.test_count},
            "semi_supervised_labeled_percents": list(args.labeled_percents),
            "semi_supervised_labeled_counts": {
                percent: split["labeled_splits"][f"{percent}%"]["labeled_count"]
                for percent in args.labeled_percents
            },
            "case_order": "sorted MM-WHS mr_train case names",
        },
        "split": split,
        "cases": case_stats,
        "counts": {
            "labeled_cases_seen": len(case_names),
            "converted": len(converted),
            "skipped_existing": len(skipped),
            "lv500_cases": sum(1 for count in lv_counts if count > 0),
            "lv500_median_voxels": float(np.median(lv_counts)),
        },
    }
    (out_root / "mmwhs_lv500_split.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="./data_3D")
    parser.add_argument("--raw_name", default="MM-WHS 2017 Dataset")
    parser.add_argument("--label_id", type=int, default=500)
    parser.add_argument("--train_count", type=int, default=15)
    parser.add_argument("--test_count", type=int, default=5)
    parser.add_argument("--labeled_percents", nargs="+", type=int, default=[10, 20, 30, 40])
    parser.add_argument("--margin_zyx", nargs=3, type=int, default=[24, 48, 48])
    parser.add_argument("--percentiles", nargs=2, type=float, default=[0.5, 99.5])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = prepare_mmwhs_lv500(args)
    print(json.dumps(manifest["counts"], indent=2))
    print(f"Wrote {manifest['output_root']}")


if __name__ == "__main__":
    main()
