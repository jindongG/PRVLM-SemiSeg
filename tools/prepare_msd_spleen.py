import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk


CASE_RE = re.compile(r"^spleen_(\d+)\.nii\.gz$")


def strip_nii_gz(name):
    if name.endswith(".nii.gz"):
        return name[:-7]
    return Path(name).stem


def write_lines(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def labeled_count(train_count, percent):
    return max(1, int(np.floor(train_count * percent / 100.0 + 0.5)))


def collect_cases(raw_root):
    dataset_json = raw_root / "dataset.json"
    images_root = raw_root / "imagesTr"
    labels_root = raw_root / "labelsTr"
    if not dataset_json.exists():
        raise FileNotFoundError(f"Missing MSD Spleen dataset.json: {dataset_json}")
    if not images_root.exists() or not labels_root.exists():
        raise FileNotFoundError(f"Expected imagesTr/ and labelsTr/ under {raw_root}")

    metadata = json.loads(dataset_json.read_text(encoding="utf-8"))
    cases = []
    seen = set()
    for item in metadata["training"]:
        image_name = Path(item["image"]).name
        label_name = Path(item["label"]).name
        if image_name.startswith("._") or label_name.startswith("._"):
            continue
        if CASE_RE.match(image_name) is None:
            raise ValueError(f"Unexpected MSD Spleen image name: {image_name}")
        case_name = strip_nii_gz(image_name)
        image_path = images_root / image_name
        label_path = labels_root / label_name
        if not image_path.exists():
            raise FileNotFoundError(f"Missing image for {case_name}: {image_path}")
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label for {case_name}: {label_path}")
        cases.append((case_name, image_path, label_path))
        seen.add(case_name)

    if len(cases) != int(metadata["numTraining"]):
        raise RuntimeError(
            f"MSD Spleen should have {metadata['numTraining']} labeled cases, got {len(cases)}."
        )
    if len(seen) != len(cases):
        raise RuntimeError("Duplicate case names found in MSD Spleen training metadata.")
    return cases


def crop_to_label_box(image, label, margin):
    coords = np.argwhere(label > 0)
    if coords.size == 0:
        raise RuntimeError("Cannot crop MSD Spleen case because label is empty.")

    lo = coords.min(axis=0)
    hi = coords.max(axis=0) + 1
    margin = np.asarray(margin, dtype=np.int64)
    lo = np.maximum(lo - margin, 0)
    hi = np.minimum(hi + margin, np.asarray(label.shape))
    slices = tuple(slice(int(lo[i]), int(hi[i])) for i in range(3))
    return image[slices], label[slices], {"lo": lo.tolist(), "hi": hi.tolist()}


def normalize_ct(image, clip_range):
    image = np.clip(image.astype(np.float32), clip_range[0], clip_range[1])
    std = float(image.std())
    if std < 1e-6:
        return image - float(image.mean())
    return (image - float(image.mean())) / std


def convert_case(case_name, image_path, label_path, out_path, margin, clip_range, force=False):
    image_itk = sitk.ReadImage(str(image_path))
    label_itk = sitk.ReadImage(str(label_path))
    image = sitk.GetArrayFromImage(image_itk)
    raw_label = sitk.GetArrayFromImage(label_itk)
    label = (raw_label > 0).astype(np.uint8)
    if int(label.sum()) == 0:
        raise RuntimeError(f"{label_path.name} has an empty spleen label.")

    image, label, crop_box = crop_to_label_box(image, label, margin)
    image = normalize_ct(image, clip_range).astype(np.float32)

    stats = {
        "shape_zyx": list(raw_label.shape),
        "crop_shape_zyx": list(label.shape),
        "spleen_voxels": int(label.sum()),
        "spacing_xyz": list(image_itk.GetSpacing()),
    }
    if out_path.exists() and not force:
        stats["skipped_existing"] = True
        return None, stats

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as h5f:
        h5f.create_dataset("image", data=image, compression="gzip", compression_opts=4)
        h5f.create_dataset("label", data=label, compression="gzip", compression_opts=4)
        h5f.attrs["source_image"] = image_path.name
        h5f.attrs["source_label"] = label_path.name
        h5f.attrs["source_spacing_xyz"] = list(image_itk.GetSpacing())
        h5f.attrs["label_id"] = 1
        h5f.attrs["organ"] = "spleen"
        h5f.attrs["modality"] = "CT"
        h5f.attrs["array_order"] = "zyx_from_SimpleITK"
        h5f.attrs["margin_zyx"] = list(margin)
        h5f.attrs["clip_range"] = list(clip_range)
        h5f.attrs["normalization"] = "zscore_after_clip_and_crop"
        h5f.attrs["crop_lo_zyx"] = crop_box["lo"]
        h5f.attrs["crop_hi_zyx"] = crop_box["hi"]
    stats["skipped_existing"] = False
    return out_path, stats


def make_fixed_split(case_names, train_count, test_count, labeled_percents):
    if train_count + test_count != len(case_names):
        raise RuntimeError(
            f"MSD Spleen fixed split should consume all cases, got train={train_count}, "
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


def write_split_lists(out_root, split):
    write_lines(out_root / "train.list", split["train"])
    write_lines(out_root / "test.list", split["test"])
    for label_name, label_split in split["labeled_splits"].items():
        prefix = label_name.replace("%", "")
        write_lines(out_root / f"labeled_{prefix}.list", label_split["labeled"])
        write_lines(out_root / f"unlabeled_{prefix}.list", label_split["unlabeled"])


def write_readme(out_root):
    text = """# MSD Spleen

Binary MSD Spleen CT task for this baseline:

- foreground: label 1, spleen
- background: 0
- source: `data_3D/Task09_Spleen/Task09_Spleen/imagesTr` and `labelsTr`
- official `imagesTs` is not used because labels are not public
- converted data: `Spleen_h5/*.h5` with `image` and binary `label`
- split: fixed 33 train / 8 test from labeled training cases
- semi-supervised settings: use `--labeled_num 10`, `20`, `30`, or `40`
- labeled case counts: 10%=3, 20%=7, 30%=10, 40%=13

The baseline uses the first N cases in `train.list` as labeled data.
The `labeled_*.list` and `unlabeled_*.list` files are written for readability.
"""
    (out_root / "README.md").write_text(text, encoding="utf-8")


def prepare_spleen(args):
    data_path = Path(args.data_path)
    raw_root = data_path / args.raw_name
    out_root = data_path / "Spleen"
    h5_root = out_root / "Spleen_h5"

    cases = collect_cases(raw_root)
    case_names = [case[0] for case in cases]
    split = make_fixed_split(case_names, args.train_count, args.test_count, args.labeled_percents)

    converted = []
    skipped = []
    case_stats = {}
    for case_name, image_path, label_path in cases:
        result, stats = convert_case(
            case_name=case_name,
            image_path=image_path,
            label_path=label_path,
            out_path=h5_root / f"{case_name}.h5",
            margin=tuple(args.margin_zyx),
            clip_range=tuple(args.clip_range),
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

    write_split_lists(out_root, split)
    write_readme(out_root)

    spleen_counts = [stats["spleen_voxels"] for stats in case_stats.values()]
    manifest = {
        "dataset": "Spleen",
        "task": "MSD_Spleen_binary",
        "source_root": str(raw_root),
        "output_root": str(out_root),
        "h5_folder": "Spleen_h5",
        "label_mapping": {"background": 0, "spleen": 1},
        "preprocessing": {
            "modality": "CT",
            "array_order": "zyx_from_SimpleITK",
            "crop": "spleen bbox plus margin",
            "margin_zyx": list(args.margin_zyx),
            "clip_range": list(args.clip_range),
            "normalization": "zscore_after_clip_and_crop",
        },
        "split_strategy": {
            "type": "fixed split",
            "counts": {"train": args.train_count, "test": args.test_count},
            "semi_supervised_labeled_percents": list(args.labeled_percents),
            "semi_supervised_labeled_counts": {
                percent: split["labeled_splits"][f"{percent}%"]["labeled_count"]
                for percent in args.labeled_percents
            },
            "case_order": "MSD dataset.json training order",
            "official_imagesTs_used": False,
        },
        "split": split,
        "cases": case_stats,
        "counts": {
            "labeled_cases_seen": len(case_names),
            "converted": len(converted),
            "skipped_existing": len(skipped),
            "spleen_cases": sum(1 for count in spleen_counts if count > 0),
            "spleen_median_voxels": float(np.median(spleen_counts)),
        },
    }
    (out_root / "spleen_split.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="./data_3D")
    parser.add_argument("--raw_name", default="Task09_Spleen/Task09_Spleen")
    parser.add_argument("--train_count", type=int, default=33)
    parser.add_argument("--test_count", type=int, default=8)
    parser.add_argument("--labeled_percents", nargs="+", type=int, default=[10, 20, 30, 40])
    parser.add_argument("--margin_zyx", nargs=3, type=int, default=[16, 32, 32])
    parser.add_argument("--clip_range", nargs=2, type=float, default=[-200, 300])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = prepare_spleen(args)
    print(json.dumps(manifest["counts"], indent=2))
    print(f"Wrote {manifest['output_root']}")


if __name__ == "__main__":
    main()
