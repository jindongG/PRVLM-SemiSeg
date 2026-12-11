import argparse
import json
import shutil
from pathlib import Path

import h5py
import numpy as np


SOURCE_H5_NAME = "mri_norm2.h5"


def write_lines(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def labeled_count(train_count, percent):
    return max(1, int(np.floor(train_count * percent / 100.0 + 0.5)))


def collect_cases(raw_root):
    if not raw_root.exists():
        raise FileNotFoundError(f"Missing LA raw root: {raw_root}")
    cases = []
    for case_dir in sorted(raw_root.iterdir(), key=lambda p: p.name):
        if not case_dir.is_dir():
            continue
        source_h5 = case_dir / SOURCE_H5_NAME
        if not source_h5.exists():
            raise FileNotFoundError(f"Missing {SOURCE_H5_NAME} for LA case {case_dir.name}: {source_h5}")
        cases.append((case_dir.name, source_h5))
    if not cases:
        raise RuntimeError(f"No LA cases found under {raw_root}")
    return cases


def convert_case(case_name, source_h5, out_path, force=False):
    with h5py.File(source_h5, "r") as src:
        if "image" not in src or "label" not in src:
            raise KeyError(f"{source_h5} must contain image and label datasets")
        image = src["image"][:].astype(np.float32)
        label = (src["label"][:] > 0).astype(np.uint8)

    if image.shape != label.shape:
        raise RuntimeError(
            f"Image/label shape mismatch for {case_name}: image={image.shape}, label={label.shape}"
        )
    la_voxels = int(label.sum())
    if la_voxels == 0:
        raise RuntimeError(f"{source_h5} has an empty left atrium label")

    stats = {
        "shape_zyx": list(label.shape),
        "image_min": float(image.min()),
        "image_max": float(image.max()),
        "label_values": [int(v) for v in np.unique(label).tolist()],
        "la_voxels": la_voxels,
    }
    if out_path.exists() and not force:
        stats["skipped_existing"] = True
        return None, stats

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as h5f:
        h5f.create_dataset("image", data=image, compression="gzip", compression_opts=4)
        h5f.create_dataset("label", data=label, compression="gzip", compression_opts=4)
        h5f.attrs["source_file"] = str(source_h5)
        h5f.attrs["label_id"] = 1
        h5f.attrs["organ"] = "left_atrium"
        h5f.attrs["modality"] = "LGE_MRI"
        h5f.attrs["array_order"] = "zyx"
        h5f.attrs["normalization"] = "provided_mri_norm2"
    stats["skipped_existing"] = False
    return out_path, stats


def make_fixed_split(case_names, train_count, test_count, labeled_percents):
    if train_count + test_count != len(case_names):
        raise RuntimeError(
            f"LA fixed split should consume all cases, got train={train_count}, "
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
    text = """# LA

Binary 2018 Utah LA segmentation task for this baseline:

- foreground: label 1, left atrial cavity/endocardium
- background: 0
- source: `data_3D/2018LA_Seg_Training Set/<case>/mri_norm2.h5`
- converted data: `LA_h5/*.h5` with `image` and binary `label`
- split: fixed 80 train / 20 test from the 100 labeled training cases
- semi-supervised settings: use `--labeled_num 5`, `10`, `20`, `30`, or `40`
- labeled case counts: 5%=4, 10%=8, 20%=16, 30%=24, 40%=32

The baseline uses the first N cases in `train.list` as labeled data.
The `labeled_*.list` and `unlabeled_*.list` files are written for readability.
"""
    (out_root / "README.md").write_text(text, encoding="utf-8")


def prepare_la(args):
    data_path = Path(args.data_path)
    raw_root = Path(args.source_root) if args.source_root else data_path / args.raw_name
    out_root = data_path / "LA"
    h5_root = out_root / "LA_h5"

    cases = collect_cases(raw_root)
    case_names = [case[0] for case in cases]
    split = make_fixed_split(case_names, args.train_count, args.test_count, args.labeled_percents)

    converted = []
    skipped = []
    case_stats = {}
    for case_name, source_h5 in cases:
        result, stats = convert_case(
            case_name=case_name,
            source_h5=source_h5,
            out_path=h5_root / f"{case_name}.h5",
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

    la_counts = [stats["la_voxels"] for stats in case_stats.values()]
    manifest = {
        "dataset": "LA",
        "task": "2018_Utah_Left_Atrium_binary",
        "source_root": str(raw_root),
        "output_root": str(out_root),
        "h5_folder": "LA_h5",
        "label_mapping": {"background": 0, "left_atrium": 1},
        "preprocessing": {
            "modality": "LGE_MRI",
            "array_order": "zyx",
            "normalization": "provided_mri_norm2",
            "resampling": "none",
            "crop": "none",
        },
        "split_strategy": {
            "type": "fixed split",
            "counts": {"train": args.train_count, "test": args.test_count},
            "semi_supervised_labeled_percents": list(args.labeled_percents),
            "semi_supervised_labeled_counts": {
                percent: split["labeled_splits"][f"{percent}%"]["labeled_count"]
                for percent in args.labeled_percents
            },
            "case_order": "lexical case directory order",
        },
        "split": split,
        "cases": case_stats,
        "counts": {
            "cases_seen": len(case_names),
            "converted": len(converted),
            "skipped_existing": len(skipped),
            "la_cases": sum(1 for count in la_counts if count > 0),
            "la_median_voxels": float(np.median(la_counts)),
        },
    }
    (out_root / "la_split.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def copy_raw_if_requested(args):
    if not args.copy_raw:
        return
    source_root = Path(args.copy_raw_source or args.source_root or args.raw_name)
    if not source_root.is_absolute():
        source_root = Path(args.data_path).parent / source_root
    target_root = Path(args.data_path) / args.raw_name
    if source_root.resolve() == target_root.resolve():
        return
    if target_root.exists() and not args.force_raw_copy:
        return
    if target_root.exists():
        shutil.rmtree(target_root)
    shutil.copytree(source_root, target_root)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="./data_3D")
    parser.add_argument("--raw_name", default="2018LA_Seg_Training Set")
    parser.add_argument("--source_root", default="")
    parser.add_argument("--train_count", type=int, default=80)
    parser.add_argument("--test_count", type=int, default=20)
    parser.add_argument("--labeled_percents", nargs="+", type=int, default=[5, 10, 20, 30, 40])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--copy_raw", action="store_true")
    parser.add_argument("--copy_raw_source", default="")
    parser.add_argument("--force_raw_copy", action="store_true")
    args = parser.parse_args()

    copy_raw_if_requested(args)
    manifest = prepare_la(args)
    print(json.dumps(manifest["counts"], indent=2))
    print(f"Wrote {manifest['output_root']}")


if __name__ == "__main__":
    main()
