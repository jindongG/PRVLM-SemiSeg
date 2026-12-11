import argparse
import json
import math
import os
import pickle
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
from scipy.ndimage import zoom


def parse_pair(text, cast=float):
    values = [cast(item.strip()) for item in text.split(",")]
    if len(values) != 2:
        raise argparse.ArgumentTypeError("expected two comma-separated values")
    return tuple(values)


def parse_tuple(text, cast=float):
    values = [cast(item.strip()) for item in text.split(",")]
    if len(values) != 3:
        raise argparse.ArgumentTypeError("expected three comma-separated values")
    return tuple(values)


def crop_body(image_zyx, label_zyx, margin_zyx, threshold):
    body = image_zyx > threshold
    coords = np.argwhere(body)
    if coords.size == 0:
        bbox = [0, image_zyx.shape[0], 0, image_zyx.shape[1], 0, image_zyx.shape[2]]
        return image_zyx, label_zyx, bbox

    lo = coords.min(axis=0)
    hi = coords.max(axis=0) + 1
    lo = np.maximum(lo - np.asarray(margin_zyx, dtype=np.int64), 0)
    hi = np.minimum(hi + np.asarray(margin_zyx, dtype=np.int64), image_zyx.shape)

    z0, y0, x0 = lo.tolist()
    z1, y1, x1 = hi.tolist()
    bbox = [int(z0), int(z1), int(y0), int(y1), int(x0), int(x1)]
    return image_zyx[z0:z1, y0:y1, x0:x1], label_zyx[z0:z1, y0:y1, x0:x1], bbox


def normalize_ct(image_zyx, clip_window, body_threshold, eps=1e-6):
    clipped = np.clip(image_zyx, clip_window[0], clip_window[1]).astype(np.float32)
    body = image_zyx > body_threshold
    values = clipped[body]
    if values.size < 100:
        values = clipped.reshape(-1)
    mean = float(values.mean())
    std = float(values.std())
    if std < eps:
        std = 1.0
    normalized = (clipped - mean) / std
    return np.clip(normalized, -5.0, 5.0).astype(np.float32), mean, std


def preprocess_case(task):
    case_id = task["case_id"]
    source_root = Path(task["source_root"])
    output_dir = Path(task["output_dir"])
    target_spacing = task["target_spacing"]
    margin_mm = task["body_margin_mm"]
    clip_window = task["clip_window"]
    body_threshold = task["body_threshold"]
    label_name = task["label_name"]
    force = task["force"]

    case_dir = source_root / case_id
    image_path = case_dir / "imaging.nii.gz"
    label_path = case_dir / label_name
    output_path = output_dir / (case_id + ".h5")

    if output_path.exists() and not force:
        return {"case_id": case_id, "status": "skipped", "path": str(output_path)}

    image_nii = nib.load(str(image_path))
    label_nii = nib.load(str(label_path))
    image_zyx = np.asanyarray(image_nii.dataobj).astype(np.float32)
    label_zyx = np.asanyarray(label_nii.dataobj).astype(np.uint8)

    spacing_zyx = np.asarray(image_nii.header.get_zooms()[:3], dtype=np.float64)
    source_spacing = np.asarray(
        [spacing_zyx[2], spacing_zyx[1], spacing_zyx[0]],
        dtype=np.float64,
    )
    image_xyz = np.ascontiguousarray(image_zyx.transpose(2, 1, 0))
    label_xyz = np.ascontiguousarray(label_zyx.transpose(2, 1, 0))

    target_spacing_array = np.asarray(target_spacing, dtype=np.float64)
    zoom_factors = source_spacing / target_spacing_array

    image_rs_xyz = zoom(image_xyz, zoom_factors, order=1, mode="nearest")
    label_rs_xyz = zoom(label_xyz, zoom_factors, order=0, mode="nearest")

    margin_xyz = [
        int(math.ceil(float(margin_mm[i]) / float(target_spacing[i])))
        for i in range(3)
    ]
    image_xyz, label_xyz, bbox = crop_body(
        image_rs_xyz.astype(np.float32),
        label_rs_xyz.astype(np.uint8),
        margin_zyx=margin_xyz,
        threshold=body_threshold,
    )

    label_bin_xyz = (label_xyz > 0).astype(np.uint8)
    image_norm_xyz, norm_mean, norm_std = normalize_ct(
        image_xyz,
        clip_window=clip_window,
        body_threshold=body_threshold,
    )

    image_out = np.ascontiguousarray(image_norm_xyz)
    label_out = np.ascontiguousarray(label_bin_xyz)
    foreground_voxels = int(label_out.sum())

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp.h5")
    if tmp_path.exists():
        tmp_path.unlink()

    with h5py.File(tmp_path, "w") as h5f:
        h5f.create_dataset("image", data=image_out, compression="gzip", compression_opts=4)
        h5f.create_dataset("label", data=label_out, compression="gzip", compression_opts=4)
        h5f.attrs["case_id"] = case_id
        h5f.attrs["source_image"] = str(image_path)
        h5f.attrs["source_label"] = str(label_path)
        h5f.attrs["source_spacing_xyz"] = json.dumps(source_spacing.tolist())
        h5f.attrs["target_spacing_xyz"] = json.dumps(list(target_spacing))
        h5f.attrs["body_crop_bbox_xyz"] = json.dumps(bbox)
        h5f.attrs["ct_clip_window"] = json.dumps(list(clip_window))
        h5f.attrs["norm_mean"] = norm_mean
        h5f.attrs["norm_std"] = norm_std
        h5f.attrs["foreground_voxels"] = foreground_voxels
    os.replace(str(tmp_path), str(output_path))

    return {
        "case_id": case_id,
        "status": "written",
        "path": str(output_path),
        "shape": list(image_out.shape),
        "foreground_voxels": foreground_voxels,
    }


def load_split(split_path, fold):
    with open(split_path, "rb") as f:
        splits = pickle.load(f)
    if fold < 0 or fold >= len(splits):
        raise ValueError("fold {} out of range for {} folds".format(fold, len(splits)))
    split = splits[fold]
    return {
        "train": list(split["train"]),
        "val": list(split["val"]),
        "test": list(split["test"]),
    }


def write_list(path, items):
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(item + "\n")


def write_split_files(output_root, split, seed):
    output_root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    train_order = list(split["train"])
    rng.shuffle(train_order)

    write_list(output_root / "train.list", train_order)
    write_list(output_root / "val.list", sorted(split["val"]))
    write_list(output_root / "test.list", sorted(split["test"]))

    label_counts = {
        "5": int(round(len(train_order) * 0.05)),
        "10": int(round(len(train_order) * 0.10)),
        "20": int(round(len(train_order) * 0.20)),
        "30": int(round(len(train_order) * 0.30)),
        "40": int(round(len(train_order) * 0.40)),
    }
    for key, count in label_counts.items():
        count = max(1, min(count, len(train_order) - 1))
        write_list(output_root / ("labeled_{}.list".format(key)), train_order[:count])
        write_list(output_root / ("unlabeled_{}.list".format(key)), train_order[count:])

    return train_order, label_counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_root", required=True)
    parser.add_argument("--output_root", default="./data_3D/KiTS_Kidney")
    parser.add_argument("--split_pkl", type=Path, help="Optional trusted legacy split file")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target_spacing", type=lambda x: parse_tuple(x, float), default=(1.5, 1.5, 3.0))
    parser.add_argument("--body_margin_mm", type=lambda x: parse_tuple(x, float), default=(30.0, 30.0, 15.0))
    parser.add_argument("--clip_window", type=lambda x: parse_pair(x, float), default=(-200.0, 300.0))
    parser.add_argument("--body_threshold", type=float, default=-500.0)
    parser.add_argument("--label_name", default="aggregated_MAJ_seg.nii.gz")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_cases", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source_root = Path(args.source_root)
    output_root = Path(args.output_root)
    h5_dir = output_root / "KiTS_Kidney_h5"
    if args.split_pkl is None:
        split = {
            part: (output_root / f"{part}.list").read_text(encoding="utf-8").split()
            for part in ("train", "val", "test")
        }
        train_order = split["train"]
        label_counts = {
            path.stem.removeprefix("labeled_"): len(path.read_text(encoding="utf-8").split())
            for path in output_root.glob("labeled_*.list")
        }
    else:
        split = load_split(args.split_pkl, args.fold)
        train_order, label_counts = write_split_files(output_root, split, args.seed)

    case_ids = sorted(set(split["train"]) | set(split["val"]) | set(split["test"]))
    if args.max_cases > 0:
        case_ids = case_ids[:args.max_cases]
    meta = {
        "name": "KiTS_Kidney",
        "source_root": str(source_root),
        "output_root": str(output_root),
        "h5_dir": str(h5_dir),
        "fold": args.fold,
        "seed": args.seed,
        "target_spacing_xyz": list(args.target_spacing),
        "body_margin_mm_xyz": list(args.body_margin_mm),
        "clip_window": list(args.clip_window),
        "body_threshold": args.body_threshold,
        "label_name": args.label_name,
        "label_rule": "foreground = aggregated_MAJ_seg > 0",
        "split_counts": {key: len(value) for key, value in split.items()},
        "labeled_counts": label_counts,
        "max_cases": args.max_cases,
        "train_order_first_10": train_order[:10],
    }
    with open(output_root / "preprocess_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    tasks = [
        {
            "case_id": case_id,
            "source_root": str(source_root),
            "output_dir": str(h5_dir),
            "target_spacing": args.target_spacing,
            "body_margin_mm": args.body_margin_mm,
            "clip_window": args.clip_window,
            "body_threshold": args.body_threshold,
            "label_name": args.label_name,
            "force": args.force,
        }
        for case_id in case_ids
    ]

    written = 0
    skipped = 0
    failed = 0
    shapes = []
    with ProcessPoolExecutor(max_workers=max(1, args.num_workers)) as executor:
        future_to_case = {executor.submit(preprocess_case, task): task["case_id"] for task in tasks}
        for idx, future in enumerate(as_completed(future_to_case), start=1):
            case_id = future_to_case[future]
            try:
                result = future.result()
            except Exception as exc:
                failed += 1
                print("[{}/{}] {} failed: {}".format(idx, len(tasks), case_id, exc), flush=True)
                continue
            if result["status"] == "written":
                written += 1
                shapes.append(result.get("shape", []))
            else:
                skipped += 1
            print("[{}/{}] {} {}".format(idx, len(tasks), case_id, result["status"]), flush=True)

    if shapes:
        shape_array = np.asarray(shapes, dtype=np.int64)
        meta["processed_shape_min_xyz"] = shape_array.min(axis=0).tolist()
        meta["processed_shape_median_xyz"] = np.median(shape_array, axis=0).astype(int).tolist()
        meta["processed_shape_max_xyz"] = shape_array.max(axis=0).tolist()
    meta["written"] = written
    meta["skipped"] = skipped
    meta["failed"] = failed
    with open(output_root / "preprocess_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if failed:
        raise RuntimeError("{} cases failed".format(failed))
    print("Done. written={}, skipped={}, output={}".format(written, skipped, output_root), flush=True)


if __name__ == "__main__":
    main()
