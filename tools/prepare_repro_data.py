import argparse
import json
import urllib.request
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk


BRATS_LIST_URLS = {
    "train": "https://raw.githubusercontent.com/HiLab-git/SSL4MIS/master/data/BraTS2019/train.txt",
    "val": "https://raw.githubusercontent.com/HiLab-git/SSL4MIS/master/data/BraTS2019/val.txt",
    "test": "https://raw.githubusercontent.com/HiLab-git/SSL4MIS/master/data/BraTS2019/test.txt",
}


def strip_nii_gz(name):
    if name.endswith(".nii.gz"):
        return name[:-7]
    return Path(name).stem


def write_lines(path, lines, dry_run=False):
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def download_lines(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        text = response.read().decode("utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]


def validate_h5_list(data_dir, names, suffix, folder):
    missing = []
    for name in names:
        path = data_dir / folder / (name + suffix)
        if not path.exists():
            missing.append(str(path))
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(f"Missing {len(missing)} h5 files under {data_dir}:\n{preview}")


def prepare_pancreas(data_path):
    root = data_path / "Pancreas"
    train = [line.strip() for line in (root / "train.list").read_text().splitlines() if line.strip()]
    test = [line.strip() for line in (root / "test.list").read_text().splitlines() if line.strip()]
    validate_h5_list(root, train + test, "_norm.h5", "Pancreas_h5")
    if len(train) != 62 or len(test) != 20:
        raise RuntimeError(f"Pancreas split should be 62/20, got {len(train)}/{len(test)}")
    return {"train": len(train), "test": len(test), "source": "existing Pancreas train.list/test.list"}


def prepare_brats(data_path, dry_run=False, no_download=False):
    root = data_path / "BraTS2019" / "data"
    splits = {}
    for split, url in BRATS_LIST_URLS.items():
        list_path = root / f"{split}.list"
        if no_download and list_path.exists():
            names = [line.strip() for line in list_path.read_text().splitlines() if line.strip()]
        else:
            names = download_lines(url)
        validate_h5_list(root.parent, names, ".h5", "data")
        write_lines(list_path, names, dry_run=dry_run)
        splits[split] = len(names)
    expected = {"train": 250, "val": 25, "test": 60}
    if splits != expected:
        raise RuntimeError(f"BraTS split should be {expected}, got {splits}")
    return {"train": 250, "val": 25, "test": 60, "source": "SSL4MIS official BraTS2019 lists"}


def crop_to_label_box(image, label, margin):
    coords = np.argwhere(label > 0)
    if coords.size == 0:
        return image, label
    lo = coords.min(axis=0)
    hi = coords.max(axis=0) + 1
    margin = np.asarray(margin, dtype=np.int64)
    lo = np.maximum(lo - margin, 0)
    hi = np.minimum(hi + margin, np.asarray(label.shape))
    slices = tuple(slice(int(lo[i]), int(hi[i])) for i in range(3))
    return image[slices], label[slices]


def normalize_lung_ct(image, clip_range):
    image = np.clip(image.astype(np.float32), clip_range[0], clip_range[1])
    std = float(image.std())
    if std < 1e-6:
        return image - float(image.mean())
    return (image - float(image.mean())) / std


def convert_lung_case(task_root, out_root, case_name, image_rel, label_rel, margin, clip_range, force=False):
    out_path = out_root / "lung_h5" / f"{case_name}.h5"
    if out_path.exists() and not force:
        return out_path

    image_path = task_root / image_rel.replace("./", "")
    label_path = task_root / label_rel.replace("./", "")
    image = sitk.GetArrayFromImage(sitk.ReadImage(str(image_path)))
    label = sitk.GetArrayFromImage(sitk.ReadImage(str(label_path))).astype(np.uint8)
    label = (label > 0).astype(np.uint8)
    image, label = crop_to_label_box(image, label, margin)
    image = normalize_lung_ct(image, clip_range).astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as h5f:
        h5f.create_dataset("image", data=image)
        h5f.create_dataset("label", data=label)
    return out_path


def prepare_lung(data_path, dry_run=False, force=False, skip_convert=False, margin=(32, 64, 64), clip_range=(-1000, 400)):
    task_root = data_path / "Task06_Lung"
    out_root = data_path / "Lung"
    dataset_json = json.loads((task_root / "dataset.json").read_text(encoding="utf-8"))
    cases = []
    for item in dataset_json["training"]:
        image_name = Path(item["image"]).name
        if image_name.startswith("._"):
            continue
        case_name = strip_nii_gz(image_name)
        cases.append((case_name, item["image"], item["label"]))
    if len(cases) != 63:
        raise RuntimeError(f"MSD-Lung labeled cases should be 63, got {len(cases)}")

    train_cases = cases[:48]
    test_cases = cases[48:63]
    write_lines(out_root / "train.list", [case[0] for case in train_cases], dry_run=dry_run)
    write_lines(out_root / "test.list", [case[0] for case in test_cases], dry_run=dry_run)

    if not dry_run and not skip_convert:
        for case_name, image_rel, label_rel in cases:
            convert_lung_case(
                task_root=task_root,
                out_root=out_root,
                case_name=case_name,
                image_rel=image_rel,
                label_rel=label_rel,
                margin=margin,
                clip_range=clip_range,
                force=force,
            )
    if not dry_run:
        validate_h5_list(out_root, [case[0] for case in cases], ".h5", "lung_h5")
    return {
        "train": len(train_cases),
        "test": len(test_cases),
        "source": "Task06_Lung dataset.json first 48 labeled cases for train, last 15 for test",
        "margin_zyx": list(margin),
        "clip_range": list(clip_range),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="./data_3D")
    parser.add_argument("--dataset", choices=["all", "lung"], default="all")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--brats_no_download", action="store_true")
    parser.add_argument("--skip_lung_convert", action="store_true")
    parser.add_argument("--force_lung", action="store_true")
    parser.add_argument("--lung_margin", nargs=3, type=int, default=[32, 64, 64])
    parser.add_argument("--lung_clip", nargs=2, type=float, default=[-1000, 400])
    args = parser.parse_args()

    data_path = Path(args.data_path)
    manifest = {}
    if args.dataset == "all":
        manifest["Pancreas"] = prepare_pancreas(data_path)
        manifest["BraTS2019"] = prepare_brats(
            data_path, dry_run=args.dry_run, no_download=args.brats_no_download,
        )
    manifest["Lung"] = prepare_lung(
        data_path,
        dry_run=args.dry_run,
        force=args.force_lung,
        skip_convert=args.skip_lung_convert,
        margin=tuple(args.lung_margin),
        clip_range=tuple(args.lung_clip),
    )
    if not args.dry_run:
        (data_path / "reproduction_splits.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
