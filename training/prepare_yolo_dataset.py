
import json
import hashlib
import shutil
import math
import xml.etree.ElementTree as ET

from pathlib import Path
from collections import Counter

import cv2
import yaml

from tqdm import tqdm
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "dataset" / "NEU-DET"
OUTPUT = ROOT / "dataset" / "neu_yolo"

REPORT_DIR = ROOT / "reports" / "dataset_analysis"

SEED = 42

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}


def get_images(folder):

    return sorted(
        path for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )


def get_hash(image):

    digest = hashlib.sha256()

    digest.update(str(image.shape).encode())
    digest.update(image.tobytes())

    return digest.hexdigest()


def convert_annotation(xml_path, width, height):

    root = ET.parse(xml_path).getroot()

    xml_width = int(root.findtext("size/width"))
    xml_height = int(root.findtext("size/height"))

    if (xml_width, xml_height) != (width, height):
        raise ValueError("Image size mismatch")

    labels = []

    for obj in root.findall("object"):

        name = (
            obj.findtext("name", "")
            .strip()
            .lower()
            .replace(" ", "_")
        )

        if name not in CLASSES:
            raise ValueError(f"Unknown class: {name}")

        class_id = CLASSES.index(name)

        box = obj.find("bndbox")

        if box is None:
            raise ValueError("Missing bounding box")

        xmin = float(box.findtext("xmin"))
        ymin = float(box.findtext("ymin"))
        xmax = float(box.findtext("xmax"))
        ymax = float(box.findtext("ymax"))

        if not all(
            math.isfinite(v)
            for v in [xmin, ymin, xmax, ymax]
        ):
            raise ValueError("Non-finite bounding box")

        if not (
            0 <= xmin < xmax <= width
            and 0 <= ymin < ymax <= height
        ):
            raise ValueError("Invalid bounding box")

        # Convert to normalized YOLO coordinates

        x_center = ((xmin + xmax) / 2) / width
        y_center = ((ymin + ymax) / 2) / height

        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height

        labels.append(
            f"{class_id} "
            f"{x_center:.8f} "
            f"{y_center:.8f} "
            f"{box_width:.8f} "
            f"{box_height:.8f}"
        )

    if not labels:
        raise ValueError("No valid objects")

    return labels


def collect_samples(split, seen, skipped):

    image_dir = SOURCE / split / "images"
    annotation_dir = SOURCE / split / "annotations"

    annotations = {}

    for path in annotation_dir.rglob("*.xml"):

        annotations.setdefault(
            path.stem, []
        ).append(path)

    samples = []

    for path in tqdm(
        get_images(image_dir),
        desc=f"Processing {split}"
    ):

        try:

            image = cv2.imread(str(path))

            if image is None:
                raise ValueError("Corrupted image")

            category = path.parent.name

            if category not in CLASSES:
                raise ValueError("Unknown folder class")

            matches = annotations.get(path.stem, [])

            if len(matches) != 1:
                raise ValueError(
                    "Missing or ambiguous annotation"
                )

            height, width = image.shape[:2]

            labels = convert_annotation(
                matches[0],
                width,
                height
            )

            digest = get_hash(image)

            if digest in seen:

                raise ValueError(
                    f"Duplicate of {seen[digest]}"
                )

            seen[digest] = str(path)

            samples.append({
                "image": path,
                "category": category,
                "labels": labels,
                "hash": digest,
                "original_split": split
            })

        except Exception as error:

            skipped.append({
                "image": str(path),
                "reason": str(error)
            })

    return samples


def create_structure():

    if OUTPUT.exists():

        if any(OUTPUT.iterdir()):

            raise RuntimeError(
                "neu_yolo already contains files. "
                "Move or rename it before rebuilding."
            )

    for split in ["train", "val", "test"]:

        (OUTPUT / "images" / split).mkdir(
            parents=True,
            exist_ok=True
        )

        (OUTPUT / "labels" / split).mkdir(
            parents=True,
            exist_ok=True
        )


def save_split(samples, split):

    image_dir = OUTPUT / "images" / split
    label_dir = OUTPUT / "labels" / split

    class_counts = Counter()
    box_counts = Counter()

    manifest = []

    for index, sample in enumerate(
        tqdm(samples, desc=f"Saving {split}")
    ):

        source = sample["image"]

        filename = (
            f"{sample['category']}_{index:05d}"
        )

        image_path = (
            image_dir / f"{filename}{source.suffix.lower()}"
        )

        label_path = label_dir / f"{filename}.txt"

        shutil.copy2(source, image_path)

        label_path.write_text(
            "\n".join(sample["labels"]) + "\n",
            encoding="utf-8"
        )

        class_counts[sample["category"]] += 1

        for label in sample["labels"]:

            class_id = int(label.split()[0])

            box_counts[CLASSES[class_id]] += 1

        manifest.append({
            "source": str(source.relative_to(ROOT)),
            "image": str(image_path.relative_to(ROOT)),
            "label": str(label_path.relative_to(ROOT)),
            "sha256": sample["hash"],
            "split": split,
            "original_split": sample["original_split"]
        })

    return {
        "images": len(samples),
        "bounding_boxes": sum(box_counts.values()),
        "class_distribution": dict(class_counts),
        "box_distribution": dict(box_counts)
    }, manifest


def validate_splits(splits):

    hashes = {
        name: {sample["hash"] for sample in samples}
        for name, samples in splits.items()
    }

    pairs = [
        ("train", "val"),
        ("train", "test"),
        ("val", "test")
    ]

    for first, second in pairs:

        overlap = hashes[first] & hashes[second]

        if overlap:

            raise RuntimeError(
                f"Data leakage: {first} and {second}"
            )

    print("\nCross-split duplicate check: PASSED")


def create_yaml():

    config = {
        "path": OUTPUT.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASSES),
        "names": {
            index: name
            for index, name in enumerate(CLASSES)
        }
    }

    yaml_path = OUTPUT / "data.yaml"

    with open(
        yaml_path,
        "w",
        encoding="utf-8"
    ) as file:

        yaml.safe_dump(
            config,
            file,
            sort_keys=False
        )

    return yaml_path


def main():

    print("=" * 65)
    print("INSPECTIQ AI PRO - YOLO DATASET ENGINEERING")
    print("=" * 65)

    seen = {}
    skipped = []

    # Preserve the original validation set for testing.
    # Process it first to prioritize held-out samples.

    test_samples = collect_samples(
        "validation",
        seen,
        skipped
    )

    development_samples = collect_samples(
        "train",
        seen,
        skipped
    )

    # Split original training data into train and val.

    train_samples, val_samples = train_test_split(
        development_samples,
        test_size=0.125,
        random_state=SEED,
        stratify=[
            sample["category"]
            for sample in development_samples
        ]
    )

    splits = {
        "train": train_samples,
        "val": val_samples,
        "test": test_samples
    }

    validate_splits(splits)

    create_structure()

    report = {
        "project": "InspectIQ AI Pro",
        "random_seed": SEED,
        "classes": CLASSES,
        "splits": {},
        "skipped": skipped
    }

    manifest = []

    for name, samples in splits.items():

        stats, records = save_split(samples, name)

        report["splits"][name] = stats

        manifest.extend(records)

    yaml_path = create_yaml()

    report["total_images"] = sum(
        len(samples)
        for samples in splits.values()
    )

    report["skipped_images"] = len(skipped)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        REPORT_DIR / "yolo_dataset_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    with open(
        REPORT_DIR / "dataset_manifest.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(manifest, file, indent=4)

    print("\n" + "=" * 65)
    print("FINAL YOLO DATASET SUMMARY")
    print("=" * 65)

    for name, stats in report["splits"].items():

        print(f"\n{name.upper()}")

        print("Images:", stats["images"])
        print("Bounding boxes:", stats["bounding_boxes"])

        for category, count in sorted(
            stats["class_distribution"].items()
        ):

            print(f"  {category}: {count}")

    print("\nTotal valid images:", report["total_images"])
    print("Skipped images:", len(skipped))

    for item in skipped:

        print("\nSkipped:", item["image"])
        print("Reason:", item["reason"])

    print("\nData leakage check: PASSED")
    print("YOLO configuration:", yaml_path)

    print("\nDATASET PREPARATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
