
import json
import hashlib
import xml.etree.ElementTree as ET

from pathlib import Path
from collections import Counter
from datetime import datetime

import cv2
import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

NEU_PATH = ROOT / "dataset" / "NEU-DET"
MVTEC_PATH = ROOT / "dataset" / "mvtec_ad"

REPORT_PATH = ROOT / "reports" / "dataset_analysis"
REPORT_PATH.mkdir(parents=True, exist_ok=True)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

NEU_CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]

SELECTED_CATEGORIES = [
    "bottle",
    "grid",
    "metal_nut"
]


def get_images(folder):

    return sorted(
        path for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )


def read_image(path):

    return cv2.imread(str(path), cv2.IMREAD_COLOR)


def image_hash(image):

    digest = hashlib.sha256()

    digest.update(str(image.shape).encode())
    digest.update(image.tobytes())

    return digest.hexdigest()


def normalize_class(name):

    return (
        name.strip()
        .lower()
        .replace(" ", "_")
    )


def analyze_neu():

    print("\n" + "=" * 65)
    print("ANALYZING NEU-DET DATASET")
    print("=" * 65)

    report = {
        "splits": {},
        "total_images": 0,
        "valid_images": 0,
        "valid_boxes": 0,
        "corrupted_images": [],
        "missing_annotations": [],
        "invalid_annotations": [],
        "duplicates": [],
        "cross_split_duplicates": []
    }

    seen = {}

    for split in ["train", "validation"]:

        image_dir = NEU_PATH / split / "images"
        annotation_dir = NEU_PATH / split / "annotations"

        if not image_dir.exists():
            raise FileNotFoundError(image_dir)

        images = get_images(image_dir)

        annotations = {}

        for xml_file in annotation_dir.rglob("*.xml"):
            annotations.setdefault(
                xml_file.stem, []
            ).append(xml_file)

        classes = Counter()
        box_classes = Counter()
        resolutions = Counter()

        for path in tqdm(images, desc=f"NEU {split}"):

            report["total_images"] += 1

            image = read_image(path)

            if image is None:
                report["corrupted_images"].append(str(path))
                continue

            report["valid_images"] += 1

            height, width = image.shape[:2]

            classes[path.parent.name] += 1
            resolutions[f"{width}x{height}"] += 1

            digest = image_hash(image)

            if digest in seen:

                previous = seen[digest]

                duplicate = {
                    "original": previous["path"],
                    "duplicate": str(path)
                }

                report["duplicates"].append(duplicate)

                if previous["split"] != split:
                    report["cross_split_duplicates"].append(
                        duplicate
                    )

            else:

                seen[digest] = {
                    "path": str(path),
                    "split": split
                }

            matches = annotations.get(path.stem, [])

            if not matches:

                report["missing_annotations"].append(str(path))
                continue

            if len(matches) != 1:

                report["invalid_annotations"].append({
                    "file": str(path),
                    "error": "Ambiguous annotation filename"
                })

                continue

            xml_path = matches[0]

            try:

                root = ET.parse(xml_path).getroot()

                xml_width = int(root.findtext("size/width"))
                xml_height = int(root.findtext("size/height"))

                if (xml_width, xml_height) != (width, height):
                    raise ValueError("XML image size mismatch")

                objects = root.findall("object")

                if not objects:
                    raise ValueError("No annotated objects")

                for obj in objects:

                    label = normalize_class(
                        obj.findtext("name", "")
                    )

                    if label not in NEU_CLASSES:
                        raise ValueError(
                            f"Unknown class: {label}"
                        )

                    box = obj.find("bndbox")

                    if box is None:
                        raise ValueError("Missing bounding box")

                    xmin = float(box.findtext("xmin"))
                    ymin = float(box.findtext("ymin"))
                    xmax = float(box.findtext("xmax"))
                    ymax = float(box.findtext("ymax"))

                    valid = (
                        0 <= xmin < xmax <= width
                        and 0 <= ymin < ymax <= height
                    )

                    if not valid:
                        raise ValueError(
                            "Bounding box outside image"
                        )

                    box_classes[label] += 1
                    report["valid_boxes"] += 1

            except Exception as error:

                report["invalid_annotations"].append({
                    "file": str(xml_path),
                    "error": str(error)
                })

        report["splits"][split] = {
            "images": len(images),
            "class_distribution": dict(classes),
            "box_distribution": dict(box_classes),
            "resolutions": dict(resolutions)
        }

        print(f"\n{split.upper()} IMAGES: {len(images)}")

        for name, count in sorted(classes.items()):
            print(f"  {name}: {count}")

    return report


def analyze_mvtec():

    print("\n" + "=" * 65)
    print("ANALYZING MVTEC AD DATASET")
    print("=" * 65)

    report = {
        "categories": {},
        "total_images": 0,
        "valid_images": 0,
        "total_masks": 0,
        "valid_masks": 0,
        "corrupted_images": [],
        "missing_masks": [],
        "invalid_masks": [],
        "duplicates": [],
        "cross_split_duplicates": []
    }

    for category in sorted(MVTEC_PATH.iterdir()):

        if not category.is_dir():
            continue

        if not (category / "train").exists():
            continue

        train_images = get_images(category / "train")
        test_images = get_images(category / "test")

        defect_counts = Counter()
        resolutions = Counter()
        seen = {}

        good_test = 0
        defective_test = 0

        for split, images in [
            ("train", train_images),
            ("test", test_images)
        ]:

            for path in tqdm(
                images,
                desc=f"{category.name} {split}"
            ):

                report["total_images"] += 1

                defect_type = path.parent.name

                if split == "test":

                    defect_counts[defect_type] += 1

                    if defect_type == "good":
                        good_test += 1
                    else:
                        defective_test += 1

                image = read_image(path)

                if image is None:

                    report["corrupted_images"].append(
                        str(path)
                    )

                    continue

                report["valid_images"] += 1

                height, width = image.shape[:2]

                resolutions[f"{width}x{height}"] += 1

                digest = image_hash(image)

                if digest in seen:

                    previous = seen[digest]

                    duplicate = {
                        "original": previous["path"],
                        "duplicate": str(path)
                    }

                    report["duplicates"].append(duplicate)

                    if previous["split"] != split:
                        report["cross_split_duplicates"].append(
                            duplicate
                        )

                else:

                    seen[digest] = {
                        "path": str(path),
                        "split": split
                    }

                if split != "test" or defect_type == "good":
                    continue

                mask_path = (
                    category
                    / "ground_truth"
                    / defect_type
                    / f"{path.stem}_mask.png"
                )

                if not mask_path.exists():

                    report["missing_masks"].append(
                        str(mask_path)
                    )

                    continue

                report["total_masks"] += 1

                mask = cv2.imread(
                    str(mask_path),
                    cv2.IMREAD_GRAYSCALE
                )

                if (
                    mask is None
                    or mask.shape != (height, width)
                    or not np.any(mask > 0)
                ):

                    report["invalid_masks"].append(
                        str(mask_path)
                    )

                else:

                    report["valid_masks"] += 1

        report["categories"][category.name] = {
            "train_images": len(train_images),
            "test_images": len(test_images),
            "good_test_images": good_test,
            "defective_test_images": defective_test,
            "defect_distribution": dict(defect_counts),
            "resolutions": dict(resolutions),
            "selected_for_training": (
                category.name in SELECTED_CATEGORIES
            )
        }

        print(
            f"\n{category.name.upper()}: "
            f"Train={len(train_images)}, "
            f"Test={len(test_images)}, "
            f"Defective={defective_test}"
        )

    return report


def generate_charts(neu, mvtec):

    plt.style.use("dark_background")

    # NEU class distribution

    x = np.arange(len(NEU_CLASSES))

    train = neu["splits"]["train"]["class_distribution"]
    val = neu["splits"]["validation"]["class_distribution"]

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(
        x - 0.2,
        [train.get(name, 0) for name in NEU_CLASSES],
        width=0.4,
        color="#22d3ee",
        label="Training"
    )

    ax.bar(
        x + 0.2,
        [val.get(name, 0) for name in NEU_CLASSES],
        width=0.4,
        color="#a78bfa",
        label="Validation"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(NEU_CLASSES, rotation=20)
    ax.set_title("InspectIQ AI - NEU-DET Class Distribution")
    ax.set_ylabel("Number of Images")
    ax.legend()
    ax.grid(axis="y", alpha=0.15)

    fig.tight_layout()

    fig.savefig(
        REPORT_PATH / "neu_class_distribution.png",
        dpi=150
    )

    plt.close(fig)

    # MVTec category distribution

    categories = list(mvtec["categories"])

    x = np.arange(len(categories))

    fig, ax = plt.subplots(figsize=(15, 7))

    ax.bar(
        x,
        [
            mvtec["categories"][name]["train_images"]
            for name in categories
        ],
        color="#22d3ee",
        label="Training"
    )

    ax.bar(
        x,
        [
            mvtec["categories"][name]["test_images"]
            for name in categories
        ],
        bottom=[
            mvtec["categories"][name]["train_images"]
            for name in categories
        ],
        color="#f59e0b",
        label="Testing"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=45)
    ax.set_title("InspectIQ AI - MVTec AD Distribution")
    ax.set_ylabel("Number of Images")
    ax.legend()
    ax.grid(axis="y", alpha=0.15)

    fig.tight_layout()

    fig.savefig(
        REPORT_PATH / "mvtec_category_distribution.png",
        dpi=150
    )

    plt.close(fig)

    # Selected category quality distribution

    selected = [
        name for name in SELECTED_CATEGORIES
        if name in mvtec["categories"]
    ]

    x = np.arange(len(selected))

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        x - 0.2,
        [
            mvtec["categories"][name]["good_test_images"]
            for name in selected
        ],
        width=0.4,
        color="#22c55e",
        label="Good"
    )

    ax.bar(
        x + 0.2,
        [
            mvtec["categories"][name]["defective_test_images"]
            for name in selected
        ],
        width=0.4,
        color="#ef4444",
        label="Defective"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(selected)
    ax.set_title("Selected Categories - Test Image Distribution")
    ax.set_ylabel("Number of Images")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        REPORT_PATH / "selected_category_distribution.png",
        dpi=150
    )

    plt.close(fig)


def main():

    print("=" * 65)
    print("    INSPECTIQ AI PRO - DATASET INTELLIGENCE ENGINE")
    print("=" * 65)

    if not NEU_PATH.exists():
        raise FileNotFoundError(NEU_PATH)

    if not MVTEC_PATH.exists():
        raise FileNotFoundError(MVTEC_PATH)

    neu = analyze_neu()
    mvtec = analyze_mvtec()

    generate_charts(neu, mvtec)

    report = {
        "project": "InspectIQ AI Pro",
        "generated_at": datetime.now().isoformat(),
        "selected_categories": SELECTED_CATEGORIES,
        "neu_det": neu,
        "mvtec_ad": mvtec
    }

    report_file = REPORT_PATH / "dataset_report.json"

    with open(report_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print("FINAL DATASET ANALYSIS")
    print("=" * 65)

    print("\n[NEU-DET]")

    print("Total Images:", neu["total_images"])
    print("Valid Images:", neu["valid_images"])
    print("Valid Bounding Boxes:", neu["valid_boxes"])
    print("Corrupted Images:", len(neu["corrupted_images"]))
    print("Missing Annotations:", len(neu["missing_annotations"]))
    print("Invalid Annotations:", len(neu["invalid_annotations"]))
    print("Duplicate Images:", len(neu["duplicates"]))
    print("Cross-Split Duplicates:",
          len(neu["cross_split_duplicates"]))

    print("\n[MVTEC AD]")

    print("Total Categories:", len(mvtec["categories"]))
    print("Total Images:", mvtec["total_images"])
    print("Valid Images:", mvtec["valid_images"])
    print("Valid Masks:", mvtec["valid_masks"])
    print("Corrupted Images:", len(mvtec["corrupted_images"]))
    print("Missing Masks:", len(mvtec["missing_masks"]))
    print("Invalid Masks:", len(mvtec["invalid_masks"]))
    print("Duplicate Images:", len(mvtec["duplicates"]))
    print("Cross-Split Duplicates:",
          len(mvtec["cross_split_duplicates"]))

    print("\n[GENERATED REPORTS]")

    for path in sorted(REPORT_PATH.iterdir()):
        print(path.name)

    print("\nDATASET ANALYSIS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
