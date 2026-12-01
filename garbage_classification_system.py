# -*- coding: utf-8 -*-
"""Local runnable pipeline for Garbage Classification & Detection.

Refactored from the Google Colab notebook export (`Garbage_Classification_System.ipynb`)
so every stage runs cleanly on Windows/Linux/macOS without Colab-only magics,
hardcoded `/content` paths, syntax errors, or exposed credentials.
"""

from __future__ import annotations

import argparse
from collections import Counter
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap
from typing import TYPE_CHECKING
import urllib.request
import zipfile

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
LOCAL_APP_DIR = BASE_DIR / "Waste_Analysis_Computer_Vision-main"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
RUNS_DIR = BASE_DIR / "runs"
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".matplotlib"))

TRASHNET_CLASSES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]

WASTE_RULES = {
    "Plastic bottle cap": {
        "category": "Recyclable Plastic",
        "bin": "Dry Waste Bin",
        "action": "Collect separately and send for plastic recycling.",
    },
    "Clear plastic bottle": {
        "category": "Recyclable Plastic",
        "bin": "Dry Waste Bin",
        "action": "Empty, rinse and send for plastic recycling.",
    },
    "Glass bottle": {
        "category": "Recyclable Glass",
        "bin": "Glass Recycling Bin",
        "action": "Keep separate and send for glass recycling.",
    },
    "Aluminium foil": {
        "category": "Recyclable Metal",
        "bin": "Dry Waste Bin",
        "action": "Clean and send to an appropriate metal recycler.",
    },
    "Battery": {
        "category": "Hazardous Waste",
        "bin": "E-Waste / Battery Collection Bin",
        "action": "Never mix with household waste. Send to an authorized collection point.",
    },
    "Cigarette": {
        "category": "Residual Waste",
        "bin": "Residual Waste Bin",
        "action": "Dispose of only after completely extinguishing.",
    },
    "glass": {
        "category": "Recyclable Glass",
        "bin": "Glass Recycling Bin",
        "action": "Rinse if needed and handle carefully before glass recycling.",
    },
    "plastic": {
        "category": "Recyclable Plastic",
        "bin": "Dry Waste Bin",
        "action": "Empty, rinse, and place separately for plastic recycling.",
    },
    "metal": {
        "category": "Recyclable Metal",
        "bin": "Dry Waste Bin",
        "action": "Clean residue and place in metal/dry recycling.",
    },
    "paper_cardboard": {
        "category": "Recyclable Paper / Cardboard",
        "bin": "Dry Waste / Paper Bin",
        "action": "Keep dry, flatten cardboard, and place in paper recycling.",
    },
    "cardboard": {
        "category": "Recyclable Paper / Cardboard",
        "bin": "Dry Waste / Paper Bin",
        "action": "Keep dry, flatten boxes, and place in paper recycling.",
    },
    "paper": {
        "category": "Recyclable Paper / Cardboard",
        "bin": "Dry Waste / Paper Bin",
        "action": "Keep dry and unsoiled before paper recycling.",
    },
    "household_waste": {
        "category": "Residual / Household Waste",
        "bin": "Residual / General Waste Bin",
        "action": "Mixed or non-recyclable waste; dispose of in general waste.",
    },
    "trash": {
        "category": "Residual / Household Waste",
        "bin": "Residual / General Waste Bin",
        "action": "Non-recyclable waste; dispose of in general waste.",
    },
}

DEFAULT_RULE = {
    "category": "Needs manual verification",
    "bin": "Separate Waste Collection",
    "action": "Check local recycling guidelines before disposal.",
}


def get_device() -> int | str:
    """Return GPU index 0 if CUDA is available, otherwise 'cpu'."""
    if importlib.util.find_spec("torch") is None:
        return "cpu"
    import torch

    return 0 if torch.cuda.is_available() else "cpu"


def lookup_waste_rule(label: str) -> dict[str, str]:
    """Look up segregation category, suggested bin, and action for a class label."""
    if label in WASTE_RULES:
        return WASTE_RULES[label]
    lowered = label.strip().lower()
    for key, rule in WASTE_RULES.items():
        if key.lower() == lowered:
            return rule
    return DEFAULT_RULE


def require_module(module_name: str, install_hint: str) -> None:
    """Ensure an optional third-party package is available before importing it."""
    if importlib.util.find_spec(module_name) is None:
        raise RuntimeError(
            f"Missing optional dependency '{module_name}'. "
            f"Install it with: pip install {install_hint}"
        )


def resolve_local_keras_model(preferred_path: str | None = None) -> Path | None:
    """Locate an optional Colab/TrashNet .keras classification model."""
    if preferred_path:
        p = Path(preferred_path)
        return p if p.exists() else None
    preferred_names = (
        "garbage_classification_model.keras",
        "garbage_classification_model_under20mb.keras",
        "best_garbage_finetuned.keras",
    )
    search_dirs = (MODELS_DIR, LOCAL_APP_DIR, BASE_DIR)
    for folder in search_dirs:
        for name in preferred_names:
            candidate = folder / name
            if candidate.exists():
                return candidate
    for folder in search_dirs:
        if folder.exists():
            matches = sorted(folder.glob("*.keras"))
            if matches:
                return matches[0]
    return None


def resolve_local_yolo_model(preferred_path: str | None = None) -> Path:
    """Find the best available local YOLO .pt weight file."""
    candidates = []
    if preferred_path:
        candidates.append(Path(preferred_path))
    candidates.extend([
        MODELS_DIR / "taco_best.pt",
        RUNS_DIR / "taco" / "garbage_detection" / "weights" / "best.pt",
        LOCAL_APP_DIR / "best.pt",
        BASE_DIR / "best.pt",
    ])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "No YOLO '.pt' weights found. Checked: "
        + ", ".join(str(p) for p in candidates)
    )


def preprocess_image(
    image_path: str | Path,
    img_size: tuple[int, int] = (224, 224),
    blur_kernel: tuple[int, int] = (3, 3),
) -> np.ndarray:
    """Load an image in RGB format, resize it, and apply Gaussian blur."""
    require_module("cv2", "opencv-python-headless")
    import cv2

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Image could not be loaded: {image_path}")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, img_size)
    return cv2.GaussianBlur(resized, blur_kernel, 0)


def extract_image_features(image_path: str | Path) -> dict[str, float | int]:
    """Compute grayscale, Canny edge, brightness, contrast, and sharpness features."""
    require_module("cv2", "opencv-python-headless")
    require_module("numpy", "numpy")
    import cv2
    import numpy as np

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Image could not be loaded: {image_path}")
    resized = cv2.resize(image, (640, 640))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    return {
        "brightness": round(float(np.mean(gray)), 2),
        "contrast": round(float(np.std(gray)), 2),
        "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
        "edge_pixels": int(np.count_nonzero(edges)),
    }


def build_segregation_rows(names_map: dict[int, str], boxes) -> list[dict[str, object]]:
    """Convert YOLO detection/segmentation boxes into report rows with disposal advice."""
    rows: list[dict[str, object]] = []
    if boxes is None or len(boxes) == 0:
        return rows
    for box in boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0]) * 100.0
        obj_name = names_map.get(class_id, f"class_{class_id}")
        rule = lookup_waste_rule(obj_name)
        rows.append({
            "Object": obj_name,
            "Confidence (%)": round(confidence, 2),
            "Category": rule["category"],
            "Suggested Bin": rule["bin"],
            "Recommendation": rule["action"],
        })
    return rows


def export_reports(df: pd.DataFrame, output_dir: Path = REPORTS_DIR) -> tuple[Path, Path]:
    """Save detection results to CSV and PDF (using ReportLab if installed, else Matplotlib)."""
    require_module("pandas", "pandas")
    import pandas as pd

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "waste_report.csv"
    pdf_path = output_dir / "waste_report.pdf"
    df.to_csv(csv_path, index=False)

    if importlib.util.find_spec("reportlab") is not None:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table

        doc = SimpleDocTemplate(str(pdf_path), pagesize=A4)
        styles = getSampleStyleSheet()
        elements = [
            Paragraph("SMART GARBAGE CLASSIFICATION SYSTEM", styles["Title"]),
            Spacer(1, 20),
            Paragraph(f"Total Detection Records: {len(df)}", styles["Heading2"]),
            Spacer(1, 15),
        ]
        table_df = df.head(30) if not df.empty else pd.DataFrame([{"Status": "No objects detected"}])
        table_data = [table_df.columns.tolist()] + table_df.astype(str).values.tolist()
        elements.append(Table(table_data, repeatRows=1))
        doc.build(elements)
    else:
        require_module("matplotlib", "matplotlib")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")
        ax.text(0.03, 0.96, "SMART GARBAGE CLASSIFICATION SYSTEM", fontsize=14, fontweight="bold", va="top")
        ax.text(0.03, 0.91, f"Total Detection Records: {len(df)}", fontsize=10, va="top")
        if not df.empty:
            preview = df.head(20).copy()
            cell_rows = [
                [textwrap.fill(str(val), width=28) for val in row]
                for row in preview.values.tolist()
            ]
            tbl = ax.table(
                cellText=cell_rows,
                colLabels=preview.columns.tolist(),
                loc="upper left",
                bbox=[0.03, 0.08, 0.94, 0.78],
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(7.5)
        else:
            ax.text(0.03, 0.85, "No objects detected.", fontsize=10, va="top")
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
        plt.close(fig)

    return csv_path, pdf_path


def download_and_prepare_trashnet(base_data_dir: Path = DATA_DIR) -> Path:
    """Download TrashNet dataset archive locally if missing and create train/val/test splits."""
    require_module("sklearn", "scikit-learn")
    from sklearn.model_selection import train_test_split

    trashnet_root = base_data_dir / "trashnet"
    zip_path = trashnet_root / "dataset-resized.zip"
    extract_root = trashnet_root / "extracted"
    source_dir = extract_root / "dataset-resized"
    split_dir = base_data_dir / "garbage_dataset"

    if not source_dir.exists():
        trashnet_root.mkdir(parents=True, exist_ok=True)
        if not zip_path.exists():
            url = "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip"
            print(f"Downloading TrashNet dataset from {url}...")
            urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_root)

    if split_dir.exists():
        shutil.rmtree(split_dir)

    for category in TRASHNET_CLASSES:
        files = [
            f for f in (source_dir / category).iterdir()
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        train_files, temp_files = train_test_split(files, test_size=0.30, random_state=42)
        val_files, test_files = train_test_split(temp_files, test_size=0.50, random_state=42)

        for split_name, split_files in [
            ("train", train_files),
            ("validation", val_files),
            ("test", test_files),
        ]:
            dest = split_dir / split_name / category
            dest.mkdir(parents=True, exist_ok=True)
            for file in split_files:
                shutil.copy2(file, dest / file.name)

    return split_dir


def train_trashnet(epochs: int = 20, fine_tune_epochs: int = 10) -> Path:
    """Train and fine-tune MobileNetV2 on TrashNet locally and save `.keras` weights."""
    require_module("tensorflow", "tensorflow")
    require_module("sklearn", "scikit-learn")
    require_module("numpy", "numpy")

    import numpy as np
    import tensorflow as tf
    from sklearn.metrics import classification_report
    from sklearn.utils.class_weight import compute_class_weight
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    split_dir = download_and_prepare_trashnet()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    img_size = (224, 224)
    batch_size = 32
    seed = 42

    train_ds = tf.keras.utils.image_dataset_from_directory(
        split_dir / "train",
        image_size=img_size,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=True,
        seed=seed,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        split_dir / "validation",
        image_size=img_size,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=False,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        split_dir / "test",
        image_size=img_size,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=False,
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)

    autotune = tf.data.AUTOTUNE
    train_labels = np.concatenate([labels.numpy().argmax(axis=1) for _, labels in train_ds])
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_classes),
        y=train_labels,
    )
    class_weights = {i: float(w) for i, w in enumerate(weights)}

    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)
    test_ds = test_ds.prefetch(autotune)

    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.10),
        layers.RandomZoom(0.10),
    ])

    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    x = layers.Lambda(preprocess_input)(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(MODELS_DIR / "best_garbage_model.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=2, min_lr=1e-7
        ),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    fine_tune_callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(MODELS_DIR / "best_garbage_finetuned.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=2
        ),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=fine_tune_epochs,
        class_weight=class_weights,
        callbacks=fine_tune_callbacks,
    )

    test_loss, test_acc = model.evaluate(test_ds)
    print(f"Final Test Loss: {test_loss:.4f} | Final Test Accuracy: {test_acc * 100:.2f}%")

    y_true = np.concatenate([labels.numpy().argmax(axis=1) for _, labels in test_ds])
    y_pred = np.argmax(model.predict(test_ds), axis=1)
    print(classification_report(y_true, y_pred, target_names=class_names))

    final_path = MODELS_DIR / "garbage_classification_model.keras"
    model.save(final_path)
    print(f"Saved model to {final_path}")
    return final_path


def prepare_taco_yolo_dataset(taco_dir: Path, yolo_dir: Path) -> Path:
    """Convert downloaded TACO COCO annotations to YOLO detection dataset format."""
    require_module("sklearn", "scikit-learn")
    import json
    from collections import defaultdict
    import yaml
    from sklearn.model_selection import train_test_split

    data_dir = taco_dir / "data"
    ann_path = data_dir / "annotations.json"
    if not ann_path.exists():
        raise FileNotFoundError(
            f"TACO annotations not found at {ann_path}. "
            "Clone https://github.com/pedropro/TACO.git into data/TACO and run download.py."
        )

    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    categories = sorted(coco["categories"], key=lambda x: x["id"])
    category_map = {cat["id"]: idx for idx, cat in enumerate(categories)}
    class_names = [cat["name"] for cat in categories]

    annotations_by_image = defaultdict(list)
    for ann in coco["annotations"]:
        annotations_by_image[ann["image_id"]].append(ann)

    valid_records = []
    for img in coco["images"]:
        image_path = data_dir / img["file_name"]
        if not image_path.exists():
            continue
        valid_boxes = [
            ann for ann in annotations_by_image[img["id"]]
            if not ann.get("iscrowd", 0)
            and ann["bbox"][2] > 0
            and ann["bbox"][3] > 0
            and ann["category_id"] in category_map
        ]
        if valid_boxes:
            valid_records.append({
                "image": img,
                "path": image_path,
                "annotations": valid_boxes,
            })

    if not valid_records:
        raise RuntimeError(
            "No downloaded TACO images matched annotations.json. "
            "Run TACO/download.py before preparing the YOLO dataset."
        )

    train_records, temp_records = train_test_split(valid_records, test_size=0.20, random_state=42)
    val_records, test_records = train_test_split(temp_records, test_size=0.50, random_state=42)

    if yolo_dir.exists():
        shutil.rmtree(yolo_dir)

    for split in ("train", "val", "test"):
        (yolo_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for split_name, records in [
        ("train", train_records),
        ("val", val_records),
        ("test", test_records),
    ]:
        for record in records:
            img = record["image"]
            image_path = record["path"]
            w_img, h_img = img["width"], img["height"]
            shutil.copy2(image_path, yolo_dir / "images" / split_name / f"{img['id']}{image_path.suffix.lower()}")

            lines = []
            for ann in record["annotations"]:
                x, y, bw, bh = ann["bbox"]
                xc = min(max((x + bw / 2) / w_img, 0.0), 1.0)
                yc = min(max((y + bh / 2) / h_img, 0.0), 1.0)
                wn = min(max(bw / w_img, 0.0), 1.0)
                hn = min(max(bh / h_img, 0.0), 1.0)
                cid = category_map[ann["category_id"]]
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

            with open(yolo_dir / "labels" / split_name / f"{img['id']}.txt", "w", encoding="utf-8") as lf:
                lf.write("\n".join(lines))

    yaml_path = yolo_dir / "data.yaml"
    yaml_data = {
        "path": str(yolo_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(class_names)},
    }
    with open(yaml_path, "w", encoding="utf-8") as yf:
        yaml.safe_dump(yaml_data, yf, sort_keys=False)

    return yaml_path


def train_taco(epochs: int = 50, batch: int = 16) -> Path:
    """Train YOLOv8n on the local TACO YOLO dataset and copy weights to models/taco_best.pt."""
    require_module("ultralytics", "ultralytics")
    from ultralytics import YOLO

    taco_dir = DATA_DIR / "TACO"
    yolo_dir = DATA_DIR / "TACO_YOLO"

    if not taco_dir.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "https://github.com/pedropro/TACO.git", str(taco_dir)],
            check=True,
        )

    taco_data_dir = taco_dir / "data"
    has_images = any(
        p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        for p in taco_data_dir.rglob("*")
    )
    if not has_images and (taco_dir / "download.py").exists():
        print("Downloading TACO images (this may take several minutes)...")
        subprocess.run(
            [sys.executable, "download.py", "--dataset_path", "./data/annotations.json"],
            cwd=str(taco_dir),
            check=True,
        )

    data_yaml = prepare_taco_yolo_dataset(taco_dir, yolo_dir)
    device = get_device()

    model = YOLO("yolov8n.pt")
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=640,
        batch=batch,
        device=device,
        workers=2,
        project=str(RUNS_DIR / "taco"),
        name="garbage_detection",
        exist_ok=True,
    )

    best_weights = RUNS_DIR / "taco" / "garbage_detection" / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Expected trained weights not found at {best_weights}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = MODELS_DIR / "taco_best.pt"
    shutil.copy2(best_weights, target)

    trained_model = YOLO(str(target))
    metrics = trained_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=640,
        batch=batch,
        device=device,
    )
    print(
        f"TACO Test Metrics -> mAP50: {metrics.box.map50:.4f}, "
        f"mAP50-95: {metrics.box.map:.4f}, "
        f"Precision: {metrics.box.mp:.4f}, Recall: {metrics.box.mr:.4f}"
    )
    return target


def predict_image(
    image_path: str,
    model_path: str | None = None,
    conf: float = 0.25,
    export: bool = True,
) -> None:
    """Run local YOLO detection/segmentation, feature extraction, and segregation reporting."""
    require_module("ultralytics", "ultralytics")
    require_module("pandas", "pandas")
    import pandas as pd
    from ultralytics import YOLO

    img_file = Path(image_path)
    if not img_file.exists():
        raise FileNotFoundError(f"Input image not found: {img_file}")

    weights = resolve_local_yolo_model(model_path)
    model = YOLO(str(weights))
    device = get_device()

    results = model.predict(
        source=str(img_file),
        conf=conf,
        device=device,
        verbose=False,
    )
    result = results[0]
    rows = build_segregation_rows(model.names, result.boxes)
    df = pd.DataFrame(rows)
    features = extract_image_features(img_file)

    print(f"Model: {weights}")
    print(f"Image: {img_file}")
    print(f"Total objects detected: {len(df)}")
    if not df.empty:
        print("\nDetected objects:")
        print(df.to_string(index=False))
        counts = Counter(df["Object"])
        print("\nCategory counts:", dict(counts))
        print(f"Average confidence: {df['Confidence (%)'].mean():.2f}%")
    else:
        print("No garbage objects detected at the selected confidence threshold.")

    print(
        "\nImage Quality Analysis -> "
        f"Brightness: {features['brightness']}, Contrast: {features['contrast']}, "
        f"Sharpness: {features['sharpness']}, Edge pixels: {features['edge_pixels']}"
    )

    if export:
        csv_path, pdf_path = export_reports(df)
        print(f"\nSaved reports:\n  CSV: {csv_path}\n  PDF: {pdf_path}")


def print_status() -> None:
    """Check local models, app files, and installed dependencies."""
    print("Garbage Classification System - Local Environment Status")
    print("=" * 58)
    print(f"PyTorch device: {get_device()}")
    print(f"Local Streamlit app: {LOCAL_APP_DIR / 'app.py'} (exists={(LOCAL_APP_DIR / 'app.py').exists()})")
    keras_path = resolve_local_keras_model()
    for label, path in [
        ("YOLO11 segmentation (best.pt)", LOCAL_APP_DIR / "best.pt"),
        ("YOLO11 single-item (single_item_classifier.pt)", LOCAL_APP_DIR / "single_item_classifier.pt"),
        ("TrashNet MobileNetV2 (.keras)", keras_path or (MODELS_DIR / "garbage_classification_model.keras")),
        ("TACO YOLOv8 (taco_best.pt)", MODELS_DIR / "taco_best.pt"),
    ]:
        print(f"  {label}: {'FOUND' if path.exists() else 'missing'} ({path})")

    print("\nInstalled packages:")
    for pkg in ("streamlit", "ultralytics", "torch", "cv2", "pandas", "matplotlib", "tensorflow", "sklearn", "reportlab"):
        installed = importlib.util.find_spec(pkg) is not None
        print(f"  {pkg}: {'yes' if installed else 'no'}")


def launch_streamlit_app(port: int = 8501) -> None:
    """Launch the local Streamlit application cleanly."""
    app_file = LOCAL_APP_DIR / "app.py"
    if not app_file.exists():
        raise FileNotFoundError(f"Streamlit app not found at {app_file}")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_file),
            "--server.port",
            str(port),
        ],
        check=True,
    )


def main() -> None:
    """CLI entry point for status checks, prediction, training, or launching Streamlit."""
    parser = argparse.ArgumentParser(
        description="Local runner for Waste Classification, Detection, and Reporting."
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("status", help="Inspect available local models and dependencies.")

    p_pred = sub.add_parser("predict", help="Run detection/segmentation and generate reports on an image.")
    p_pred.add_argument("image", help="Path to input image.")
    p_pred.add_argument("--model", default=None, help="Optional path to .pt model weights.")
    p_pred.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    p_pred.add_argument("--no-export", action="store_true", help="Skip saving CSV/PDF reports.")

    p_tn = sub.add_parser("train-trashnet", help="Train TrashNet MobileNetV2 classifier locally.")
    p_tn.add_argument("--epochs", type=int, default=20)
    p_tn.add_argument("--fine-tune-epochs", type=int, default=10)

    p_taco = sub.add_parser("train-taco", help="Train YOLOv8n on TACO dataset locally.")
    p_taco.add_argument("--epochs", type=int, default=50)
    p_taco.add_argument("--batch", type=int, default=16)

    p_app = sub.add_parser("app", help="Start the local Streamlit web app.")
    p_app.add_argument("--port", type=int, default=8501)

    args = parser.parse_args()
    if args.command is None or args.command == "status":
        print_status()
    elif args.command == "predict":
        predict_image(args.image, model_path=args.model, conf=args.conf, export=not args.no_export)
    elif args.command == "train-trashnet":
        train_trashnet(epochs=args.epochs, fine_tune_epochs=args.fine_tune_epochs)
    elif args.command == "train-taco":
        train_taco(epochs=args.epochs, batch=args.batch)
    elif args.command == "app":
        launch_streamlit_app(port=args.port)


if __name__ == "__main__":
    main()
