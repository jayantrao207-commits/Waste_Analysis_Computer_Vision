# Import standard utilities for counting, module detection, memory buffers, and paths
from collections import Counter
import importlib.util
import io
import os
from pathlib import Path
import textwrap

BASE_DIR = Path(__file__).resolve().parent
PARENT_DIR = BASE_DIR.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(PARENT_DIR / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(PARENT_DIR / ".matplotlib"))

# Import OpenCV and Matplotlib for image feature extraction and PDF/chart rendering
import cv2
import matplotlib.pyplot as plt

# Import NumPy and Pandas for arrays and report tables
import numpy as np
import pandas as pd

# Import PIL for opening uploaded images
from PIL import Image

# Import Streamlit for creating the web application
import streamlit as st

# Import PyTorch and Ultralytics YOLO for model inference
import torch
from ultralytics import YOLO


# Runtime device selection (BASE_DIR and PARENT_DIR defined above)
DEVICE = 0 if torch.cuda.is_available() else "cpu"


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Waste Classification & Segmentation",
    page_icon="♻️",
    layout="wide",
)


# =========================================================
# CLASS NAMES & SEGREGATION RULES
# =========================================================

SEGMENTATION_CLASSES = [
    "glass",
    "household_waste",
    "metal",
    "paper_cardboard",
    "plastic",
]

CLASSIFICATION_CLASSES = [
    "glass",
    "household_waste",
    "metal",
    "paper_cardboard",
    "plastic",
]

TRASHNET_CLASSES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]

WASTE_SEGREGATION_GUIDE = {
    "glass": (
        "Recyclable Glass",
        "Glass Recycling Bin",
        "Rinse if needed and handle carefully before glass recycling.",
    ),
    "glass bottle": (
        "Recyclable Glass",
        "Glass Recycling Bin",
        "Keep separate and send for glass recycling.",
    ),
    "glass jar": (
        "Recyclable Glass",
        "Glass Recycling Bin",
        "Rinse jar and place in glass recycling.",
    ),
    "glass cup": (
        "Recyclable Glass",
        "Glass Recycling Bin",
        "Check local glass sorting rules before disposal.",
    ),
    "broken glass": (
        "Glass / Sharp Waste",
        "Wrapped Glass Disposal",
        "Wrap safely in newspaper/cardboard before disposal.",
    ),
    "plastic": (
        "Recyclable Plastic",
        "Dry Waste Bin",
        "Empty, rinse, and collect separately for plastic recycling.",
    ),
    "clear plastic bottle": (
        "Recyclable Plastic",
        "Dry Waste Bin",
        "Empty, rinse, and send for plastic recycling.",
    ),
    "other plastic bottle": (
        "Recyclable Plastic",
        "Dry Waste Bin",
        "Empty, rinse, and send for plastic recycling.",
    ),
    "plastic bottle cap": (
        "Recyclable Plastic",
        "Dry Waste Bin",
        "Collect separately and send for plastic recycling.",
    ),
    "metal": (
        "Recyclable Metal",
        "Dry Waste Bin",
        "Clean food residue and send for metal recycling.",
    ),
    "aluminium foil": (
        "Recyclable Metal",
        "Dry Waste Bin",
        "Clean and send to an appropriate metal recycler.",
    ),
    "drink can": (
        "Recyclable Metal",
        "Dry Waste Bin",
        "Empty, crush if allowed, and place in metal recycling.",
    ),
    "food can": (
        "Recyclable Metal",
        "Dry Waste Bin",
        "Rinse can thoroughly and place in metal recycling.",
    ),
    "paper_cardboard": (
        "Recyclable Paper / Cardboard",
        "Dry Waste / Paper Bin",
        "Keep dry, flatten boxes, and place in paper/cardboard recycling.",
    ),
    "cardboard": (
        "Recyclable Paper / Cardboard",
        "Dry Waste / Paper Bin",
        "Keep dry, flatten boxes, and send for cardboard recycling.",
    ),
    "paper": (
        "Recyclable Paper / Cardboard",
        "Dry Waste / Paper Bin",
        "Keep clean and dry before placing in paper recycling.",
    ),
    "household_waste": (
        "Residual / Household Waste",
        "Residual / General Waste Bin",
        "Mixed or non-recyclable waste; dispose of in general household waste.",
    ),
    "trash": (
        "Residual / Household Waste",
        "Residual / General Waste Bin",
        "Non-recyclable waste; dispose of in general waste.",
    ),
    "battery": (
        "Hazardous Waste",
        "E-Waste / Battery Collection Bin",
        "Never mix with household waste. Send to an authorized collection point.",
    ),
    "cigarette": (
        "Residual Waste",
        "Residual Waste Bin",
        "Dispose of only after completely extinguishing.",
    ),
}


def get_waste_guidance(label: str) -> tuple[str, str, str]:
    """Return (Category, Suggested Bin, Recommendation) for a predicted waste label."""
    normalized = label.strip().lower()
    if normalized in WASTE_SEGREGATION_GUIDE:
        return WASTE_SEGREGATION_GUIDE[normalized]
    if "battery" in normalized:
        return WASTE_SEGREGATION_GUIDE["battery"]
    if any(k in normalized for k in ("plastic", "bottle cap", "tupperware", "wrapper", "straw")):
        return WASTE_SEGREGATION_GUIDE["plastic"]
    if "glass" in normalized:
        return WASTE_SEGREGATION_GUIDE["glass"]
    if any(k in normalized for k in ("metal", "aluminium", "foil", "can", "pop tab", "aerosol")):
        return WASTE_SEGREGATION_GUIDE["metal"]
    if any(k in normalized for k in ("paper", "cardboard", "carton", "pizza box", "tissues")):
        return WASTE_SEGREGATION_GUIDE["paper_cardboard"]
    if any(k in normalized for k in ("food", "household", "trash", "litter", "styrofoam", "foam")):
        return WASTE_SEGREGATION_GUIDE["household_waste"]
    return (
        "Needs manual verification",
        "Appropriate Designated Bin",
        "Follow local waste disposal and recycling guidelines.",
    )


# =========================================================
# MODEL DISCOVERY & LOADING
# =========================================================

def discover_detection_models() -> dict[str, Path]:
    """Discover available local YOLO detection/segmentation weights."""
    candidates = [
        ("YOLO11 Waste Pile Segmentation (best.pt)", BASE_DIR / "best.pt"),
        ("TACO YOLOv8 Detector (taco_best.pt)", PARENT_DIR / "models" / "taco_best.pt"),
        ("TACO YOLOv8 Detector (runs best.pt)", PARENT_DIR / "runs" / "taco" / "garbage_detection" / "weights" / "best.pt"),
    ]
    found = {label: path for label, path in candidates if path.exists()}
    known_paths = {p.resolve() for p in found.values()}
    known_paths.add((BASE_DIR / "single_item_classifier.pt").resolve())
    for folder in (BASE_DIR, PARENT_DIR / "models", PARENT_DIR):
        if folder.exists():
            for pt_file in sorted(folder.glob("*.pt")):
                if pt_file.resolve() not in known_paths:
                    found[f"Custom YOLO Model ({pt_file.name})"] = pt_file
                    known_paths.add(pt_file.resolve())
    return found


def discover_keras_classifier() -> Path | None:
    """Locate an optional Colab-trained Keras classifier file (.keras)."""
    preferred_names = (
        "garbage_classification_model.keras",
        "garbage_classification_model_under20mb.keras",
        "best_garbage_finetuned.keras",
    )
    search_dirs = (BASE_DIR, PARENT_DIR / "models", PARENT_DIR)
    for folder in search_dirs:
        for name in preferred_names:
            path = folder / name
            if path.exists():
                return path
    for folder in search_dirs:
        if folder.exists():
            matches = sorted(folder.glob("*.keras"))
            if matches:
                return matches[0]
    return None


HAS_TENSORFLOW = importlib.util.find_spec("tensorflow") is not None


@st.cache_resource
def load_yolo_model(model_path: str):
    """Load and cache an Ultralytics YOLO model from disk."""
    return YOLO(model_path)


@st.cache_resource
def load_keras_model(model_path: str):
    """Load and cache an optional Keras MobileNetV2 classifier."""
    import tensorflow as tf
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    try:
        return tf.keras.models.load_model(
            model_path,
            custom_objects={"preprocess_input": preprocess_input},
            compile=False,
            safe_mode=False,
        )
    except TypeError:
        return tf.keras.models.load_model(
            model_path,
            custom_objects={"preprocess_input": preprocess_input},
            compile=False,
        )


# =========================================================
# IMAGE PREPROCESSING, FEATURE EXTRACTION & REPORTS
# =========================================================

def preprocess_colab_blur(
    image_rgb: np.ndarray,
    size: tuple[int, int],
    kernel: tuple[int, int],
) -> np.ndarray:
    """Resize an RGB image and apply Gaussian blur matching the Colab pipeline."""
    resized = cv2.resize(image_rgb, size)
    return cv2.GaussianBlur(resized, kernel, 0)


def extract_image_features(image_rgb: np.ndarray) -> tuple[dict[str, float | int], np.ndarray, np.ndarray, np.ndarray]:
    """Extract grayscale, Canny edges, resized BGR image, and image quality statistics."""
    bgr = cv2.cvtColor(cv2.resize(image_rgb, (640, 640)), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    stats = {
        "brightness": round(float(np.mean(gray)), 2),
        "contrast": round(float(np.std(gray)), 2),
        "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
        "edge_pixels": int(np.count_nonzero(edges)),
    }
    return stats, gray, edges, bgr


def render_image_quality_expander(image_rgb: np.ndarray) -> None:
    """Render Colab-style image quality metrics and OpenCV feature plots."""
    stats, gray, edges, bgr = extract_image_features(image_rgb)
    with st.expander("Image Feature Extraction & Quality Analysis"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Brightness", stats["brightness"])
        c2.metric("Contrast", stats["contrast"])
        c3.metric("Sharpness", stats["sharpness"])
        c4.metric("Edge Pixels", stats["edge_pixels"])

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].imshow(gray, cmap="gray")
        axes[0].set_title("Grayscale Image")
        axes[0].axis("off")

        axes[1].imshow(edges, cmap="gray")
        axes[1].set_title("Canny Edge Detection")
        axes[1].axis("off")

        for idx, color in enumerate(("b", "g", "r")):
            hist = cv2.calcHist([bgr], [idx], None, [256], [0, 256])
            axes[2].plot(hist, color=color)
        axes[2].set_title("Color Histogram (BGR)")
        axes[2].set_xlabel("Pixel Intensity")

        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)


def build_report_row(obj_name: str, confidence_pct: float) -> dict[str, object]:
    """Build a standardized report table row with waste segregation guidance."""
    cat, bin_name, rec = get_waste_guidance(obj_name)
    return {
        "Object": obj_name,
        "Confidence (%)": round(confidence_pct, 2),
        "Category": cat,
        "Suggested Bin": bin_name,
        "Recommendation": rec,
    }


def build_pdf_report_bytes(
    title: str,
    summary_lines: list[str],
    df: pd.DataFrame,
) -> bytes:
    """Render a concise PDF report in memory using Matplotlib's PDF backend."""
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis("off")
    ax.text(0.03, 0.96, title, fontsize=14, fontweight="bold", va="top")

    y_pos = 0.90
    for line in summary_lines:
        ax.text(0.03, y_pos, line, fontsize=10, va="top")
        y_pos -= 0.04

    if not df.empty:
        preview = df.head(20)
        cell_rows = [
            [textwrap.fill(str(val), width=28) for val in row]
            for row in preview.values.tolist()
        ]
        table_top = max(y_pos - 0.02, 0.25)
        tbl = ax.table(
            cellText=cell_rows,
            colLabels=preview.columns.tolist(),
            loc="upper left",
            bbox=[0.03, 0.06, 0.94, table_top - 0.06],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.5)

    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def render_report_downloads(
    df: pd.DataFrame,
    title: str,
    summary_lines: list[str],
    csv_filename: str,
    pdf_filename: str,
    key_prefix: str,
) -> None:
    """Display CSV and PDF download buttons for a generated report DataFrame."""
    col_csv, col_pdf = st.columns(2)
    with col_csv:
        st.download_button(
            "Download CSV Report",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=csv_filename,
            mime="text/csv",
            key=f"{key_prefix}_csv",
        )
    with col_pdf:
        pdf_bytes = build_pdf_report_bytes(title, summary_lines, df)
        st.download_button(
            "Download PDF Report",
            data=pdf_bytes,
            file_name=pdf_filename,
            mime="application/pdf",
            key=f"{key_prefix}_pdf",
        )


# =========================================================
# VALIDATE REQUIRED LOCAL WEIGHTS
# =========================================================

segmentation_models = discover_detection_models()
classifier_pt_path = BASE_DIR / "single_item_classifier.pt"
keras_model_path = discover_keras_classifier()

if not segmentation_models or not classifier_pt_path.exists():
    st.error(
        "Required YOLO model weights were not found next to app.py "
        f"({BASE_DIR}). Ensure 'best.pt' and 'single_item_classifier.pt' exist."
    )
    st.stop()


# =========================================================
# TITLE & SIDEBAR
# =========================================================

st.title("♻️ Waste Classification & Segmentation")
st.write(
    "Classify individual waste items or segment, detect, count, and generate "
    "segregation reports for mixed waste piles."
)

st.sidebar.header("⚙️ Settings")

mode = st.sidebar.radio(
    "Select Prediction Mode",
    [
        "Single Item",
        "Waste Pile",
    ],
)

apply_blur = st.sidebar.checkbox(
    "Apply Gaussian Blur Preprocessing",
    value=False,
    help="Applies the Colab OpenCV resize + Gaussian blur stage before visualization/inference.",
)

show_quality_analysis = st.sidebar.checkbox(
    "Show Image Quality & Feature Analysis",
    value=True,
    help="Computes grayscale, Canny edges, color histogram, brightness, contrast, and sharpness.",
)


# =========================================================
# SINGLE ITEM MODE
# =========================================================

if mode == "Single Item":

    st.header("📷 Single Waste Item")
    st.write("Upload an image containing one waste item.")
    st.info(
        "Examples: plastic bottle, metal can, glass bottle, "
        "paper/cardboard, or household waste."
    )

    classifier_options = []
    if keras_model_path is not None and HAS_TENSORFLOW:
        classifier_options.append(f"Colab TrashNet MobileNetV2 ({keras_model_path.name})")
    classifier_options.append("YOLO11 Single-Item Classifier (single_item_classifier.pt)")

    if keras_model_path is not None and not HAS_TENSORFLOW:
        st.sidebar.info(
            f"Detected `{keras_model_path.name}`, but TensorFlow is not installed in `venv`. "
            "Run `venv\\Scripts\\python.exe -m pip install tensorflow` to enable it."
        )

    selected_cls = st.sidebar.selectbox("Classification Model", classifier_options)

    uploaded_file = st.file_uploader(
        "Upload a single waste item",
        type=["jpg", "jpeg", "png", "webp"],
        key="single_item_uploader",
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        image_rgb = np.array(image)
        processed_rgb = preprocess_colab_blur(image_rgb, (224, 224), (3, 3)) if apply_blur else image_rgb

        if apply_blur:
            c_orig, c_prep = st.columns(2)
            with c_orig:
                st.subheader("Original Image")
                st.image(image, width="stretch")
            with c_prep:
                st.subheader("Preprocessed Image (224x224 + Gaussian Blur)")
                st.image(processed_rgb, width="stretch")
        else:
            st.subheader("Uploaded Image")
            st.image(image, width="stretch")

        if st.button("🔍 Classify Waste Item", type="primary"):
            if "MobileNetV2" in selected_cls and keras_model_path is not None:
                keras_model = load_keras_model(str(keras_model_path))
                resized = cv2.resize(processed_rgb, (224, 224))
                batch_input = np.expand_dims(resized.astype(np.float32), axis=0)
                probs = keras_model.predict(batch_input, verbose=0)[0]
                sorted_ids = np.argsort(probs)[::-1]
                ranked_probs = [
                    (TRASHNET_CLASSES[idx] if idx < len(TRASHNET_CLASSES) else f"class_{idx}", float(probs[idx]))
                    for idx in sorted_ids
                ]
                model_label = "TrashNet MobileNetV2"
            else:
                classification_model = load_yolo_model(str(classifier_pt_path))
                results = classification_model.predict(
                    source=processed_rgb,
                    imgsz=224,
                    device=DEVICE,
                    verbose=False,
                )
                result = results[0]
                top5_ids = result.probs.top5
                top5_confs = result.probs.top5conf.cpu().numpy()
                names_map = classification_model.names or {
                    i: name for i, name in enumerate(CLASSIFICATION_CLASSES)
                }
                ranked_probs = [
                    (names_map.get(int(cid), f"class_{int(cid)}"), float(conf))
                    for cid, conf in zip(top5_ids, top5_confs)
                ]
                model_label = "YOLO11s-cls"

            predicted_class, predicted_confidence = ranked_probs[0]
            category, suggested_bin, recommendation = get_waste_guidance(predicted_class)

            st.subheader("Prediction")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Waste Class", predicted_class)
            col2.metric("Confidence", f"{predicted_confidence * 100:.2f}%")
            col3.metric("Suggested Bin", suggested_bin)
            col4.metric("Model", model_label)

            st.success(f"**{category}** — {recommendation}")

            st.subheader("Prediction Probabilities")
            prob_rows = []
            for class_name, confidence_value in ranked_probs:
                st.write(f"**{class_name}** — {confidence_value * 100:.2f}%")
                st.progress(min(max(confidence_value, 0.0), 1.0))
                prob_rows.append(build_report_row(class_name, confidence_value * 100.0))

            report_df = pd.DataFrame(prob_rows)
            render_report_downloads(
                df=report_df,
                title="SINGLE-ITEM WASTE CLASSIFICATION REPORT",
                summary_lines=[
                    f"Image: {uploaded_file.name}",
                    f"Model: {model_label}",
                    f"Top Prediction: {predicted_class} ({predicted_confidence * 100:.2f}%)",
                    f"Suggested Bin: {suggested_bin}",
                ],
                csv_filename="single_item_waste_report.csv",
                pdf_filename="single_item_waste_report.pdf",
                key_prefix="single_item",
            )

        if show_quality_analysis:
            render_image_quality_expander(image_rgb)


# =========================================================
# WASTE PILE MODE
# =========================================================

else:

    st.header("🗑️ Waste Pile")
    st.write(
        "Upload an image containing multiple waste items. "
        "The model will detect/segment objects, count categories, "
        "and generate a waste segregation report."
    )

    selected_seg_label = st.sidebar.selectbox(
        "Detection / Segmentation Model",
        list(segmentation_models.keys()),
    )
    segmentation_model = load_yolo_model(str(segmentation_models[selected_seg_label]))

    confidence = st.sidebar.slider(
        "Detection Confidence",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
    )

    image_size = st.sidebar.selectbox(
        "Inference Image Size",
        [640, 768, 960],
        index=0,
    )

    uploaded_files = st.file_uploader(
        "Upload waste pile image(s)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="pile_uploader",
    )

    if uploaded_files:
        for file_idx, uploaded_file in enumerate(uploaded_files):
            st.subheader(f"📷 {uploaded_file.name}")

            image = Image.open(uploaded_file).convert("RGB")
            image_array = np.array(image)
            infer_array = preprocess_colab_blur(image_array, (640, 640), (5, 5)) if apply_blur else image_array

            results = segmentation_model.predict(
                source=infer_array,
                conf=confidence,
                imgsz=image_size,
                device=DEVICE,
                verbose=False,
            )
            result = results[0]

            col1, col2 = st.columns(2)
            with col1:
                st.write("### Original" if not apply_blur else "### Preprocessed (640x640 + Blur)")
                st.image(image if not apply_blur else infer_array, width="stretch")

            with col2:
                st.write("### Detection / Segmentation")
                annotated_image = np.ascontiguousarray(result.plot()[:, :, ::-1])
                st.image(annotated_image, width="stretch")

            if result.boxes is not None and len(result.boxes) > 0:
                names_map = segmentation_model.names or {
                    i: name for i, name in enumerate(SEGMENTATION_CLASSES)
                }
                rows = [
                    build_report_row(
                        names_map.get(int(box.cls[0]), f"class_{int(box.cls[0])}"),
                        float(box.conf[0]) * 100.0,
                    )
                    for box in result.boxes
                ]

                df = pd.DataFrame(rows)
                counts = Counter(df["Object"])
                most_common_obj, most_common_count = counts.most_common(1)[0]
                avg_conf = round(float(df["Confidence (%)"].mean()), 2)

                st.subheader("Detection Analytics")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total Detected Items", len(df))
                m2.metric("Unique Categories", len(counts))
                m3.metric("Avg Confidence", f"{avg_conf:.2f}%")
                m4.metric("Most Frequent", f"{most_common_obj} ({most_common_count})")

                count_items = list(counts.items())
                for start in range(0, len(count_items), 5):
                    chunk = count_items[start : start + 5]
                    cols = st.columns(len(chunk))
                    for col, (class_name, count_val) in zip(cols, chunk):
                        col.metric(class_name, count_val)

                st.subheader("Waste Classification & Segregation Report")
                st.dataframe(df, width="stretch", hide_index=True)

                render_report_downloads(
                    df=df,
                    title="SMART GARBAGE CLASSIFICATION REPORT",
                    summary_lines=[
                        f"Image: {uploaded_file.name}",
                        f"Model: {selected_seg_label}",
                        f"Total Objects Detected: {len(df)} | Average Confidence: {avg_conf:.2f}%",
                        f"Most Frequently Detected: {most_common_obj} ({most_common_count})",
                    ],
                    csv_filename=f"{Path(uploaded_file.name).stem}_garbage_report.csv",
                    pdf_filename=f"{Path(uploaded_file.name).stem}_waste_report.pdf",
                    key_prefix=f"pile_{file_idx}",
                )
            else:
                st.warning(
                    "No waste items were detected. "
                    "Try lowering the confidence threshold."
                )

            if show_quality_analysis:
                render_image_quality_expander(image_array)

