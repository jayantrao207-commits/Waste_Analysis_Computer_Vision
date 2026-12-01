# ♻️ Intelligent Waste Classification, Segmentation & Segregation System

An end-to-end **Computer Vision & Deep Learning application** for classifying isolated waste items, detecting and segmenting mixed waste piles, analyzing image quality features, and generating downloadable waste segregation reports (**CSV** & **PDF**).

---

## ✨ Key Features

- **Single Item Classification Mode**
  - Supports the fine-tuned **TrashNet `MobileNetV2`** Keras classifier (`garbage_classification_model_under20mb.keras`, 6 classes: `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`) — selected by default when TensorFlow is installed.
  - Supports **YOLO11s-cls** (`single_item_classifier.pt`, 5 classes: `glass`, `household_waste`, `metal`, `paper_cardboard`, `plastic`).
  - Displays top prediction, confidence score, suggested recycling bin, disposal guidance, and ranked probability bars.
- **Mixed Waste Pile Mode**
  - Uses **YOLO11m-seg** (`best.pt`) for multi-object instance segmentation and category counting (and auto-discovers custom/TACO `.pt` detectors placed in `models/`).
  - Displays side-by-side original and annotated segmentation outputs, total detected objects, average confidence, most frequent object, and per-class counts.
- **Waste Segregation Recommendations & Reports**
  - Maps detected/classified items to **Category**, **Suggested Bin**, and **Disposal Recommendation**.
  - Exports interactive **CSV** and **PDF** reports directly from the Streamlit UI or CLI.
- **OpenCV Image Quality & Feature Analysis**
  - Optional Colab-matching Gaussian blur preprocessing (`224x224` with `3x3` blur for Single Item, `640x640` with `5x5` blur for Waste Pile).
  - Computes **Brightness**, **Contrast**, **Laplacian Sharpness**, **Edge Pixels**, **Grayscale**, **Canny Edge Detection**, and **BGR Color Histograms**.

---

## 📊 Model Overview & Reported Metrics

| Model File | Architecture | Dataset / Classes | Reported Performance |
| :--- | :--- | :--- | :--- |
| `models/garbage_classification_model_under20mb.keras` | TensorFlow/Keras `MobileNetV2` (fine-tuned) | TrashNet — 6 classes (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`) | **83.81% Test Accuracy** (383 test images) |
| `Waste_Analysis_Computer_Vision-main/single_item_classifier.pt` | Ultralytics `YOLO11s-cls` | Cropped waste objects — 5 classes | **56.6% Top-1 Accuracy** |
| `Waste_Analysis_Computer_Vision-main/best.pt` | Ultralytics `YOLO11m-seg` | Kaggle Garbage Segmentation — 5 classes | **0.317 Mask mAP50** (`0.224` mAP50-95) |

---

## 📁 Repository Structure

```text
Waste_Analysis_Computer_Vision-main/
├── README.md
├── .gitignore
├── streamlit_app.py                                     # Root entrypoint for Streamlit Community Cloud
├── requirements.txt                                     # Root Python dependencies for deployment
├── packages.txt                                         # Linux system libraries (libgl1, libglib2.0-0) for OpenCV
├── .streamlit/
│   └── config.toml                                      # Streamlit server configuration
├── run_app.bat                                          # Windows one-click Streamlit launcher
├── garbage_classification_system.py                     # Local CLI for status, predict, training, and app launch
├── models/
│   └── garbage_classification_model_under20mb.keras     # Trained TrashNet MobileNetV2 classifier
└── Waste_Analysis_Computer_Vision-main/
    ├── app.py                                           # Streamlit web application
    ├── best.pt                                          # YOLO11m-seg waste-pile segmentation model
    ├── single_item_classifier.pt                        # YOLO11s-cls single-item classifier
    ├── requirements.txt                                 # Python dependencies
    ├── Classification.ipynb                             # Single-item dataset & YOLO11s-cls training notebook
    ├── identification.ipynb                             # Waste-pile YOLO11 segmentation training notebook
    └── README.md                                        # Original YOLO11 prototype documentation
```

---

## ⚙️ Local Installation & Setup

### 1. Create and activate a Python 3.12 virtual environment

```bash
python -m venv Waste_Analysis_Computer_Vision-main/venv
```

**Windows (Command Prompt):**
```bat
Waste_Analysis_Computer_Vision-main\venv\Scripts\activate
```

**Linux / macOS:**
```bash
source Waste_Analysis_Computer_Vision-main/venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

*(Note: CPU PyTorch wheels work out of the box when no NVIDIA GPU is present; `app.py` and `garbage_classification_system.py` automatically select CUDA if available or fall back to CPU.)*

---

## 🚀 Running the Application

### Launch the Streamlit Web App

- **Windows quick launch:** Double-click `run_app.bat`
- **Command line (Windows / Linux / macOS):**
  ```bash
  python -m streamlit run streamlit_app.py
  ```

Then open **http://localhost:8501** in your browser.

---

## ☁️ Deploy on Streamlit Community Cloud

1. Push this repository to your GitHub account (`https://github.com/jayantrao207-commits`).
2. Sign in to **[share.streamlit.io](https://share.streamlit.io/)** with GitHub and click **Create app** (**Deploy a public app from GitHub**).
3. Configure the deployment settings:
   - **Repository:** `jayantrao207-commits/<your-repo-name>`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
   - **Advanced settings → Python version:** `3.12`
4. Click **Deploy** — Streamlit Community Cloud will automatically read `packages.txt` (`libgl1`, `libglib2.0-0`), `requirements.txt`, and `.streamlit/config.toml`.

### Use the Local CLI (`garbage_classification_system.py`)

Check local models and installed packages:
```bash
python garbage_classification_system.py status
```

Run detection, image quality analysis, and generate CSV/PDF reports on a single image:
```bash
python garbage_classification_system.py predict path/to/image.jpg --conf 0.25
```

*(Optional)* Retrain TrashNet MobileNetV2 or TACO YOLOv8n locally (requires `scikit-learn` for dataset splitting):
```bash
python -m pip install scikit-learn
python garbage_classification_system.py train-trashnet
python garbage_classification_system.py train-taco
```
