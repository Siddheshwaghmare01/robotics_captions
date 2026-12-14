# Dual-Arm Robotic Action Recognition & Video Captioning

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/downloads/)
[![YOLOv8](https://img.shields.io/badge/Detector-YOLOv8m-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![scikit-learn](https://img.shields.io/badge/Classifier-Random%20Forest-F7931E.svg)](https://scikit-learn.org/)
[![OpenCV](https://img.shields.io/badge/Vision-OpenCV-5C3EE8.svg)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end computer vision and machine learning pipeline that detects dual-arm robotic grippers and tabletop objects, tracks their kinematics at 10 FPS, engineers spatial-temporal interaction features, and generates real-time natural-language action captions overlaid on manipulation videos.

---

## Table of Contents
- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Key Technical Highlights](#key-technical-highlights)
- [Detected Classes & Action Taxonomy](#detected-classes--action-taxonomy)
- [Model Performance & Results](#model-performance--results)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Where to Add Additional Results](#where-to-add-additional-results)
- [License](#license)

---

## Overview

Understanding fine-grained bimanual robotic manipulation requires both **visual perception** (locating gripper fingers and target objects) and **kinematic reasoning** (measuring gripper closure, approach velocity, and inter-arm coordination).

This project bridges object detection and action captioning in a modular 4-stage pipeline:
1. **Object & Gripper Detection:** A custom-trained **YOLOv8m** model detects 15 classes, including individual left/right gripper fingers for both robotic arms and 11 manipulation objects.
2. **Multi-Object Tracking:** **ByteTrack** (`supervision`) maintains consistent object identities and exports 10 FPS (`Δt = 0.1s`) frame-level centroid and bounding-box trajectories.
3. **Kinematic Feature Engineering:** Computes inner-edge gripper aperture, Gripper Closure Ratio (GCR), Object Approach Velocity (OAV), Target Object Confidence (TOC), arm velocities, and inter-arm distances.
4. **Action Classification & Video Captioning:** A **Random Forest** classifier predicts 13 bimanual manipulation states and renders subtitle-style action captions with confidence scores and analytical plots.

---

## System Architecture

```mermaid
flowchart LR
    A["Raw Manipulation Video"] --> B["YOLOv8m Detector<br/>(15 Classes)"]
    B --> C["ByteTrack Tracker<br/>(10 FPS Normalization)"]
    C --> D["Trajectory CSV<br/>(Centroids & BBoxes)"]
    D --> E["Kinematic Feature Engine<br/>(GCR, OAV, TOC, Velocities)"]
    E --> F["Random Forest Classifier<br/>(200 Trees, Balanced)"]
    F --> G["Captioned Video<br/>(Subtitles & Confidence)"]
    F --> H["Analytics & Plots<br/>(Transitions, Distributions)"]
```

---

## Key Technical Highlights

- **Sub-Part Gripper Modeling:** Instead of treating a robotic arm as a single bounding box, the detector explicitly tracks individual gripper fingers (`LRA-left`, `LRA-right`, `RRA-left`, `RRA-right`), enabling accurate aperture measurement.
- **Inner-Edge Aperture & GCR:** `ProfessionalFeatureGenerator` (`src/add_features_to_actions.py`) computes gripper distance between the inner edges of opposing fingers (`x2` of the left finger to `x1` of the right finger) and derives the Gripper Closure Ratio:
  $$\text{GCR} = 1 - \frac{D_{\text{current}}}{D_{\max}}$$
- **Temporal Kinematic Features (10 FPS):**
  - **Object Approach Velocity (OAV):** Rate of change of Euclidean distance between arm centroid and object centroid ($\Delta d / \Delta t$).
  - **Target Object Confidence (TOC):** Relative proximity margin between the nearest and second-nearest object: $(d_{\text{2nd}} - d_{\text{1st}}) / d_{\text{1st}}$.
  - **Coordinate Smoothing:** 1D uniform filtering (`scipy.ndimage.uniform_filter1d`) reduces frame-to-frame detection jitter before computing derivatives.
- **Automated Evaluation Suite:** `src/evaluate_RF.py` outputs an annotated `.mp4` video with subtitle captions, a `.csv` of frame-level class probabilities, a summary `.txt` report, and 5 diagnostic visualizations.

---

## Detected Classes & Action Taxonomy

### Object & Gripper Classes (15 Classes)
Defined in `dataset/combined/data.yaml`:
- **Robotic Gripper Fingers (4):** `LRA-left`, `LRA-right`, `RRA-left`, `RRA-right`
- **Manipulated Objects (11):** `Apple`, `Banana`, `Cherry`, `Flower_vase`, `Glass`, `Lemon`, `Orange_Flower`, `Pen`, `Pen_holder`, `Red_Flower`, `White_Flower`

### Bimanual Action Classes (13 Classes)
| Code | Action Label | Evaluation Caption |
| :--- | :--- | :--- |
| `0` | Both Idle | Both Arms Idle |
| `10` | Left hand Moving empty | Pick up the object from destination - left arm |
| `11` | Right hand Moving empty | Pick up the object from destination - right arm |
| `20` | Left hand Grasping | Pick up the object from destination - left arm |
| `21` | Right hand Grasping | Pick up the object from destination - right arm |
| `30` | Left hand Moving with object | Place the object at destination - left arm |
| `31` | Right hand Moving with object | Place the object at destination - right arm |
| `40` | Left hand Leaving object | Pick up the object from destination - left arm |
| `41` | Right hand Leaving object | Pick up the object from destination - right arm |
| `50` | Left hand passing to right hand | Left Arm passing the object |
| `51` | Right hand receiving from left hand | Right arm receiving the object |
| `52` | Right hand passing to left hand | Right Arm passing the object |
| `53` | Left hand receiving from right hand | Left Arm receiving the object |

---

## Model Performance & Results

### YOLOv8m Object & Gripper Detector (Epoch 30)
Metrics recorded on the validation set (`models/trained_models/object_detector_15_classes/results.csv`):

| Metric | Score |
| :--- | :--- |
| **Precision (B)** | `0.9447` |
| **Recall (B)** | `0.9421` |
| **mAP@50 (B)** | `0.9619` |
| **mAP@50-95 (B)** | `0.7851` |

<p align="center">
  <img src="assets/yolo_training_results.png" alt="YOLOv8m Training Results" width="48%" />
  <img src="assets/yolo_confusion_matrix.png" alt="YOLOv8m Normalized Confusion Matrix" width="48%" />
</p>

### Action Recognition Evaluation Plots
Sample frame-level action distribution and state transitions generated by `src/evaluate_RF.py`:

<p align="center">
  <img src="assets/action_distribution.png" alt="Action Distribution" width="48%" />
  <img src="assets/action_transitions.png" alt="Action Transitions Over Time" width="48%" />
</p>

---

## Project Structure

```text
robotics_captions/
├── assets/                                 # Visual plots & media for documentation
├── models/
│   ├── action_model_rf.pkl                 # Trained Random Forest classifier
│   ├── scaler_rf.pkl                       # StandardScaler fitted on training features
│   ├── label_encoder_rf.pkl                # LabelEncoder for action codes
│   ├── features_rf.pkl                     # Ordered list of selected feature names
│   ├── action_descriptions.pkl             # Action code-to-description mapping
│   └── trained_models/
│       └── object_detector_15_classes/     # YOLOv8m weights (best.pt) & training metrics
├── src/
│   ├── train_detector_OLD.py               # YOLOv8m training & test-set validation script
│   ├── track_and_detect_OLD.py             # 10 FPS YOLO + ByteTrack trajectory extractor
│   ├── add_features_to_actions.py          # Kinematic & spatial feature engineering pipeline
│   ├── action_labeling_and_training.py     # Random Forest training & evaluation script
│   └── evaluate_RF.py                      # End-to-end video inference & caption renderer
├── .gitattributes                          # Git LFS tracking for *.pt and *.pkl files
├── .gitignore                              # Excludes env/, raw data/, outputs/, cache
├── LICENSE                                 # MIT License
├── README.md                               # Project documentation
└── requirements.txt                        # Python dependencies
```

> **Note:** Local directories `data/`, `dataset/`, `env/`, and `outputs/` are excluded from version control via `.gitignore` to keep the repository lightweight.

---

## Installation & Setup

### Prerequisites
- Python 3.11+
- [Git LFS](https://git-lfs.com/) (required to pull `.pt` and `.pkl` model weights)

### 1. Clone the Repository
```bash
git lfs install
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Create a Virtual Environment & Install Dependencies
**Windows (PowerShell):**
```powershell
python -m venv env
.\env\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

---

## Usage

Run all scripts from the repository root directory.

### 1. Object Detection & Tracking (10 FPS)
Configure `video_path`, `output_path`, and the CSV output filename in `src/track_and_detect_OLD.py`, then run:
```bash
python src/track_and_detect_OLD.py
```
This outputs a tracking CSV (e.g., `outputs/tracking_pour_tea.csv`) and an annotated tracking video.

### 2. Feature Engineering
To compute kinematic features on labeled tracking data (`outputs/action_feature_inner.csv`):
```bash
python src/add_features_to_actions.py
```

### 3. Train the Action Classifier
To train the Random Forest model on `outputs/action_features_inner_final.csv`:
```bash
python src/action_labeling_and_training.py
```

### 4. Evaluate & Generate Captioned Video
Configure `video_path` and `tracking_csv` in `src/evaluate_RF.py`, then run:
```bash
python src/evaluate_RF.py
```
Outputs are saved to `outputs/evaluation/`, including:
- `annotated_video_<timestamp>.mp4` (captioned video with confidence overlay)
- `action_predictions_<timestamp>.csv` (frame-by-frame predictions & probabilities)
- `evaluation_summary_<timestamp>.txt` (summary statistics)
- `analysis_<timestamp>/` (5 evaluation plots)

---

## Where to Add Additional Results

- **Images & GIFs for GitHub README:** Place screenshots, confusion matrices, or short demo GIFs in `assets/` and embed them in the [Model Performance & Results](#model-performance--results) section.
- **Full Annotated Videos:** Upload `.mp4` demos to **GitHub Releases** (recommended for files >10 MB) or link them from cloud storage, rather than committing large videos directly to Git.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
