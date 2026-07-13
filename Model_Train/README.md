# Texas Instruments IWRL6844 mmWave Radar In-Cabin Occupancy Classification

Production-grade Machine Learning pipeline designed for **in-cabin occupancy detection and classification** using 60 GHz TI IWRL6844 mmWave radar point cloud telemetry.

---

## Project Architecture

All training, prediction, preprocessing, and ensemble modules are contained within `/home/msram/Downloads/Radar-6844/Model_Train`:

```text
Model_Train/
├── README.md                 # Project documentation
├── requirements.txt          # Python dependency list
├── train.py                  # Entry point to execute the full training & evaluation pipeline
├── predict.py                # Entry point to predict occupancy class and confidence per frame
├── src/
│   ├── __init__.py
│   ├── config.py             # Global paths, class mappings, split ratios, and tuning configs
│   ├── utils.py              # Logging setup, folder creation, and high-DPI evaluation plots
│   ├── feature_extraction.py # Advanced frame-level point cloud feature engineering
│   ├── preprocessing.py      # Data cleaning, NaN imputation, stratified splits, and scaling
│   ├── ensemble.py           # Stacking ensemble construction & RandomizedSearchCV tuning
│   ├── train.py              # Core training orchestration module
│   └── predict.py            # Core prediction inference module
├── models/                   # Generated trained models, encoders, scalers, and schema
│   ├── trained_model.pkl
│   ├── label_encoder.pkl
│   ├── feature_columns.json
│   └── scaler.pkl
├── results/                  # Evaluation figures and classification reports
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── class_distribution.png
│   ├── correlation_heatmap.png
│   └── classification_report.txt
└── logs/
    └── training.log          # Detailed execution logs
```

---

## Key Technical Features

### 1. Frame-Level Feature Engineering (`src/feature_extraction.py`)
Radar detections are grouped strictly by `frame_number` so that **one frame = one training sample**.  
Extracted features include:
- **Statistical Aggregations** (`mean`, `std`, `min`, `max`, `median`) across spatial coordinates (`x`, `y`, `z`), `doppler`, `range_m`, and `snr`.
- **Angular Statistics** (`mean`, `std`, `min`, `max`) for `elevation_rad` and `azimuth_rad`.
- **3D Spatial Geometry**:
  - Bounding box dimensions (`bbox_dx`, `bbox_dy`, `bbox_dz`) and total `bbox_volume`.
  - Centroid distance from radar origin (`centroid_dist`).
  - Spatial spread (`spatial_spread`) and 3D volumetric variance (`var_3d`).
  - Point density (`num_points / bbox_volume`).
- **Convex Hull & PCA Features**:
  - Exact 3D Convex Hull volume via `scipy.spatial.ConvexHull`.
  - Top 3 PCA eigenvalues and explained variance ratios of the frame's 3D covariance matrix.

### 2. Preprocessing & Stratified Splitting (`src/preprocessing.py`)
- Automatically cleans infinite values and NaNs.
- Filters out invalid frames (`num_points == 0`) and duplicate frames.
- Stratifies the dataset into **70% Training / 15% Validation / 15% Testing** sets.
- Standardizes features via `StandardScaler`.

### 3. Stacking Ensemble & Hyperparameter Search (`src/ensemble.py`)
- **Base Learners**: `RandomForestClassifier`, `ExtraTreesClassifier`, `XGBClassifier`, and `LGBMClassifier` (with automatic graceful fallbacks to scikit-learn Gradient Boosting if external C++ libraries are absent).
- **Meta-Learner**: `LogisticRegression`.
- **Hyperparameter Tuning**: Performs `RandomizedSearchCV` with Stratified K-Fold cross-validation across tree depths, estimators, learning rates, and min sample splits.

---

## Usage

### Training the Model
To load the dataset from `/home/msram/Downloads/Radar-6844/Dataset`, extract features, tune the ensemble, and save all artifacts and evaluation plots:

```bash
python train.py
```

### Running Inference on New Radar CSV Files
To predict occupancy class and confidence score for every frame in an unlabelled CSV file:

```bash
python predict.py path/to/test.csv --output predictions.csv
```

---

## Future Extensibility
The modular architecture allows adding new occupancy classes (e.g., *Driver + Passenger*, *Seat Occupancy Probabilities*) simply by updating `CLASS_FILE_MAPPING` in `src/config.py` without modifying any downstream feature engineering or ensemble code.
