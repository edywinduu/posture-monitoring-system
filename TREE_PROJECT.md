# Project Structure — Posture Classification Research

```text
project-root/
│
├── data/
│   ├── raw_videos/
│   │   └── P001/
│   │       ├── tegak.mp4
│   │       ├── kepala_maju.mp4
│   │       ├── membungkuk.mp4
│   │       └── miring.mp4
│   │
│   ├── staging/
│   │   └── P001/
│   │       └── S001/
│   │           ├── calibration.csv
│   │           ├── features_raw.csv
│   │           └── manifest.json
│   │
│   ├── processed_csv/
│   │   ├── participants/
│   │   │   └── P001/
│   │   │       ├── features_raw.csv
│   │   │       └── features_calibrated.csv
│   │   │
│   │   ├── dataset_features_raw.csv
│   │   └── dataset_features_calibrated.csv
│   │
│   └── manifests/
│       └── sessions/
│           └── P001_S001.json
│
├── config/
│   └── settings.yaml
│
├── src/
│   ├── 01_collect_data.py
│   ├── 02_extract_features.py
│   ├── 03_validate_dataset.py
│   └── 04_realtime_app.py
│
├── utils/
│   ├── __init__.py
│   ├── geometry.py
│   ├── drawing.py
│   ├── validation.py
│   └── video_processing.py
│
├── tests/
│   ├── test_geometry.py
│   ├── test_calibration.py
│   ├── test_validation.py
│   ├── test_data_pipeline.py
│   └── test_video_processing.py
│
├── models/
│   └── .gitkeep
│
├── results/
│   ├── logs/
│   └── validation_reports/
│
├── requirements.txt
├── .gitignore
├── README.md
└── TREE_PROJECT.md
```