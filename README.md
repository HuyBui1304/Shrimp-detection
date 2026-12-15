# Shrimp Black Spot Disease Detection

Real-time detection of black spot disease in farmed shrimp, from a farm-level
image dataset to a model running in a web app and an offline Android app.
This repository holds the code for the paper
[*A Novel Farm-Level Dataset and Real-Time Detection Framework for Shrimp
Black Spot Disease*](https://ieeexplore.ieee.org/document/11679907)
(IEEE ICCITX 2026).

- **Dataset**: 1,010 farm images labelled with bounding boxes in two classes,
  `Healthy` and `Diseased`, split 707 / 202 / 101 into train / validation /
  test, and exported in both YOLO and COCO formats.
- **Models**: seven detectors trained and tested on the same split, image size
  and random seeds. YOLO11n is the most accurate: **0.936 mAP@50** and
  **0.807 mAP@50–95** on the test set (mean of three seeds).
- **Deployment**: a FastAPI web app (images, uploaded video, live camera) and a
  Flutter Android app that runs the same weights on-device through TFLite, with
  no server and no network. See **[mobile_app/README.md](mobile_app/README.md)**.

## Results

Test split (101 images), mean ± standard deviation over seeds 0, 1 and 2:

| Model | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | ---: | ---: | ---: | ---: |
| **YOLO11n** | **0.911 ± 0.023** | **0.891 ± 0.019** | **0.936 ± 0.002** | **0.807 ± 0.007** |
| YOLOv8n | 0.900 ± 0.013 | 0.880 ± 0.020 | 0.926 ± 0.004 | 0.793 ± 0.018 |
| YOLOv8s | 0.900 ± 0.027 | 0.879 ± 0.006 | 0.923 ± 0.003 | 0.788 ± 0.021 |
| YOLO11s | 0.895 ± 0.019 | 0.875 ± 0.025 | 0.921 ± 0.018 | 0.782 ± 0.048 |
| RT-DETR-L | 0.877 ± 0.013 | 0.861 ± 0.017 | 0.901 ± 0.019 | 0.785 ± 0.022 |
| EfficientDet-D0 | — | — | 0.896 ± 0.006 | 0.685 ± 0.011 |
| Faster R-CNN ResNet50-FPN v2 | — | — | 0.865 ± 0.009 | 0.697 ± 0.009 |

Precision and recall for EfficientDet and Faster R-CNN were counted at a 0.001
score threshold (almost every box kept), so they are not comparable with the
Ultralytics numbers and are left out; mAP is comparable across all seven.
Per-run YOLO results are in
[`training_notebooks/test_summary_per_run_yolo.csv`](training_notebooks/test_summary_per_run_yolo.csv).

### Evaluation protocol

- One train / validation / test split, exported from the same Roboflow project
  for every model.
- Same image size (512), same maximum epochs (150) and the same three seeds;
  results are reported per run and as mean ± std.
- The checkpoint is chosen on the validation split (by mAP, mainly
  mAP@50–95); the test split is scored only after that choice.

### Deployment checks

- `scripts/verify_tflite.py` cross-checks the exported TFLite model against the
  PyTorch weights on the same images.
- The Flutter app has unit tests for its letterbox and NMS maths and an
  integration test that runs the real model on a device.
- `scripts/benchmark_model.py` and `scripts/benchmark_api.py` measure model and
  end-to-end API latency.

## Repository structure

```text
shrimp-detection/
|-- app/
|   |-- main.py                  # FastAPI application
|   `-- static/                  # Web interface and PWA assets
|-- mobile_app/                  # Flutter Android app (on-device TFLite)
|   |-- lib/                     # Dart source
|   |-- assets/models/           # Exported .tflite model
|   `-- README.md                # Setup and run guide for the mobile app
|-- docs/images/                 # Documentation images
|-- models/best.pt               # YOLO model weights
|-- scripts/
|   |-- benchmark_api.py         # End-to-end API benchmark
|   |-- benchmark_model.py       # Local model benchmark
|   |-- run_benchmark.sh         # Benchmark helper
|   |-- export_tflite.py         # best.pt -> TFLite for the mobile app
|   |-- verify_tflite.py         # Cross-check TFLite against PyTorch
|   `-- requirements-export.txt  # Pinned deps for the export pipeline
|-- training_notebooks/          # Training notebooks
|-- uploads/                     # Runtime uploads, ignored by Git
|-- runs/                        # Generated output, ignored by Git
|-- .env.example                 # Environment configuration example
`-- requirements.txt             # Project dependencies
```

## Requirements

- Python 3.10 or newer
- A compatible Ultralytics YOLO `.pt` model
- FFmpeg, optionally, for browser-compatible uploaded videos

## Training dataset export formats

When exporting labeled data from Roboflow, use the format that matches the
training framework for each model:

| Model | Roboflow export format | Notes |
| --- | --- | --- |
| YOLOv8 / YOLOv11 | `YOLOv8` or `YOLOv11` | Native format for Ultralytics YOLO training. |
| RT-DETR | `YOLOv8` or `YOLOv11` | Use this when training RT-DETR through `ultralytics.RTDETR`; it reads `data.yaml` directly. |
| Faster R-CNN | `COCO JSON` | Best fit for PyTorch detection pipelines; annotations are stored in `_annotations.coco.json`. |
| EfficientDet | `COCO JSON` | Most EfficientDet implementations expect COCO-style boxes/classes. |

Recommended exports:

```text
datasets/
|-- shrimp-yolo/                 # Export from Roboflow as YOLOv11 or YOLOv8
|   |-- data.yaml
|   |-- train/images/
|   |-- train/labels/
|   |-- valid/images/
|   |-- valid/labels/
|   |-- test/images/
|   `-- test/labels/
`-- shrimp-coco/                 # Export from Roboflow as COCO JSON
    |-- train/
    |   `-- _annotations.coco.json
    |-- valid/
    |   `-- _annotations.coco.json
    `-- test/
        `-- _annotations.coco.json
```

Use `shrimp-yolo` for YOLO and RT-DETR notebooks. Use `shrimp-coco` for
Faster R-CNN and EfficientDet notebooks.

## Training notebooks

Training is intended to run in Google Colab with a GPU runtime.

Available notebooks:

| Notebook | Models | Dataset export required |
| --- | --- | --- |
| `training_notebooks/shrimp.ipynb` | YOLOv8 / YOLOv11 comparison | `YOLOv8` or `YOLOv11` |
| `training_notebooks/train_fasterrcnn_effdet_rtdetr.ipynb` | Faster R-CNN, EfficientDet, RT-DETR | `COCO JSON` for Faster R-CNN/EfficientDet, `YOLOv8` or `YOLOv11` for RT-DETR |

Recommended Colab paths:

```text
/content/shrimp-yolo/
|-- data.yaml
|-- train/images/
|-- train/labels/
|-- valid/images/
|-- valid/labels/
|-- test/images/
`-- test/labels/

/content/shrimp-coco/
|-- train/
|   `-- _annotations.coco.json
|-- valid/
|   `-- _annotations.coco.json
`-- test/
    `-- _annotations.coco.json
```

Run order in Colab:

1. Upload or unzip the Roboflow export so the folders match the paths above.
2. Open the notebook.
3. Use `Runtime > Change runtime type > GPU`.
4. Run the cells from top to bottom.
5. Trained outputs are saved to Google Drive:
   - YOLO notebooks: `/content/drive/MyDrive/shrimp/runs`
   - Faster R-CNN / EfficientDet / RT-DETR notebook: `/content/drive/MyDrive/shrimp/runs_detection_models`

If Colab runs out of GPU memory, reduce `BATCH_SIZE` in the notebook to `2` or
`1`.

Example Colab dataset setup:

```bash
# YOLOv8/YOLOv11 export for YOLO and RT-DETR
unzip shrimp-yolo.zip -d /content/shrimp-yolo

# COCO JSON export for Faster R-CNN and EfficientDet
unzip shrimp-coco.zip -d /content/shrimp-coco
```

After unzipping, verify that these files exist before running the training
cells:

```bash
ls /content/shrimp-yolo/data.yaml
ls /content/shrimp-coco/train/_annotations.coco.json
ls /content/shrimp-coco/valid/_annotations.coco.json
ls /content/shrimp-coco/test/_annotations.coco.json
```

## Local setup

Run every command from the repository root, `shrimp-detection`:

```bash
cd shrimp-detection
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open <http://localhost:8000>. API documentation is available at `/docs`, and
service readiness is available at `/health`.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `YOLO_MODEL` | `models/best.pt` | Absolute path or path relative to repository root |
| `YOLO_IMGSZ` | `1280` | Default inference image size |
| `YOLO_CONF` | `0.10` | Default confidence threshold |
| `CORS_ORIGINS` | `http://localhost:8000` | Comma-separated allowed origins |
| `MAX_IMAGE_UPLOAD_MB` | `20` | Maximum image upload size in MB |
| `MAX_VIDEO_UPLOAD_MB` | `500` | Maximum video upload size in MB |

## Benchmarks

```bash
IMG_SIZE=640 TRIALS=50 WARMUP=10 python scripts/benchmark_model.py
python scripts/benchmark_api.py --image path/to/image.jpg --num-requests 100
```

Benchmark CSV files are written to `runs/benchmarks/` and are ignored by Git.

## Contact

For questions, please contact Bui Minh Huy at huybm.ds@gmail.com.
