# Honeybee Counting on Comb Images via Part-Level Annotation and Hungarian Matching

This repository provides the code, pre-trained models, and test images for honeybee counting using a part-based detection and matching framework.

The framework detects three anatomical regions (abdomen, head, and whole body) using YOLOv11, and integrates detections using the Hungarian algorithm to compensate for occlusion-induced missed detections.

## Repository Structure

```
partlevel_bee_detection/
├── predict_hungarian_predgt.py   # Main inference and evaluation script
├── bee_wholebody.yaml            # Dataset config for wholebody detector
├── bee_abdomen.yaml              # Dataset config for abdomen detector
├── bee_head.yaml                 # Dataset config for head detector
├── requirements_yolo.txt         # Python dependencies
├── test_images/                  # Six test images (low/medium/high density)
└── test_labels/
    ├── wholebody/                # Ground truth for wholebody detection
    ├── matching/                 # Ground truth for final count (all individuals)
    ├── abdomen/                  # Ground truth for abdomen detection
    └── head/                     # Ground truth for head detection
```

## Pre-trained Models

Download the pre-trained YOLOv11 models from [Releases](https://github.com/tsurutana/partlevel_bee_detection/releases) and place them in a `models/` directory:

- `bee_wholebody_288px.pt`
- `bee_abdomen_288px.pt`
- `bee_head_288px.pt`

## Requirements

```bash
pip install -r requirements_yolo.txt
```

Main dependencies:
- Python 3.10
- PyTorch (CUDA 12.1)
- ultralytics (YOLOv11)
- scipy
- numpy
- pandas
- Pillow

## Usage

### Proposed method (Wholebody + Abdomen + Head matching)

```bash
python predict_hungarian_predgt.py \
  --detectors wholebody abdomen head \
  --test_image_dir test_images \
  --label_matching test_labels/matching \
  --model_wholebody models/bee_wholebody_288px.pt \
  --model_abdomen models/bee_abdomen_288px.pt \
  --model_head models/bee_head_288px.pt \
  --conf_wholebody 0.20 \
  --conf_abdomen 0.20 \
  --conf_head 0.20 \
  --output_csv result_proposed.csv
```

### Ablation study examples

```bash
# Wholebody only
python predict_hungarian_predgt.py \
  --detectors wholebody \
  --test_image_dir test_images \
  --label_wholebody test_labels/wholebody \
  --model_wholebody models/bee_wholebody_288px.pt \
  --conf_wholebody 0.20 \
  --output_csv result_wholebody.csv

# Abdomen only
python predict_hungarian_predgt.py \
  --detectors abdomen \
  --test_image_dir test_images \
  --label_abdomen test_labels/abdomen \
  --model_abdomen models/bee_abdomen_288px.pt \
  --conf_abdomen 0.20 \
  --output_csv result_abdomen.csv

# Wholebody + Abdomen
python predict_hungarian_predgt.py \
  --detectors wholebody abdomen \
  --test_image_dir test_images \
  --label_matching test_labels/matching \
  --model_wholebody models/bee_wholebody_288px.pt \
  --model_abdomen models/bee_abdomen_288px.pt \
  --conf_wholebody 0.20 \
  --conf_abdomen 0.20 \
  --output_csv result_wb_abd.csv
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--detectors` | (required) | Detectors to use: `wholebody`, `abdomen`, `head` |
| `--test_image_dir` | `yolo_bee_dataset_wholebody/test/images` | Test image directory |
| `--model_wholebody` | `runs/detect/bee_wholebody_288px/weights/best.pt` | Wholebody model path |
| `--model_abdomen` | `runs/detect/bee_abdomen_288px/weights/best.pt` | Abdomen model path |
| `--model_head` | `runs/detect/bee_head_288px/weights/best.pt` | Head model path |
| `--conf_wholebody` | `0.5` | Confidence threshold for wholebody detector |
| `--conf_abdomen` | `0.5` | Confidence threshold for abdomen detector |
| `--conf_head` | `0.4` | Confidence threshold for head detector |
| `--output_csv` | `None` | Path to save results CSV |
