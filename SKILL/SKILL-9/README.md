# VisionPort Skill 9: Inference Baseline Evaluation

This workspace establishes the baseline accuracy, latency, throughput, and system resource footprint for the pre-trained **YOLOv8n** model on a standardized validation dataset.

## 📋 Overview
Establishing robust baselines is critical to hardware-software co-design. This project automates the measurement of deep learning validation metrics alongside physical hardware constraints (execution latency, image throughput, and memory bounds).

## 🛠️ System Specifications
- **Runtime Device**: CPU (Intel Xeon @ 2.20GHz)
- **Available RAM**: ~11.28 GB
- **Inference Engine**: PyTorch CPU Backend (`torch-2.14.1+cpu`)
- **Execution Precision**: FP32 (Standard Float)

## 📊 Recorded Baseline Performance

| Evaluation Metric | Baseline Value | Description |
| :--- | :--- | :--- |
| **Precision** | `0.6210` | Proportion of correct positive predictions relative to total predicted positives |
| **Recall** | `0.8333` | Model's capability to locate all ground-truth target instances |
| **mAP50** | `0.9017` | Mean Average Precision computed at an IoU threshold of 0.50 |
| **mAP50-95** | `0.6356` | Mean Average Precision integrated over the IoU range [0.50, 0.95] |
| **Average Latency** | `174.87 ms` | Average end-to-end processing time per image over 30 evaluation runs |
| **Throughput** | `5.72 FPS` | Total processed frames per second under constant execution load |
| **Peak GPU Memory** | `0.00 MB` | Virtual memory footprint recorded during standard execution (CPU-only) |

## 📂 Artifact Output Structure
All generated evaluation assets are logged within `/content/skill9_artifacts/`:
- `results/baseline_metrics.csv` — Full tabular representation of compiled statistics.
- `results/baseline_report.txt` — Structured summary log of hardware details and accuracy parameters.
- `graphs/accuracy_baseline.png` — Visualized bar chart tracking Precision, Recall, mAP50, and mAP50-95.
