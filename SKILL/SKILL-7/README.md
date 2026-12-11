# VisionPort – Skill 7: Model Artifact Lifecycle

## 1. Overview
This practical demonstrates the complete lifecycle of a deep learning model, including architecture analysis, training, checkpoint management, inference, ONNX conversion, and deployment preparation.

## 2. Objective
- Analyze the YOLOv8n model architecture.
- Train the model using the COCO128 dataset.
- Save and reload trained model checkpoints.
- Perform object detection using sample images.
- Export the trained model into ONNX format.
- Validate the ONNX computational graph.
- Explore TensorRT engine export.

## 3. Technologies Used
- Python 3.13
- PyTorch
- Ultralytics YOLOv8n
- COCO128 Dataset
- ONNX
- ONNX Runtime
- Google Colab

## 4. Implementation Workflow

1. **Architecture Analysis:** Loaded YOLOv8n and inspected its layers, parameters, and computational complexity.
2. **Dataset Preparation:** Automatically downloaded and prepared the COCO128 dataset.
3. **Model Training:** Trained the model for 3 epochs.
4. **Checkpoint Management:** Saved the best and last trained model weights in `.pt` format.
5. **Inference:** Tested the trained model on a sample bus image and detected people and a bus.
6. **ONNX Export:** Converted the trained model from PyTorch format to ONNX format.
7. **Graph Validation:** Validated the exported ONNX graph using ONNX tools.
8. **Runtime Verification:** Successfully created an ONNX Runtime session using the CPU execution provider.
9. **TensorRT Exploration:** Checked TensorRT availability. Export was skipped because TensorRT was not installed and CUDA was unavailable.

## 5. Training Results

| Metric | Result |
|---|---:|
| Epochs | 3 |
| Precision | 0.653 |
| Recall | 0.578 |
| mAP@50 | 0.655 |
| mAP@50-95 | 0.486 |

## 6. Generated Artifacts

- `model_architecture.yaml` – Model architecture configuration.
- `architecture_summary.txt` – Architecture details.
- `visionport_yolov8n_best.pt` – Best trained checkpoint.
- `visionport_yolov8n_last.pt` – Last trained checkpoint.
- `visionport_yolov8n_best.onnx` – Exported ONNX model.
- `visionport_yolov8n.onnx` – Additional ONNX export.
- `onnx_graph_summary.json` – ONNX graph information.
- Training results and sample prediction outputs.

## 7. Execution Environment
- Platform: Google Colab
- Hardware: CPU
- CUDA: Unavailable
- TensorRT: Not installed

## 8. Outcome
The practical successfully demonstrated model architecture analysis, training, checkpoint saving, inference, ONNX conversion, graph validation, and runtime verification. The generated model artifacts were packaged into a ZIP file for submission.

## 9. Conclusion
Skill-7 provided practical experience in managing deep learning model artifacts throughout their lifecycle. It demonstrated how a trained model can be inspected, saved, converted, validated, and prepared for deployment
