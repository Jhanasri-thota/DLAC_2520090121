# DLAC SKILL 20
## Single-GPU Training Smoke Test and Validation Pipeline with mAP@0.5

### 1. Objective

The objective of this skill is to implement and evaluate a single-GPU training smoke test and validation pipeline for an object detection model. The pipeline verifies that the model, dataset, training loop, GPU execution, and validation process work correctly.

It also demonstrates how to calculate **mean Average Precision at IoU 0.5 (mAP@0.5)** to evaluate object detection performance.

### 2. Tools and Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Pandas
- Scikit-learn
- Google Colab
- CUDA (when a compatible GPU is available)

### 3. Implementation Overview

The implementation follows these stages:

1. Check GPU availability and identify the execution device.
2. Generate a synthetic obstacle detection dataset.
3. Divide the dataset into training and validation sets.
4. Create DataLoaders with a custom collate function.
5. Initialize a Mask R-CNN object detection model.
6. Configure the optimizer and training parameters.
7. Perform a short single-GPU training smoke test.
8. Validate the trained model using validation images.
9. Calculate detection metrics, including mAP@0.5.
10. Generate graphs, reports, and model files.

### 4. System Architecture

The pipeline follows this workflow:

**Synthetic Dataset → Train/Validation Split → DataLoader → Mask R-CNN Model → Single-GPU Training → Validation → mAP@0.5 Evaluation → Reports and Visualizations**

### 5. GPU Availability Check

The pipeline checks whether CUDA is available.

- If a compatible GPU is available, training runs on the GPU.
- Otherwise, the pipeline uses the CPU.

The selected device is recorded in the execution report.

### 6. Model Configuration

The object detection model used is **Mask R-CNN with ResNet-50 FPN**.

The model is configured for two classes:

- Background
- Obstacle

The classification and mask prediction heads are adjusted to support the selected number of classes.

**Note:** This skill demonstrates the training and validation pipeline. It does not represent the final railway obstacle detection model architecture.

### 7. Single-GPU Training Smoke Test

A smoke test is a short training run designed to verify that the complete training pipeline executes successfully.

The training process includes:

- Loading images and annotations.
- Moving input tensors to the selected device.
- Performing forward propagation.
- Calculating detection losses.
- Performing backward propagation.
- Updating model parameters using the optimizer.
- Recording training loss and execution information.

The smoke test helps identify problems such as incorrect tensor dimensions, annotation mismatches, device errors, and training-loop failures.

### 8. Validation Pipeline

After training, the model is evaluated using the validation dataset.

The validation pipeline:

1. Switches the model to evaluation mode.
2. Disables gradient calculation.
3. Performs inference on validation images.
4. Collects predicted bounding boxes, labels, and confidence scores.
5. Compares predictions with ground-truth annotations.
6. Calculates evaluation metrics.

### 9. Evaluation Metric: mAP@0.5

Mean Average Precision at IoU 0.5 is an object detection evaluation metric.

**Intersection over Union (IoU):**

IoU measures the overlap between a predicted bounding box and the ground-truth bounding box.

\[
IoU = \frac{Area\ of\ Intersection}{Area\ of\ Union}
\]

A prediction is considered a true positive when its IoU with an unmatched ground-truth object is at least 0.5 and its class label matches.

**Average Precision (AP):**

AP represents the area under the precision-recall curve for a particular class.

**Mean Average Precision:**

\[
mAP@0.5 = \frac{1}{N}\sum_{i=1}^{N} AP_i@0.5
\]

Where:
- N = Number of evaluated object classes.
- AP = Average Precision for each class.
- 0.5 = IoU threshold.

A higher mAP@0.5 generally indicates better object detection performance.

### 10. Training and Validation Outputs

The pipeline generates output files for analysis and verification.

Typical outputs include:

| Output | Description |
|---|---|
| Trained model weights | Saved Mask R-CNN model |
| Training history CSV | Training loss information |
| Validation report | Validation metrics |
| mAP@0.5 report | Object detection evaluation result |
| Loss graph | Training loss visualization |
| Inference visualization | Predicted obstacle bounding boxes |
| Execution report | GPU/device and experiment information |
| Results ZIP | Packaged experiment outputs |

Actual filenames depend on the implementation.

### 11. Observations

The smoke test helps verify whether:

- The model initializes successfully.
- The dataset loads correctly.
- The training loop executes without errors.
- GPU execution works when CUDA is available.
- Validation inference completes successfully.
- The evaluation pipeline produces detection metrics.

The mAP@0.5 result provides an indication of detection quality on the validation dataset.

### 12. Advantages

- Verifies the complete training workflow.
- Detects implementation and device-related errors early.
- Supports GPU-based training.
- Provides a structured validation process.
- Evaluates detection quality using mAP@0.5.
- Produces reports and visualizations for experiment analysis.

### 13. Limitations

- A smoke test is intended to verify execution, not achieve optimal model performance.
- Synthetic datasets do not represent real railway environments.
- A short training run may not provide meaningful generalization.
- GPU availability depends on the runtime environment.
- mAP@0.5 alone does not describe every aspect of detection performance.

### 14. Conclusion

The Single-GPU Training Smoke Test and Validation Pipeline with mAP@0.5 demonstrates how to verify an object detection training workflow and evaluate its predictions using a standard detection metric.

The implementation combines GPU availability checking, model training, validation inference, and mAP@0.5 evaluation in a structured pipeline. It provides a foundation for testing more advanced object detection experiments before conducting full-scale training on real railway track obstacle datasets.
