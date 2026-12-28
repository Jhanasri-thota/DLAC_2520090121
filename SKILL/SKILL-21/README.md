# DLAC SKILL 21
## Automatic Mixed Precision (AMP) Training and Numerical-Stability Checks

### 1. Objective

The objective of this skill is to implement Automatic Mixed Precision (AMP) training in a deep learning model and perform numerical-stability checks during training.

AMP combines lower-precision and higher-precision computations to improve training efficiency, particularly on compatible GPUs. It helps reduce GPU memory consumption and can improve training speed while maintaining numerical stability.

### 2. Tools and Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Pandas
- CUDA
- Google Colab

### 3. Implementation Overview

The implementation follows these stages:

1. Check GPU availability and CUDA compatibility.
2. Prepare the synthetic obstacle detection dataset.
3. Divide the dataset into training and validation sets.
4. Initialize the Mask R-CNN detection model.
5. Configure the optimizer and AMP training components.
6. Enable automatic mixed precision using autocasting.
7. Use gradient scaling to reduce numerical underflow during training.
8. Perform forward propagation and loss calculation.
9. Check training losses and gradients for numerical stability.
10. Validate the trained model and generate experiment reports.

### 4. System Architecture

The pipeline follows this workflow:

**Dataset → DataLoader → Mask R-CNN Model → AMP Autocast → Loss Calculation → Gradient Scaling → Backpropagation → Optimizer Update → Validation → Reports**

### 5. Automatic Mixed Precision (AMP)

Automatic Mixed Precision is a PyTorch feature that uses different numerical precisions during model computation.

Traditional training commonly uses FP32 (32-bit floating-point precision).

AMP can use:

- FP32 for operations requiring higher numerical precision
