# DLAC Skill 14
## INT8 Post-Training Quantisation and Representative Calibration Dataset Preparation

### 1. Aim

To implement INT8 Post-Training Quantisation (PTQ) using NVIDIA TensorRT and prepare a representative calibration dataset to optimize a deep learning model for efficient inference.

### 2. Objectives

- Understand Post-Training Quantisation.
- Understand INT8 numerical representation.
- Prepare a representative calibration dataset.
- Apply preprocessing to calibration images.
- Implement TensorRT INT8 calibration.
- Configure the TensorRT builder for INT8 precision.
- Generate an INT8 optimized inference engine.
- Understand the role of calibration cache.

### 3. Introduction

Post-Training Quantisation (PTQ) is a model optimization technique that converts a trained deep learning model into a lower-precision representation without requiring complete model retraining.

In this practical, an ONNX model is converted into an INT8 TensorRT engine.

INT8 quantisation reduces numerical precision from floating-point representation to 8-bit integer representation. This can reduce memory requirements and improve inference performance on supported hardware.

However, quantisation may introduce numerical errors that can affect model accuracy.

### 4. Theory

#### 4.1 Post-Training Quantisation (PTQ)

PTQ is performed after a model has completed its training process.

Instead of retraining the entire network, PTQ uses calibration data to estimate the numerical ranges of activations and determine suitable quantisation scales.

Basic workflow:

1. Train the model.
2. Export the trained model.
3. Prepare representative calibration data.
4. Estimate activation ranges.
5. Apply quantisation.
6. Generate an optimized inference engine.

#### 4.2 INT8 Quantisation

INT8 represents numerical values using 8-bit integers.

Compared with FP32:

| Feature | FP32 | INT8 |
|---|---|---|
| Bit width | 32 bits | 8 bits |
| Numerical representation | Floating point | Integer |
| Memory requirement | Higher | Lower |
| Precision | Higher | Lower |
| Inference performance | Hardware-dependent | Can be faster on supported hardware |

INT8 quantisation can improve computational efficiency, but it may introduce quantisation errors.

#### 4.3 Representative Calibration Dataset

A representative calibration dataset contains samples that reflect the typical inputs expected by the trained model.

Calibration data helps TensorRT estimate activation ranges and determine appropriate quantisation scales.

A good calibration dataset should:

- Represent the actual input distribution.
- Include sufficient samples.
- Use the same preprocessing as model inference.
- Cover different types of expected inputs.
- Avoid using only unusually simple or similar samples.

In this experiment, the MNIST training dataset is used to prepare calibration images.

#### 4.4 Calibration

Calibration estimates the numerical ranges needed to quantise model activations.

TensorRT supports calibration algorithms such as entropy-based calibration.

The calibration process uses representative samples to determine suitable quantisation parameters.

#### 4.5 Calibration Cache

A calibration cache stores calibration information generated during the calibration process.

It can help avoid repeating calibration when rebuilding a compatible engine with the same model and calibration configuration.

The cache should be regenerated when relevant model, calibration data, or calibration settings change.

### 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Implementation language |
| PyTorch
