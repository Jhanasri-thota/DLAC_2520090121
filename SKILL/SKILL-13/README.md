# DLAC Skill 13
## TensorRT Engine Compilation: Builder Configuration and FP32/FP16 Precision

### 1. Aim
To compile an ONNX model into optimized TensorRT engines using FP32 and FP16 precision and understand how TensorRT builder configuration affects engine generation.

### 2. Objectives
- Understand the role of NVIDIA TensorRT in deep learning inference optimization.
- Initialize the TensorRT builder, network, and ONNX parser.
- Configure engine-building parameters.
- Compile an FP32 TensorRT engine.
- Check GPU support for FP16 precision.
- Compile an FP16 TensorRT engine when supported.
- Compare the generated engine files and compilation results.

### 3. Introduction

NVIDIA TensorRT is an SDK used to optimize deep learning models for high-performance inference on NVIDIA GPUs.

It takes trained models from frameworks such as PyTorch through an intermediate format like ONNX and converts them into optimized inference engines.

TensorRT applies optimization techniques such as:
- Layer and operation optimization.
- Kernel selection and optimization.
- Precision optimization.
- Memory optimization.
- Efficient execution planning.

### 4. Theory

#### 4.1 TensorRT Engine

A TensorRT engine is an optimized executable representation of a neural network. It is generated from a supported model using TensorRT's builder.

The engine is designed to execute inference efficiently on compatible NVIDIA hardware.

#### 4.2 TensorRT Builder

The TensorRT Builder is responsible for generating the optimized engine.

Its main components include:

| Component | Description |
|---|---|
| Logger | Displays TensorRT messages and errors. |
| Builder | Creates the optimized inference engine. |
| Network | Represents the neural network structure. |
| ONNX Parser | Converts the ONNX model into a TensorRT network. |
| Builder Configuration | Controls engine compilation settings. |
| Runtime | Loads and deserializes the generated engine. |

#### 4.3 Builder Configuration

Builder configuration defines the settings used during engine compilation.

Important configuration parameters include:

- **Workspace Memory:** Specifies the maximum memory available to TensorRT for certain optimization and execution-planning operations.
- **Precision Mode:** Determines the numerical precision TensorRT is allowed to use.
- **Optimization Profiles:** Define supported input shapes for networks with dynamic dimensions.

In this practical, workspace memory is configured to 1 GB.

#### 4.4 FP32 Precision

FP32 represents floating-point numbers using 32 bits.

Characteristics:
- Higher numerical precision than FP16.
- Generally provides better numerical stability.
- Requires more memory for tensor storage than FP16.
- May have lower performance than FP16 on GPUs optimized for reduced-precision computation.

#### 4.5 FP16 Precision

FP16 represents floating-point numbers using 16 bits.

Characteristics:
- Uses less memory for tensor storage.
- Can improve inference performance on supported GPUs.
- Can reduce memory bandwidth requirements.
- May introduce numerical differences compared with FP32.

FP16 performance depends on GPU architecture, model structure, and TensorRT optimization decisions.

**Note:** Enabling FP16 allows TensorRT to use FP16 where appropriate; it does not guarantee that every layer will execute in FP16.

### 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Implementation language |
| NVIDIA TensorRT | Deep learning inference optimization |
| ONNX | Model interchange format |
| PyTorch | Original model development |
| NumPy | Numerical operations |
| NVIDIA CUDA | GPU computing platform |
| NVIDIA GPU | TensorRT engine compilation and inference |

### 6. Input Model

The ONNX model generated in Skill 12 is used as the input to this practical.

| Parameter | Description |
|---|---|
| Input model | `mnist_cnn.onnx` |
| Model format | ONNX |
| Target platform | NVIDIA GPU |
| Output engines | FP32 and FP16 TensorRT engines |

The model filename and architecture should match the actual ONNX file used during execution.

### 7. Implementation Steps

**Step 1: Import Required Libraries**

Import Python libraries, including TensorRT, ONNX, NumPy, and time.

**Step 2: Check GPU Environment**

Verify NVIDIA GPU availability and TensorRT installation.

**Step 3: Load ONNX Model**

Load the ONNX model generated in Skill 12.

**Step 4: Validate ONNX Model**

Use the ONNX checker to verify the model's structural validity.

**Step 5: Initialize TensorRT Builder**

Create the TensorRT logger, builder, network, and ONNX parser.

**Step 6: Parse ONNX Model**

Parse the ONNX model and convert its graph into a TensorRT network.

**Step 7: Configure Builder**

Create the builder configuration and set the workspace memory limit.

**Step 8: Compile FP32 Engine**

Build the TensorRT engine using FP32 precision and save it as:

`mnist_fp32.engine`

**Step 9: Check FP16 Support**

Check whether the target GPU supports fast FP16 computation.

**Step 10: Compile FP16 Engine**

If supported, enable the FP16 builder flag and generate:

`mnist_fp16.engine`

**Step 11: Load Generated Engines**

Use the TensorRT runtime to deserialize the generated engine files.

**Step 12: Compare Results**

Record engine generation status, build time, and file size for both precision modes.

### 8. Workflow

```text
       ONNX Model
            |
            v
    ONNX Model Validation
            |
            v
    TensorRT ONNX Parser
            |
            v
     TensorRT Network
            |
            v
    Builder Configuration
            |
       +----+----+
       |         |
       v         v
     FP32       FP16
       |         |
       v         v
  FP32 Engine  FP16 Engine
       |         |
       +----+----+
            |
            v
      Engine Loading
            |
            v
     Results Comparison
```

### 9. Execution Instructions

1. Open Google Colab or a compatible Python environment.
2. Ensure NVIDIA GPU and TensorRT are properly configured.
3. Upload or copy `mnist_cnn.onnx` from Skill 12.
4. Create a notebook named `DLAC_Skill_13.ipynb`.
5. Execute the implementation cells in sequence.
6. Check the TensorRT parsing and engine compilation messages.
7. Verify the generated engine files.
8. Record the actual execution results.

**Environment Note:** TensorRT requires a compatible NVIDIA software and hardware environment. A standard Google Colab runtime may not have TensorRT configured.

### 10. Results and Observations

Fill this table using the actual notebook output.

| Experiment | Observation |
|---|---|
| TensorRT installation | [Enter result] |
| NVIDIA GPU availability | [Enter result] |
| ONNX model parsing | [Enter result] |
| Builder configuration | [Enter result] |
| FP32 engine compilation | [Enter result] |
| FP16 hardware support | [Enter result] |
| FP16 engine compilation | [Enter result / Not supported] |
| FP32 engine size | [Enter result] |
| FP16 engine size | [Enter result / Not generated] |
| Engine deserialization | [Enter result] |

#### Precision Comparison

| Feature | FP32 | FP16 |
|---|---|---|
| Floating-point width | 32 bits | 16 bits |
| Numerical precision | Higher | Lower |
| Tensor storage requirement | Higher | Lower |
| Potential inference performance | Hardware-dependent | Can be faster on supported GPUs |
| Numerical differences | Reference precision | May differ from FP32 |

### 11. Conclusion

This practical demonstrates the TensorRT engine compilation process using an ONNX model. It explains the role of the TensorRT builder, network, parser, and builder configuration in generating optimized inference engines.

FP32 and FP16 precision modes were explored to understand their differences in numerical precision, memory requirements, and potential inference performance.

The experiment provides an understanding of how TensorRT optimizes deep learning models for deployment on NVIDIA GPUs.

### 12. References

1. NVIDIA TensorRT Documentation – https://docs.nvidia.com/deeplearning/tensorrt/
2. ONNX Documentation – https://onnx.ai/
3. PyTorch Documentation – https://pytorch.org/docs/
4. DLAC Course Handout – Skill 13: TensorRT Engine Compilation: Builder Configuration and FP32/FP16 Precision.

---

### 13. Folder Structure

```text
SKILL-13_DLAC/
│
├── DLAC_Skill_13.ipynb
│
└── README.md
```
