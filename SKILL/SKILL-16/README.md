# DLAC – SKILL 16
## TensorRT Engine Selection and Accuracy–Latency Trade-off

### 1. Objective
To evaluate different inference precision configurations and understand the trade-off between model accuracy and inference latency. The experiment compares FP32 and FP16 inference performance and explores TensorRT engine compilation and optimization.

### 2. Tools and Technologies
- Google Colab
- Python 3
- PyTorch
- TensorRT
- CUDA
- ONNX
- NumPy
- Pandas
- Matplotlib

### 3. Implementation
The experiment performs the following activities:

1. Check GPU availability and system configuration.
2. Create a deep learning inference model.
3. Execute FP32 inference and measure baseline latency.
4. Perform FP16 inference when GPU support is available.
5. Compare FP32 and FP16 numerical outputs.
6. Calculate mean absolute error, RMSE and maximum error.
7. Measure prediction agreement between precision configurations.
8. Export the model into ONNX format.
9. Check TensorRT availability.
10. Explore FP32 and FP16 TensorRT engine compilation.
11. Compare inference latency across precision configurations.
12. Generate performance graphs and export experimental results.

### 4. Precision Configurations

| Configuration | Description |
|---|---|
| FP32 | 32-bit floating-point precision |
| FP16 | 16-bit floating-point precision |
| TensorRT FP32 | Optimized TensorRT engine using FP32 |
| TensorRT FP16 | Optimized TensorRT engine using FP16 |

### 5. Performance Metrics

- Median inference latency
- P95 inference latency
- Mean Absolute Error (MAE)
- Root Mean Square Error (RMSE)
- Maximum absolute error
- Prediction agreement percentage

### 6. Expected Observations
- FP32 provides the numerical reference for comparison.
- FP16 can reduce memory requirements and improve inference speed on supported GPUs.
- Reduced precision may introduce numerical differences.
- TensorRT can optimize inference execution through engine-level optimizations.
- Engine selection requires balancing inference speed and acceptable accuracy loss.

### 7. Output Files
The experiment generates:

- `skill16_model.onnx`
- `skill16_engine_results.csv`
- `skill16_report.json`
- TensorRT engine files, if TensorRT compilation is available.

Performance comparison graphs are also generated.

### 8. Conclusion
The experiment demonstrates the relationship between inference precision, numerical accuracy and execution latency. Comparing FP32 and FP16 configurations helps identify suitable inference settings. TensorRT engine optimization can further improve deployment performance when validated on compatible hardware.

**Note:** PyTorch FP16 benchmarking and actual TensorRT FP16 engine benchmarking are different experiments. Actual TensorRT engine measurements require a compatible TensorRT environment. The demonstration model is randomly initialized, so prediction agreement represents numerical consistency rather than real-world classification accuracy.
