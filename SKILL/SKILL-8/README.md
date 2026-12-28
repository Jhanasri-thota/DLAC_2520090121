# DLAC – SKILL 8
## GPU Inference Execution Path and System-Level Bottleneck Identification

### 1. Objective
To understand the GPU inference execution pipeline and identify system-level bottlenecks that affect deep learning inference performance, including CPU overhead, GPU utilization, memory transfer and execution time.

### 2. Tools and Technologies
- Google Colab
- Python 3
- PyTorch
- CUDA
- NVIDIA GPU
- NumPy
- Pandas
- Matplotlib

### 3. Implementation
The experiment investigates the execution flow of a deep learning inference workload on GPU.

The following activities are performed:

1. Check available hardware and GPU configuration.
2. Verify CUDA availability.
3. Load a deep learning model using PyTorch.
4. Prepare input tensors for inference.
5. Transfer input data from CPU memory to GPU memory.
6. Execute neural network operations on the GPU.
7. Synchronize GPU execution for accurate timing.
8. Measure CPU-to-GPU data transfer time.
9. Measure GPU inference execution time.
10. Monitor GPU memory usage and utilization.
11. Identify potential system-level performance bottlenecks.
12. Visualize and compare performance measurements.

### 4. GPU Inference Execution Path

**Input Data → CPU Memory → Host-to-Device Transfer → GPU Memory → GPU Kernel Execution → Output Generation → Device-to-Host Transfer → Final Prediction**

### 5. System-Level Bottlenecks

| Bottleneck | Description |
|---|---|
| CPU Overhead | Time spent preparing inputs and launching GPU operations |
| Memory Transfer | Delay during CPU-to-GPU data movement |
| GPU Compute | Time required for neural network computations |
| GPU Memory | Limited GPU memory capacity |
| Kernel Launch Overhead | Time required to launch GPU operations |
| Synchronization | Waiting for GPU operations to complete |
| Data Loading | Delay in preparing and supplying input data |

### 6. Performance Metrics
- CPU-to-GPU transfer latency
- GPU inference execution time
- End-to-end inference latency
- GPU memory consumption
- GPU utilization
- CPU processing overhead

### 7. Expected Observations
- GPU inference can accelerate computationally intensive neural network operations.
- CPU-to-GPU memory transfers introduce additional latency.
- GPU utilization depends on workload size and execution efficiency.
- Synchronization is important for accurate GPU performance measurement.
- System-level bottlenecks can limit overall inference performance.

### 8. Conclusion
The experiment provides an understanding of the GPU inference execution pipeline and demonstrates how CPU processing, memory transfers, GPU computation and synchronization influence overall inference performance. Identifying these bottlenecks helps improve deep learning inference efficiency and optimize GPU resource utilization.
