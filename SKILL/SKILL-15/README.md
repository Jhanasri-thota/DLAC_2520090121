# DLAC – SKILL 15
## Batching Strategy: Throughput, Latency Percentiles and Dynamic-Batch Experiments

### 1. Objective
To study and evaluate how different batching strategies affect deep learning inference performance by measuring throughput, latency percentiles and dynamic batching behaviour.

### 2. Tools and Technologies
- Google Colab
- Python 3
- PyTorch
- NumPy
- Pandas
- Matplotlib
- CUDA / GPU (optional)

### 3. Implementation
The experiment implements a neural network inference workload and evaluates different batching configurations.

The following experiments are performed:

1. Configure the PyTorch inference environment.
2. Create a neural network inference model.
3. Perform warm-up inference runs.
4. Benchmark fixed batch sizes: 1, 2, 4, 8, 16, 32 and 64.
5. Calculate throughput in requests per second.
6. Measure latency using p50, p95 and p99 percentiles.
7. Simulate dynamic batching with configurable maximum batch sizes.
8. Evaluate different queue-delay limits.
9. Compare performance under different request arrival rates.
10. Generate graphs and export experimental results as CSV files.

### 4. Performance Metrics

| Metric | Description |
|---|---|
| Throughput | Number of requests processed per second |
| p50 Latency | Median request latency |
| p95 Latency | Latency experienced by 95% of requests or less |
| p99 Latency | Latency experienced by 99% of requests or less |
| Average Batch Size | Average number of requests processed together |
| Queue Waiting Time | Time requests spend waiting for batch execution |

### 5. Expected Observations
- Larger batch sizes can improve inference throughput.
- Excessively large batches can increase latency.
- Dynamic batching combines incoming requests to improve resource utilization.
- Queue-delay limits influence the balance between throughput and latency.
- Performance varies depending on hardware and incoming request load.

### 6. Output Files
The notebook generates:

- `skill15_fixed_batch_results.csv`
- `skill15_dynamic_batch_results.csv`
- `skill15_dynamic_load_results.csv`

It also generates performance comparison graphs for throughput and latency.

### 7. Conclusion
The experiment demonstrates the impact of fixed and dynamic batching on deep learning inference performance. By comparing throughput, p50, p95 and p99 latency, suitable batching configurations can be identified based on application performance requirements.

**Note:** Dynamic batching is simulated using measured PyTorch batch service times. This experiment does not represent an actual TensorRT or NVIDIA Triton production deployment.
