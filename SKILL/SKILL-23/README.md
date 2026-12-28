# DLAC SKILL 23
## Two-GPU Distributed Data Parallel Training with Distributed Sampler

### 1. Objective

The objective of this skill is to implement distributed deep learning training using **PyTorch Distributed Data Parallel (DDP)** across two GPUs.

The experiment demonstrates how multiple GPUs can train the same model simultaneously by processing different portions of a dataset. It also uses a Distributed Sampler to ensure that each GPU receives an appropriate subset of the training data.

### 2. Tools and Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Pandas
- CUDA
- PyTorch Distributed
- DistributedDataParallel (DDP)
- DistributedSampler
- Google Colab or a multi-GPU environment

### 3. Implementation Overview

The implementation follows these stages:

1. Check CUDA availability and identify the number of GPUs.
2. Initialize the distributed training environment.
3. Configure the communication backend.
4. Prepare the synthetic obstacle detection dataset.
5. Divide the dataset into training and validation sets.
6. Create a DistributedSampler for training data.
7. Initialize the Mask R-CNN detection model.
8. Wrap the model using DistributedDataParallel.
9. Assign a separate training process to each GPU.
10. Perform distributed forward and backward propagation.
11. Synchronize gradients across GPUs.
12. Validate the trained model.
13. Save model weights and experiment reports.

### 4. System Architecture

The distributed training architecture follows this workflow:

**Dataset → DistributedSampler → GPU 0 Data Subset / GPU 1 Data Subset → Independent Training Processes → Mask R-CNN Models → Gradient Synchronization → Optimizer Updates → Validation → Reports**

Each GPU processes a different portion of the dataset while maintaining synchronized model parameters.

### 5. Distributed Data Parallel (DDP)

Distributed Data Parallel is a PyTorch training approach that enables multiple GPUs to train a model collaboratively.

Each GPU maintains its own model replica and processes a separate mini-batch.

After backward propagation, DDP synchronizes gradients across participating GPUs. This ensures that model replicas remain consistent after optimizer updates.

**Main components:**

- Process Group: Establishes communication between training processes.
- Rank: Identifies each distributed process.
- World Size: Represents the total number of participating processes.
- Local Rank: Identifies the GPU assigned to a process.
- DDP: Synchronizes gradients between model replicas.

### 6. Distributed Sampler

A Distributed Sampler divides a dataset into subsets for different distributed training processes.

For a two-GPU setup:

- GPU 0 receives one subset of the training data.
- GPU 1 receives another subset.
- Both processes train simultaneously.

The sampler prevents every GPU from unnecessarily processing the same training samples.

The implementation uses:

`torch.utils.data.distributed.DistributedSampler`

The sampler also supports shuffling and distributing samples across epochs.

**Important:** `sampler.set_epoch(epoch)` should be called at the beginning of each training epoch to ensure appropriate shuffling.

### 7. Two-GPU Training Configuration

The experiment uses the following conceptual configuration:

| Parameter | Configuration |
|---|---|
| Distributed Framework | PyTorch DDP |
| Number of GPUs | 2 |
| Model | Mask R-CNN |
| Backbone | ResNet-50 FPN |
| Communication Backend | NCCL |
| Data Distribution | DistributedSampler |
| Training Processes | 2 |
| Dataset | Synthetic Obstacle Dataset |
| Synchronization | Gradient Synchronization |

NCCL is commonly used for efficient GPU-to-GPU communication on compatible NVIDIA systems.

### 8. Distributed Training Workflow

The training process follows these operations:

1. Initialize the process group.
2. Assign each process to its corresponding GPU.
3. Load the training dataset.
4. Create a DistributedSampler.
5. Initialize the model on the assigned GPU.
6. Wrap the model with DistributedDataParallel.
7. Load a mini-batch from the distributed DataLoader.
8. Perform forward propagation.
9. Calculate the training loss.
10. Perform backward propagation.
11. Synchronize gradients between GPUs.
12. Update model parameters.
13. Repeat the process for subsequent batches.

### 9. Gradient Synchronization

Gradient synchronization is an important feature of DDP.

Each GPU independently calculates gradients using its local mini-batch.

DDP then performs gradient synchronization across participating processes.

The synchronized gradients are used for optimizer updates so that all model replicas remain consistent.

This enables multiple GPUs to contribute to a shared training process.

### 10. Validation Process

After distributed training, the model is evaluated using the validation dataset.

The validation process includes:

1. Synchronizing distributed processes where required.
2. Using an appropriate validation data distribution.
3. Switching the model to evaluation mode.
4. Running inference on validation images.
5. Collecting predictions and evaluation results.
6. Combining distributed evaluation results when necessary.
7. Saving the final validation report.

### 11. Expected Output Files

The implementation can generate the following files:

| Output File | Description |
|---|---|
| `skill23_ddp_model.pth` | Saved trained model weights |
| `distributed_training_history.csv` | Training loss information |
| `gpu_execution_report.json` | GPU and process information |
| `distributed_sampler_report.json` | Dataset distribution information |
| `training_loss.png` | Training loss visualization |
| `inference_visualization.png` | Obstacle detection predictions |
| `DLAC_SKILL_23_RESULTS.zip` | Packaged experiment outputs |

Actual filenames depend on the implementation.

### 12. Observations

The experiment demonstrates:

- How two distributed processes are initialized.
- How separate GPUs process different training samples.
- How DistributedSampler distributes dataset samples.
- How DDP synchronizes gradients.
- How model replicas remain synchronized.
- How distributed training results are collected.

When a compatible two-GPU environment is available, the implementation can demonstrate parallel training and compare its performance with single-GPU training.

### 13. Advantages

- Enables training across multiple GPUs.
- Distributes the training workload.
- Synchronizes gradients automatically.
- Supports larger overall training workloads.
- Improves training throughput on suitable hardware.
- Provides a scalable approach for deep learning experiments.

### 14. Limitations

- Requires access to multiple compatible GPUs.
- Distributed training requires additional configuration.
- Communication and synchronization introduce overhead.
- Performance depends on GPU capabilities and interconnect bandwidth.
- A single-GPU or CPU environment cannot demonstrate actual two-GPU execution.
- Distributed validation requires careful handling to avoid duplicated or missing samples.

### 15. Conclusion

The Two-GPU Distributed Data Parallel Training with Distributed Sampler experiment demonstrates how PyTorch supports collaborative model training across multiple GPUs.

DDP synchronizes gradients between distributed processes, while DistributedSampler divides the dataset among training processes. Together, these components provide an efficient and scalable training architecture.

This skill establishes the foundation for multi-GPU training and larger-scale object detection experiments for railway track obstacle detection.

**Execution note:** A successful DDP code run does not automatically prove two-GPU training. The execution report should confirm that two CUDA devices were detected, two training processes were initialized, and each process was assigned a separate GPU.
