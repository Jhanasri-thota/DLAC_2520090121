# DLAC SKILL 18
## Autograd-Based Training Loop and Optimiser Implementation

### 1. Objective

To implement an end-to-end neural network training pipeline using PyTorch Autograd. The experiment demonstrates automatic differentiation, gradient computation, backpropagation, parameter updates and optimizer implementation. It also compares the performance of SGD and Adam optimizers.

### 2. Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Google Colab

### 3. Implementation Overview

**Step 1: Environment Configuration**
- Imported the required Python libraries.
- Checked the PyTorch version.
- Configured CPU/GPU execution.
- Set random seeds for reproducibility.

**Step 2: Dataset Generation**
- Generated a synthetic binary classification dataset.
- Created two input features and two output classes.
- Converted the dataset into PyTorch tensors.

**Step 3: Dataset Preparation**
- Divided the dataset into training and validation subsets.
- Used an 80:20 split.
- Configured PyTorch DataLoaders with batch processing.

**Step 4: Neural Network Implementation**
- Created a feedforward neural network using `nn.Module`.
- Implemented fully connected layers.
- Used ReLU activation functions.
- Configured the output layer for binary classification.

**Step 5: Autograd Demonstration**
- Created tensors with `requires_grad=True`.
- Performed mathematical operations.
- Used automatic differentiation to calculate gradients.
- Verified gradients using analytical derivatives.

**Step 6: Loss Function**
- Integrated CrossEntropyLoss.
- Calculated the difference between predicted outputs and actual labels.

**Step 7: Training Loop Implementation**
- Implemented forward propagation.
- Calculated the training loss.
- Used `loss.backward()` to compute gradients.
- Used `optimizer.step()` to update model parameters.
- Used `optimizer.zero_grad()` to clear previous gradients.

**Step 8: Optimizer Implementation**
- Implemented Stochastic Gradient Descent (SGD).
- Implemented Adam optimizer.
- Configured learning rates and optimizer parameters.

**Step 9: Model Training**
- Trained separate neural networks using SGD and Adam.
- Recorded training loss and validation loss.
- Calculated training and validation accuracy.
- Measured epoch execution time.

**Step 10: Performance Comparison**
- Compared SGD and Adam.
- Generated training loss graphs.
- Generated validation loss graphs.
- Compared validation accuracy.

**Step 11: Model Saving and Reporting**
- Saved trained model parameters.
- Exported training history into CSV format.
- Generated a JSON experiment report.
- Packaged all generated outputs into a ZIP file.

### 4. Autograd-Based Training Architecture

**Training Pipeline:**

Input Dataset → Tensor Preparation → DataLoader → Neural Network → Forward Propagation → Loss Calculation → Autograd Gradient Computation → Backpropagation → Optimizer Parameter Update → Updated Model

### 5. Important PyTorch Functions

| Function | Purpose |
|---|---|
| `requires_grad=True` | Enables automatic gradient tracking |
| `loss.backward()` | Computes gradients using backpropagation |
| `parameter.grad` | Stores the calculated gradients |
| `optimizer.zero_grad()` | Clears previously accumulated gradients |
| `optimizer.step()` | Updates model parameters |
| `torch.no_grad()` | Disables gradient tracking during validation |

### 6. Optimizer Comparison

| Feature | SGD | Adam |
|---|---|---|
| Full Form | Stochastic Gradient Descent | Adaptive Moment Estimation |
| Learning Rate | Generally fixed or scheduled | Adaptive per parameter |
| Gradient Usage | Current gradient | First and second moment estimates |
| Memory Usage | Lower | Higher |
| Parameter Updates | Gradient-based updates | Adaptive gradient-based updates |

### 7. Experimental Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Model | Feedforward Neural Network |
| Dataset | Synthetic Binary Classification |
| Total Samples | 2000 |
| Input Features | 2 |
| Output Classes | 2 |
| Training Split | 80% |
| Validation Split | 20% |
| Batch Size | 32 |
| Epochs | 20 |
| Loss Function | CrossEntropyLoss |
| Optimizers | SGD and Adam |
| SGD Learning Rate | 0.05 |
| Adam Learning Rate | 0.01 |

### 8. Generated Output Files

- `skill18_sgd_model.pth` – Model weights trained using SGD.
- `skill18_adam_model.pth` – Model weights trained using Adam.
- `skill18_training_history.csv` – Epoch-wise training and validation metrics.
- `optimizer_comparison.csv` – Comparison of SGD and Adam.
- `skill18_training_report.json` – Experiment configuration and results.
- `dataset_visualization.png` – Synthetic dataset visualization.
- `training_loss_comparison.png` – Training loss comparison graph.
- `validation_loss_comparison.png` – Validation loss comparison graph.
- `accuracy_comparison.png` – Validation accuracy comparison graph.
- `DLAC_SKILL_18_RESULTS.zip` – Complete experiment output package.

### 9. Results and Observations

- Successfully implemented automatic differentiation using PyTorch Autograd.
- Verified gradient computation using mathematical examples.
- Implemented forward propagation and backpropagation.
- Integrated SGD and Adam optimizers.
- Trained and validated separate neural network models.
- Compared optimizer performance using loss and accuracy graphs.
- Successfully saved trained models and experiment reports.

Actual numerical results should be taken from the generated CSV and JSON files after execution.

### 10. Conclusion

The experiment demonstrates how PyTorch Autograd simplifies gradient computation and enables automatic differentiation during neural network training. It implements a complete training loop with forward propagation, loss calculation, backpropagation and optimizer-based parameter updates. The comparison of SGD and Adam provides practical insight into different optimization strategies used in deep learning.

**Note:** This experiment uses a synthetic binary classification dataset for demonstrating the training pipeline. Optimizer performance depends on the dataset, model architecture and hyperparameters; Adam is not guaranteed to outperform SGD in every situation.
