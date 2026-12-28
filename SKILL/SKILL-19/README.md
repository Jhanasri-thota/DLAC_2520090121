# DLAC SKILL 19
## Warmup and Cosine Learning-Rate Scheduling for Detector Training

### 1. Objective

To implement learning-rate scheduling techniques in a PyTorch object detection training pipeline. The experiment integrates linear learning-rate warmup and cosine annealing to control the learning rate during detector training and observe their effects on training stability and convergence.

### 2. Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- PIL (Python Imaging Library)
- Google Colab

### 3. Implementation Overview

**Step 1: Environment Configuration**
- Imported the required Python libraries.
- Checked PyTorch and Torchvision versions.
- Configured CPU/GPU execution.
- Initialized random seeds for reproducibility.

**Step 2: Dataset Creation**
- Generated a synthetic obstacle-detection dataset.
- Created RGB images containing rectangular obstacle objects.
- Prepared bounding boxes, class labels and segmentation masks.
- Converted images and annotations into PyTorch tensors.

**Step 3: Dataset Preparation**
- Divided the dataset into training and validation subsets.
- Used an 80:20 split.
- Configured PyTorch DataLoaders.
- Implemented a custom collate function for variable object counts.

**Step 4: Detector Model Integration**
- Initialized a Mask R-CNN detection model.
- Used a ResNet-50 FPN backbone.
- Replaced the classification and mask prediction heads.
- Configured the model for background and obstacle classes.

**Step 5: Optimizer Configuration**
- Integrated the SGD optimizer.
- Configured the base learning rate.
- Added momentum and weight decay parameters.

**Step 6: Linear Learning-Rate Warmup**
- Implemented the PyTorch `LinearLR` scheduler.
- Started training with a reduced learning rate.
- Gradually increased the learning rate toward the base learning rate.
- Configured the warmup duration using training steps.

**Step 7: Cosine Annealing Scheduler**
- Implemented `CosineAnnealingLR`.
- Gradually reduced the learning rate after warmup.
- Configured the minimum learning rate.
- Integrated cosine scheduling into the training loop.

**Step 8: Detector Training**
- Performed forward propagation.
- Calculated the combined Mask R-CNN loss.
- Applied backpropagation.
- Updated model parameters using SGD.
- Updated the learning rate at each training step.

**Step 9: Validation**
- Evaluated the detector using validation images.
- Calculated validation loss without updating model parameters.
- Recorded epoch-wise training and validation losses.

**Step 10: Learning-Rate Analysis**
- Recorded learning-rate values at every training step.
- Generated a learning-rate scheduling graph.
- Visualized the transition from warmup to cosine decay.

**Step 11: Inference and Visualization**
- Performed object detection on a validation image.
- Extracted predicted bounding boxes and confidence scores.
- Generated a detection visualization.

**Step 12: Model Saving and Reporting**
- Saved trained model parameters.
- Exported learning-rate history into CSV.
- Generated a JSON experiment report.
- Saved training and detection visualizations.
- Packaged the generated outputs into a ZIP file.

### 4. Learning-Rate Scheduling Architecture

**Training Pipeline:**

Input Dataset → DataLoader → Mask R-CNN Detector → Forward Propagation → Loss Calculation → Backpropagation → SGD Optimizer → Learning-Rate Scheduler → Parameter Update

**Learning-Rate Scheduling Flow:**

Low Initial Learning Rate → Linear Warmup → Base Learning Rate → Cosine Annealing → Minimum Learning Rate

### 5. Learning-Rate Scheduling Methods

| Method | Purpose |
|---|---|
| LinearLR | Gradually increases the learning rate during warmup |
| CosineAnnealingLR | Gradually decreases the learning rate using a cosine schedule |
| SGD | Updates detector parameters using calculated gradients |

### 6. Experimental Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Detection Model | Mask R-CNN |
| Backbone | ResNet-50 FPN |
| Dataset | Synthetic Obstacle Detection Dataset |
| Total Images | 100 |
| Training Split | 80% |
| Validation Split | 20% |
| Number of Classes | 2 |
| Batch Size
