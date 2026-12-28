# DLAC SKILL 25
## CNN Foundations for Vision: Convolution, Feature Maps and Receptive Fields

### 1. Objective

To understand the fundamental concepts of Convolutional Neural Networks (CNNs) used in computer vision by implementing convolution operations, feature-map extraction, activation functions, pooling, stride, padding, and receptive-field calculations using PyTorch.

### 2. Tools and Technologies Used

- Google Colab
- Python
- PyTorch
- NumPy
- Matplotlib
- Pandas
- JSON

### 3. Concepts Covered

**Convolution:**  
Convolution is the operation of applying a small filter (kernel) over an input image to extract useful visual patterns such as edges, lines, and textures.

**Feature Maps:**  
Feature maps are the outputs generated after applying convolution filters to an input image. Each feature map highlights particular visual features.

**ReLU Activation:**  
ReLU (Rectified Linear Unit) is an activation function that converts negative values to zero while keeping positive values unchanged.

Formula:

`ReLU(x) = max(0, x)`

**Stride:**  
Stride determines how many pixels the filter moves across the input image during convolution.

**Padding:**  
Padding adds extra pixels, usually zeros, around the input image to control the output dimensions.

**Max Pooling:**  
Max pooling reduces the spatial dimensions of feature maps by selecting the maximum value from each pooling region.

**Receptive Field:**  
The receptive field is the region of the original input image that influences a particular feature-map value.

### 4. Implementation Overview

The experiment was implemented using a synthetic grayscale image containing different geometric patterns, including lines, rectangles, circles, and diagonal shapes.

The following operations were performed:

1. Generated a synthetic input image.
2. Created convolution kernels for identity, horizontal edge detection, vertical edge detection, sharpening, and blurring.
3. Applied convolution using PyTorch.
4. Visualized the resulting feature maps.
5. Demonstrated ReLU activation.
6. Compared convolution output dimensions using different stride and padding values.
7. Applied max pooling to reduce feature-map dimensions.
8. Calculated receptive fields across multiple CNN layers.
9. Built a simple CNN architecture and extracted intermediate feature maps.
10. Saved experiment results, visualizations, model weights, and reports.

### 5. CNN Architecture

The demonstration CNN uses the following architecture:

| Layer | Configuration |
|---|---|
| Input | 1-channel grayscale image |
| Convolution 1 | 1 → 16 channels |
| Activation | ReLU |
| Pooling 1 | Max Pooling |
| Convolution 2 | 16 → 32 channels |
| Activation | ReLU |
| Pooling 2 | Max Pooling |
| Flatten | Converts feature maps into a vector |
| Fully Connected | Final output layer |

### 6. Receptive Field Calculation

The receptive field is calculated using:

`r(l) = r(l-1) + (k(l) - 1) × j(l-1)`

Where:

- `r(l)` = receptive field at the current layer.
- `k(l)` = kernel size.
- `j(l-1)` = effective jump from the previous layer.

The effective jump is calculated using:

`j(l) = j(l-1) × s(l)`

Where `s(l)` represents the stride.

These calculations demonstrate how deeper CNN layers capture information from increasingly larger regions of the original image.

### 7. Expected Output Files

The notebook generates the following files:

| File Name | Description |
|---|---|
| `input
