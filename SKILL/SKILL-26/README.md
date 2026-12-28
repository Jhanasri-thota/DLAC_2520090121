# DLAC SKILL 26
## ResNet Residual Connections and EfficientNet Scaling for Visual Feature Extraction

### 1. Objective

To understand and implement ResNet residual connections and EfficientNet compound scaling for visual feature extraction using PyTorch.

This experiment demonstrates how residual connections improve information and gradient flow in deep neural networks and how EfficientNet scales network depth, width, and input resolution to build efficient CNN architectures.

### 2. Tools and Technologies Used

- Google Colab
- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- PIL
- JSON

### 3. Concepts Covered

**ResNet (Residual Network):**

ResNet is a deep convolutional neural network architecture that uses residual connections to help train deeper networks.

**Residual Connections:**

Residual connections provide a shortcut path that allows the input to bypass one or more convolutional layers.

Formula:

`Output = F(x) + x`

Where:
- `x` represents the input.
- `F(x)` represents the output of the convolutional layers.
- The addition combines the transformed features with the original input.

**Projection Shortcut:**

When input and output dimensions differ, a 1×1 convolution is used to match their dimensions before addition.

**Gradient Flow:**

Residual connections provide an alternative path for gradients during backpropagation, helping reduce the vanishing-gradient problem in deep networks.

**EfficientNet:**

EfficientNet is a CNN architecture that balances model efficiency and accuracy using compound scaling.

**Compound Scaling:**

EfficientNet scales three network dimensions:

1. Depth – Number of layers in the network.
2. Width – Number of channels in each layer.
3. Resolution – Input image dimensions.

Compound scaling formula:

`Depth = α^φ`

`Width = β^φ`

`Resolution = γ^φ`

Where:
- `α` represents the depth scaling constant.
- `β` represents the width scaling constant.
- `γ` represents the resolution scaling constant.
- `φ` represents the compound scaling coefficient.

### 4. Implementation Overview

The experiment was implemented using a synthetic image containing geometric shapes and visual patterns.

The following operations were performed:

1. Imported PyTorch, Torchvision, NumPy, Pandas, and Matplotlib.
2. Created a synthetic input image.
3. Preprocessed the image and converted it into a PyTorch tensor.
4. Implemented a custom residual block using convolution, batch normalization, and ReLU.
5. Demonstrated identity shortcut connections.
6. Implemented projection shortcuts to handle changes in dimensions.
7. Visualized transformed features, shortcut features, and combined residual features.
8. Performed backpropagation to verify gradient flow.
9. Used ResNet-50 as a feature extractor by removing its final classification layer.
10. Extracted visual features using EfficientNet-B0 and EfficientNet-B1.
11. Visualized intermediate feature maps.
12. Demonstrated EfficientNet compound scaling using depth, width, and resolution factors.
13. Compared feature tensor sizes and extraction times.
14. Saved model weights, experiment reports, visualizations
