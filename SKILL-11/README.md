# VisionPort - Skill 11: PyTorch-to-ONNX Export & Graph Validation

This project provides an automated pipeline to export a pre-trained PyTorch model into the ONNX (Open Neural Network Exchange) format, validate the exported graph structure, and conduct comparative performance benchmarking between PyTorch and ONNX Runtime CPU executors.

## Table of Contents
- [Project Structure](#project-structure)
- [Pipeline Workflow](#pipeline-workflow)
- [Requirements & Dependencies](#requirements--dependencies)
- [Validation & Benchmarking Metrics](#validation--benchmarking-metrics)
- [Generated Artifacts](#generated-artifacts)

---

## Project Structure
```text
/content/skill11_artifacts/
├── graphs/
│   └── latency_comparison.png         # Bar chart comparing PyTorch vs ONNX Runtime latency
└── results/
    ├── mobilenet_v2.onnx               # Exported ONNX model graph
    ├── performance_comparison.csv     # Performance statistics dataset
    └── validation_report.txt          # Export, validation, and system summary report
```

---

## Pipeline Workflow

1. **Dependencies Setup**: Installs `onnx`, `onnxruntime`, `torch`, `torchvision`, and `tabulate` libraries.
2. **Model Selection**: Loads a lightweight, pre-trained `MobileNetV2` model from Torchvision and locks it in `.eval()` mode.
3. **ONNX Export**: Exports the model graph using `torch.onnx.export` with optimizations (dynamic axes configurations, constant folding, and explicit input/output designations).
4. **Graph Validation**: Loads the model back into ONNX structure checking libraries (`onnx.checker.check_model`) to ensure mathematical/architectural schema validity.
5. **Runtime Benchmarking**: Compares native PyTorch execution with ONNX Runtime (`CPUExecutionProvider`) across 50 execution loops following a 10-iteration warmup.
6. **Archiving & Download**: Consolidates all visual and statistical artifacts into a packaged submission `.zip` file and triggers a direct browser download.

---

## Requirements & Dependencies
- Python 3.x
- PyTorch
- Torchvision
- ONNX
- ONNX Runtime
- Pandas / NumPy / Matplotlib
- Tabulate

---

## Validation & Benchmarking Metrics

During validation and performance analysis, the following properties are extracted:
- **Graph Schema Validity**: Confirms the integrity of structural mathematical operator links.
- **ONNX Graph Nodes**: The total amount of individual nodes/layers optimized in the final ONNX graph representation.
- **Average Latency (ms)**: Mean computational time spent in executing a forward pass on a 224x224 RGB image input.
- **Speedup Factor**: Quantified ratio indicating performance boost obtained using the optimized ONNX runtime provider relative to PyTorch native execution.
