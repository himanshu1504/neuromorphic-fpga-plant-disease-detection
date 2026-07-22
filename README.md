# Neuromorphic FPGA Plant Disease Detection

## Overview

This project implements a neuromorphic computing pipeline for plant disease detection using Spiking Neural Networks (SNNs) with FPGA deployment support.

The workflow includes image preprocessing, dataset preparation, SNN model training, and exporting FPGA-compatible weight files for hardware implementation.

## Features

- Plant disease image preprocessing
- Dataset generation for training
- Spiking Neural Network (SNN) training
- FPGA weight export
- Lightweight model for embedded deployment
- Generation of FPGA memory files

## Project Structure

```
create_dataset.py
train.py
train2.py
train3.py
export_weights.py
export_weights2.py
export_weights3.py
weights.mem
fpga_weights.mem
```

## Tech Stack

- Python
- PyTorch
- NumPy
- OpenCV
- Neuromorphic Computing
- FPGA

## Workflow

1. Prepare plant disease dataset
2. Train the neural network
3. Generate optimized FPGA weights
4. Export memory files
5. Deploy on FPGA

## Applications

- Smart Agriculture
- Precision Farming
- Edge AI
- Low-power Embedded Systems

## Future Improvements

- Real-time FPGA inference
- Optimized SNN architecture
- Quantization-aware training
- Hardware acceleration
