# AI-Based Restoration of Degraded Images

This repository contains our final submission for the KLA Hackathon. 
Our solution utilizes a Heterogeneous Neural Ensemble to break the Perception-Distortion Bound. We dynamically blend an L2-optimized Advanced EDSR network with a high-frequency NAFNet using an 80/20 weighted split alongside 8x Test-Time Augmentation (TTA).

## Setup
Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Execution
Run the script passing the input and output directory paths:
```bash
python run.py <input-dir> <output-dir>
```

The script will:
1. Parse all `.npy` files from the input directory.
2. Filter out macOS artifacts if present.
3. Process each image through our dual-model TTA ensemble.
4. Save the cleanly restored, `[0,1]` clipped array to the output directory.

## Architecture
- **EDSR (80%)**: Focuses on removing extreme Gaussian noise and preventing checkerboard artifacts.
- **NAFNet (20%)**: Reconstructs high-frequency edge structures.
