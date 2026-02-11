# Medical Image Segmentation with U-Net

A modular PyTorch implementation for segmenting medical images using MONAI.

## Project Structure
- `main.py`: Entry point to run training and prediction.
- `train.py`: Logic for the training loop.
- `predict.py`: Logic for generating and saving visual results.
- `model_lib.py`: U-Net architecture definition.
- `data_lib.py`: Data loading and MONAI transformation pipeline.

## Setup
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt