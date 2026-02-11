import os
from train import run_training
from predict import run_visualization

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_PATH = os.path.join(BASE_DIR, "data", "images", "*.png")
MSK_PATH = os.path.join(BASE_DIR, "data", "mask", "*.png")

if __name__ == "__main__":
    run_training(IMG_PATH, MSK_PATH, epochs=25)
    run_visualization(IMG_PATH, MSK_PATH)