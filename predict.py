import torch
import matplotlib.pyplot as plt
import os
from model_lib import get_unet_model
from data_lib import get_data_loader

def run_visualization(img_path, msk_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_unet_model().to(device)
    model.load_state_dict(torch.load("best_model.pth"))
    model.eval()

    loader = get_data_loader(img_path, msk_path, batch_size=4, shuffle=False)
    batch = next(iter(loader))
    
    with torch.no_grad():
        inputs, labels = batch["image"].to(device), batch["label"].to(device)
        outputs = torch.sigmoid(model(inputs))
        preds = (outputs > 0.5).float()

    # Create result_img folder in the root directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, "result_img")
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(4, 3, figsize=(10, 12))
    for i in range(4):
        axes[i, 0].imshow(inputs[i, 0].cpu(), cmap="gray")
        axes[i, 1].imshow(labels[i, 0].cpu(), cmap="gray")
        axes[i, 2].imshow(preds[i, 0].cpu(), cmap="gray")
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, "latest_results.png")
    plt.savefig(save_path)
    print(f"✅ Image saved in result_img/latest_results.png")
    plt.show()