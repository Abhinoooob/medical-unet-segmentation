import torch
from tqdm import tqdm
from monai.losses import DiceCELoss
from model_lib import get_unet_model
from data_lib import get_data_loader

def run_training(img_path, msk_path, epochs=25):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_unet_model().to(device)
    loader = get_data_loader(img_path, msk_path)
    
    loss_func = DiceCELoss(sigmoid=True)
    optimizer = torch.optim.Adam(model.parameters(), 1e-4)
    best_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in pbar:
            inputs, labels = batch["image"].to(device), batch["label"].to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_func(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = epoch_loss / len(loader)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), "best_model.pth")