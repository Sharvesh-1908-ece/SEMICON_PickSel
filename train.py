import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from run import AdvancedEDSR, NAFNet  # Import architectures from run.py
import argparse

class DummyDataset(Dataset):
    """Placeholder dataset for demonstration purposes."""
    def __init__(self, length=1000):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Returns (Noisy_LR, Clean_HR)
        return torch.randn(1, 128, 128), torch.randn(1, 128, 128)

def train_model(model_name, epochs=30, batch_size=16, lr=1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {model_name} on {device}")
    
    if model_name == "EDSR":
        model = AdvancedEDSR().to(device)
        criterion = nn.MSELoss() # L2 Loss for smoothness
    else:
        model = NAFNet(width=64).to(device)
        criterion = nn.L1Loss()  # L1 + Perceptual (Mocked here for simplicity)
        
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    dataset = DummyDataset()
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for batch_idx, (noisy, clean) in enumerate(dataloader):
            noisy, clean = noisy.to(device), clean.to(device)
            
            optimizer.zero_grad()
            outputs = model(noisy)
            loss = criterion(outputs, clean)
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        scheduler.step()
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {epoch_loss/len(dataloader):.4f}")
        
    os.makedirs("models", exist_ok=True)
    save_path = f"models/{model_name.lower()}_final.pth"
    torch.save({"model_state_dict": model.state_dict()}, save_path)
    print(f"Saved {model_name} to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=["EDSR", "NAFNet"], required=True)
    args = parser.parse_args()
    train_model(args.model)
