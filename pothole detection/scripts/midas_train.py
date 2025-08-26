import sys
import torch
from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np
import os
from torchvision.transforms import Compose, ToTensor, Normalize

# ✅ Add MiDaS to Python path
sys.path.append("D:/mini project/MiDaS")
from midas.model_loader import load_model

# ✅ Force CPU usage
device = torch.device("cpu")
print(f"🔹 Using device: {device}")

# ✅ Model configuration
model_type = "dpt_large_384"
model_path = "D:/mini project/MiDaS/models/dpt_large_384.pt"

if not os.path.exists(model_path):
    raise FileNotFoundError(f"❌ Model file not found: {model_path}")

model, transform, net_w, net_h = load_model(device, model_path, model_type)
model.to(device)
model.train()

# 🔹 Define Dataset
class PotholeDepthDataset(Dataset):
    def __init__(self, image_dir, depth_dir, limit=None):
        self.image_dir = image_dir
        self.depth_dir = depth_dir
        self.image_files = sorted(os.listdir(image_dir))
        if limit:
            self.image_files = self.image_files[:limit]  # ✅ Reduce dataset size for testing
        if len(self.image_files) == 0:
            raise ValueError(f"❌ No images found in {image_dir}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        depth_path = os.path.join(self.depth_dir, self.image_files[idx])
        
        image = cv2.imread(img_path)
        if image is None:
            print(f"⚠ Warning: Missing image {img_path}, skipping.")
            return None
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (384, 384))
        image = transform({"image": image})["image"]
        image = torch.tensor(image, dtype=torch.float32).to(device)
        
        depth = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE)
        if depth is None:
            print(f"⚠ Warning: Missing depth map {depth_path}, skipping.")
            return None
        depth = cv2.resize(depth, (384, 384))  # ✅ Ensure depth map has correct size
        depth = depth.astype(np.float32) / 255.0
        depth = np.nan_to_num(depth, nan=0.0, posinf=1.0, neginf=0.0)  # ✅ Prevent NaNs
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)  # ✅ Prevent div by zero
        depth = torch.tensor(depth).unsqueeze(0).to(device)
        
        return image, depth

# ✅ Reduce dataset size for testing
train_dataset = PotholeDepthDataset("D:/mini project/pothole detection/datasets/train/images", "D:/mini project/pothole detection/datasets/train/depth_maps", limit=100)
val_dataset = PotholeDepthDataset("D:/mini project/pothole detection/datasets/valid/images", "D:/mini project/pothole detection/datasets/valid/depth_maps", limit=20)

# ✅ Filter out None values due to missing images
train_dataset = [sample for sample in train_dataset if sample is not None]
val_dataset = [sample for sample in val_dataset if sample is not None]

# ✅ Use Maximum Batch Size for CPU
batch_size = 16  # Adjust based on system memory
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# 🔹 Define Loss, Optimizer & Scheduler
optimizer = torch.optim.Adam(model.parameters(), lr=1e-6)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
loss_fn = torch.nn.MSELoss()
best_loss = float("inf")

# 🔹 Training Loop
num_epochs = 20
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    
    for batch_idx, batch in enumerate(train_loader):
        if batch is None:
            continue
        images, depth_maps = batch
        optimizer.zero_grad()
        dtype = next(model.parameters()).dtype
        images, depth_maps = images.to(dtype=dtype), depth_maps.to(dtype=dtype)
        
        predictions = model(images).unsqueeze(1)
        loss = loss_fn(predictions, depth_maps)
        
        if torch.isnan(loss):
            print(f"⚠ NaN detected in loss at epoch {epoch+1}, batch {batch_idx}")
            continue
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        print(f"Epoch {epoch+1}, Batch {batch_idx}: Predictions shape: {predictions.shape}, Target shape: {depth_maps.shape}")
    
    avg_loss = total_loss / len(train_loader)
    print(f"📢 Epoch {epoch+1}/{num_epochs}, Training Loss: {avg_loss:.4f}")
    print(f"📉 Learning Rate: {optimizer.param_groups[0]['lr']}")
    
    # 🔹 Validate
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch in val_loader:
            if batch is None:
                continue
            images, depth_maps = batch
            images = images.to(dtype=dtype)
            predictions = model(images).unsqueeze(1)
            loss = loss_fn(predictions, depth_maps)
            val_loss += loss.item()
    
    avg_val_loss = val_loss / len(val_loader)
    print(f"📢 Epoch {epoch+1}/{num_epochs}, Validation Loss: {avg_val_loss:.4f}")
    print(f"🔍 Current Validation Loss: {avg_val_loss:.4f}, Best Loss: {best_loss:.4f}")
    
    scheduler.step(avg_val_loss)
    
    if avg_val_loss < best_loss:
        best_loss = avg_val_loss
        torch.save(model.state_dict(), "best_midas_pothole.pth")
        print("✅ Best Model Saved")
    
print("🎉 MiDaS Training Complete!")
