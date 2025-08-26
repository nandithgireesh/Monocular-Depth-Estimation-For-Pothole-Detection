import sys
import os
import cv2
import torch
import numpy as np
from ultralytics import YOLO
import time
import warnings

# Suppress timm warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# Fix MiDaS import
midas_path = "D:/mini project/MiDaS"
if os.path.exists(midas_path):
    sys.path.insert(0, midas_path)
else:
    raise FileNotFoundError(f"MiDaS not found at: {midas_path}")

from midas.model_loader import load_model

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load models
yolo_model = YOLO("yolov8n.pt").to(device)  # Replace with your trained model
model_type = "dpt_large_384"
model, transform, net_w, net_h = load_model(device, os.path.join(midas_path, "models/dpt_large_384.pt"), model_type)

# Convert model to float32 to match input tensor
model = model.float()  # This is the critical fix
model.eval()

# Webcam setup
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Initialize FPS variables
prev_time = 0
fps = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Start timer for FPS calculation
    start_time = time.time()
    
    # YOLOv8 Detection
    detections = yolo_model(frame, verbose=False)[0]
    annotated = detections.plot()
    
    # MiDaS Depth Estimation
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Transform and convert to tensor properly
    img_transformed = transform({"image": img_rgb})["image"]
    img_tensor = torch.from_numpy(img_transformed).unsqueeze(0).float().to(device)
    
    with torch.no_grad():
        depth = model(img_tensor)
        depth = torch.nn.functional.interpolate(
            depth.unsqueeze(1),
            size=frame.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()
    
    # Normalize depth
    depth_norm = (depth - depth.min()) / (depth.max() - depth.min())
    depth_colormap = cv2.applyColorMap((depth_norm * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
    
    # Combine results
    combined = cv2.addWeighted(annotated, 0.7, depth_colormap, 0.3, 0)
    
    # Calculate FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time
    
    # Display FPS
    cv2.putText(combined, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow("YOLOv8 + MiDaS", combined)
    
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()