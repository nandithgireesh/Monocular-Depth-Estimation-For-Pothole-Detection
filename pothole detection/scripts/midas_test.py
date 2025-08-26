import sys
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset
import os

# ✅ Add MiDaS to Python path
sys.path.append("D:/mini project/MiDaS")
from midas.model_loader import load_model

# ✅ Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔹 Using device: {device}")

# ✅ Model configuration
model_type = "dpt_large_384"
model_path = "D:/mini project/MiDaS/models/dpt_large_384.pt"
trained_model_path = "best_midas_pothole.pth"

# ✅ Ensure trained model exists
if not os.path.exists(trained_model_path):
    raise FileNotFoundError(f"❌ Trained model not found: {trained_model_path}")

# ✅ Load MiDaS Model
model, transform, net_w, net_h = load_model(device, model_path, model_type)
model.load_state_dict(torch.load(trained_model_path))
model.to(device)
model = model.to(torch.float32)  # ✅ Convert model to float32 for stability
model.eval()

# ✅ Detect Model Data Type
dtype = torch.float32  # Force float32 to prevent NaNs
print(f"🔍 Model dtype: {dtype}")

print("✅ Trained model loaded successfully.")

def preprocess_image(frame, target_size=(384, 384)):
    """
    Preprocess image for depth prediction
    
    Args:
        frame (numpy.ndarray): Input image
        target_size (tuple): Target size for model input
    
    Returns:
        torch.Tensor: Preprocessed image tensor
    """
    # Convert BGR to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Resize with aspect ratio preservation
    h, w = frame.shape[:2]
    aspect_ratio = w / h
    
    if w > h:
        new_w = target_size[0]
        new_h = int(new_w / aspect_ratio)
    else:
        new_h = target_size[1]
        new_w = int(new_h * aspect_ratio)
    
    frame_resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Pad to target size
    pad_h = target_size[1] - new_h
    pad_w = target_size[0] - new_w
    
    frame_padded = cv2.copyMakeBorder(
        frame_resized, 
        0, pad_h, 
        0, pad_w, 
        cv2.BORDER_CONSTANT, 
        value=[0, 0, 0]
    )
    
    # Transform frame
    input_frame = transform({"image": frame_padded})["image"]
    input_tensor = torch.tensor(input_frame, dtype=dtype).unsqueeze(0).to(device)
    
    return input_tensor, frame_padded

def process_frame(frame):
    """
    Process a single frame to generate depth map
    
    Args:
        frame (numpy.ndarray): Input image frame
    
    Returns:
        tuple: Original frame and depth map
    """
    # Preprocess image
    input_tensor, preprocessed_frame = preprocess_image(frame)
    
    # Predict depth
    with torch.no_grad():
        depth_prediction = model(input_tensor).squeeze().cpu().numpy()
    
    # Normalize depth map
    depth_normalized = (depth_prediction - depth_prediction.min()) / (depth_prediction.max() - depth_prediction.min())
    
    # Resize depth map to original frame size
    depth_resized = cv2.resize(depth_normalized, (frame.shape[1], frame.shape[0]))
    
    return frame, depth_resized

def real_time_depth_mapping():
    """
    Perform real-time depth mapping using webcam
    """
    # Open webcam
    cap = cv2.VideoCapture(0)  # 0 is usually the default webcam
    
    if not cap.isOpened():
        print("❌ Error: Could not open webcam.")
        return
    
    try:
        while True:
            # Read frame from webcam
            ret, frame = cap.read()
            
            if not ret:
                print("❌ Failed to grab frame")
                break
            
            # Flip the frame horizontally to make it mirror-like (more natural for showing objects)
            frame = cv2.flip(frame, 1)
            
            # Process frame
            original_frame, depth_map = process_frame(frame)
            
            # Apply colormap to depth
            depth_colored = cv2.applyColorMap((depth_map * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
            
            # Add text instructions
            cv2.putText(original_frame, 
                        "Show pothole image to camera", 
                        (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        1, 
                        (0, 255, 0), 
                        2)
            
            # Combine original and depth map side by side
            combined_frame = np.hstack((original_frame, depth_colored))
            
            # Display the combined frame
            cv2.imshow('Real-time Pothole Depth Mapping', combined_frame)
            
            # Break loop on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    finally:
        # Release resources
        cap.release()
        cv2.destroyAllWindows()

# ✅ Run Real-time Depth Mapping
if __name__ == "__main__":
    real_time_depth_mapping()