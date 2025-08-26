import cv2
import torch
import time
import numpy as np

# Ensure PyTorch uses GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Define the MiDaS model type
model_type = "DPT_Large"  # Options: "DPT_Large", "DPT_Hybrid", "MiDaS_small"

try:
    # Force reload to avoid corrupted files
    midas = torch.hub.load("intel-isl/MiDaS", model_type, force_reload=True)
    midas.to(device)
    midas.eval()
except Exception as e:
    print(f"Error loading MiDaS model: {e}")
    exit()

# Load MiDaS transformations
try:
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", force_reload=True)
    transform = midas_transforms.dpt_transform if "DPT" in model_type else midas_transforms.small_transform
except Exception as e:
    print(f"Error loading MiDaS transforms: {e}")
    exit()

# Open webcam
camera_index = 0  # Change if multiple cameras are connected
cap = cv2.VideoCapture(camera_index)

if not cap.isOpened():
    print("Error: Cannot open camera")
    exit()

while cap.isOpened():
    success, img = cap.read()
    if not success:
        print("Failed to capture image")
        break

    start_time = time.time()

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
    input_batch = transform(img_rgb).to(device)  # Apply MiDaS transformation

    # Depth prediction
    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img.shape[:2],
            mode="bicubic",
            align_corners=False
        ).squeeze()

    depth_map = prediction.cpu().numpy()
    depth_map = cv2.normalize(depth_map, None, 0, 1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_64F)

    fps = 1 / (time.time() - start_time)

    # Convert depth map to color for visualization
    depth_map = (depth_map * 255).astype(np.uint8)
    depth_map = cv2.applyColorMap(depth_map, cv2.COLORMAP_MAGMA)

    # Display FPS on the original image
    cv2.putText(img, f'FPS: {int(fps)}', (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 2)

    # Show original and depth map side by side
    cv2.imshow('Original Image', img)
    cv2.imshow('Depth Map', depth_map)

    if cv2.waitKey(1) & 0xFF == 27:  # Exit on 'ESC' key
        break

cap.release()
cv2.destroyAllWindows()
