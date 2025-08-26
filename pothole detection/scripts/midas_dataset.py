import os
import cv2
import torch
import numpy as np
from ultralytics import YOLO

# ✅ Load YOLO Model
device = "cuda" if torch.cuda.is_available() else "cpu"
yolo_model = YOLO("runs/detect/train18/weights/best.pt").to(device)

# ✅ Load MiDaS Model
midas = torch.hub.load("intel-isl/MiDaS", "DPT_Large").to(device)
midas.eval()

# ✅ Load MiDaS Transforms
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.dpt_transform  # Use DPT_Large-specific transform

# ✅ Dataset Paths
dataset_dirs = {

    "train": "D:/mini project/pothole detection/datasets/train/images",
    "val": "D:/mini project/pothole detection/datasets/valid/images",
    "test": "D:/mini project/pothole detection/datasets/test/images"
}

# ✅ Output Directories
output_dirs = {
    "train": "D:/mini project/pothole detection/datasets/train/potholes",
    "val": "D:/mini project/pothole detection/datasets/valid/potholes",
    "test": "D:/mini project/pothole detection/datasets/test/potholes"
}
depth_dirs = {
    "train": "D:/mini project/pothole detection/datasets/train/depth_maps",
    "val": "D:/mini project/pothole detection/datasets/valid/depth_maps",
    "test": "D:/mini project/pothole detection/datasets/test/depth_maps"
}
color_depth_dirs = {
    "train": "D:/mini project/pothole detection/datasets/train/color_depth_maps",
    "val": "D:/mini project/pothole detection/datasets/valid/color_depth_maps",
    "test": "D:/mini project/pothole detection/datasets/test/color_depth_maps"
}

# ✅ Ensure Directories Exist
for path in output_dirs.values():
    os.makedirs(path, exist_ok=True)
for path in depth_dirs.values():
    os.makedirs(path, exist_ok=True)
for path in color_depth_dirs.values():
    os.makedirs(path, exist_ok=True)

# ✅ Function to Process Images
def process_image(image_path, output_path, depth_path, color_depth_path):
    image = cv2.imread(image_path)
    frame_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 🔹 Run YOLO Detection
    results = yolo_model.predict(image, conf=0.3, iou=0.5, device=device)

    for result in results:
        for box in result.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box)

            # 🔹 Crop Pothole ROI
            pothole_roi = frame_rgb[y1:y2, x1:x2]

            # ❌ *Skip if Bounding Box is Too Small*
            if pothole_roi.size == 0 or pothole_roi.shape[0] < 10 or pothole_roi.shape[1] < 10:
                print(f"⚠ Skipping small/empty bounding box in {image_path}")
                continue

            # 🔹 Apply MiDaS Depth Estimation
            input_tensor = transform(pothole_roi).to(device)
            input_tensor = input_tensor.unsqueeze(0) if len(input_tensor.shape) == 3 else input_tensor

            with torch.no_grad():
                depth_prediction = midas(input_tensor)
                depth_prediction = depth_prediction.squeeze().cpu().numpy()

            # ❌ *Skip if Depth Map is Invalid*
            if depth_prediction.max() == depth_prediction.min():
                print(f"⚠ Skipping depth map due to invalid values for {image_path}")
                continue

            # ✅ Normalize Depth Map
            depth_map = (depth_prediction - depth_prediction.min()) / (depth_prediction.max() - depth_prediction.min())
            depth_map = (depth_map * 255).astype(np.uint8)

            # ✅ Save Data
            cv2.imwrite(output_path, cv2.cvtColor(pothole_roi, cv2.COLOR_RGB2BGR))
            cv2.imwrite(depth_path, depth_map)
            cv2.imwrite(color_depth_path, cv2.applyColorMap(depth_map, cv2.COLORMAP_MAGMA))

# 🔹 Process Each Dataset Split
for split, img_dir in dataset_dirs.items():
    for filename in os.listdir(img_dir):
        if filename.endswith(".jpg") or filename.endswith(".png"):
            img_path = os.path.join(img_dir, filename)
            output_pothole_path = os.path.join(output_dirs[split], filename)
            output_depth_path = os.path.join(depth_dirs[split], filename)
            output_color_depth_path = os.path.join(color_depth_dirs[split], filename)

            process_image(img_path, output_pothole_path, output_depth_path, output_color_depth_path)
            print(f"✅ Processed: {split}/{filename}")

print("🎉 Dataset Creation Complete! Ready for MiDaS Training.")