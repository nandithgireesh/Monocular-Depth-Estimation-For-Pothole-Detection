import os

depth_dir = "D:/mini project/pothole detection/datasets/train/depth_maps"  # Change for validation/test sets

# ✅ List Missing Depth Maps
image_files = set(f.replace(".jpg", "") for f in os.listdir("D:/mini project/pothole detection/datasets/train/images"))
depth_files = set(f.replace(".jpg", "") for f in os.listdir(depth_dir))

missing_files = image_files - depth_files

if missing_files:
    print(f"⚠ Missing Depth Maps: {len(missing_files)}")
    print("\n".join(missing_files))
else:
    print("✅ All depth maps are present!")