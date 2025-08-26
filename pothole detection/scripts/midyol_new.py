import os
import cv2
import torch
import logging
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
from ultralytics import YOLO
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

class PotholeDetector:
    def __init__(
        self, 
        yolo_model_path: str, 
        severity_thresholds: Optional[dict] = None,
        output_dir: str = 'pothole_results'
    ):
        """
        Initialize Pothole Detection System
        """
        # Create output directory
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        # Device configuration
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

        # Default severity thresholds
        self.SEVERITY_THRESHOLDS = severity_thresholds or {
            "shallow": 0.3,
            "moderate": 0.6,
            "severe": 1.0
        }

        # Load models
        try:
            self.yolo_model = YOLO(yolo_model_path).to(self.device)
            self.midas = torch.hub.load("intel-isl/MiDaS", "DPT_Large", trust_repo=True).to(self.device)
            self.midas.eval()
            midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
            self.transform = midas_transforms.dpt_transform
            logger.info("Models loaded successfully (YOLO + MiDaS Large)")
        except Exception as e:
            logger.error(f"Model loading failed: {e}")
            raise

    def _classify_severity(self, avg_depth: float) -> str:
        """Classify pothole severity based on depth."""
        if avg_depth < self.SEVERITY_THRESHOLDS["shallow"]:
            return "Shallow"
        elif avg_depth < self.SEVERITY_THRESHOLDS["moderate"]:
            return "Moderate"
        else:
            return "Severe"

    def process_and_visualize_image(self, image_path: str) -> Optional[List[Tuple]]:
        """
        Detect potholes, estimate depth, and create visualizations
        """
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            logger.error(f"Cannot read image: {image_path}")
            return None

        # Convert to RGB
        frame_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Detect potholes using YOLO
        results = self.yolo_model.predict(image, conf=0.3, iou=0.5, device=self.device)
        pothole_severity_results = []

        if not results[0].boxes:
            logger.warning("No potholes detected.")
            return None

        for box in results[0].boxes.xyxy:
            x1, y1, x2, y2 = map(int, box)
            pothole_roi = frame_rgb[y1:y2, x1:x2]
            if pothole_roi.size == 0 or pothole_roi.shape[0] < 10 or pothole_roi.shape[1] < 10:
                logger.warning(f"Skipping small ROI in {image_path}")
                continue

            # Depth estimation
            input_tensor = self.transform(pothole_roi).unsqueeze(0).to(self.device)
            with torch.no_grad():
                depth_prediction = self.midas(input_tensor).squeeze().cpu().numpy()
            depth_map = (depth_prediction - depth_prediction.min()) / (depth_prediction.max() - depth_prediction.min())
            avg_depth = np.mean(depth_map)
            severity = self._classify_severity(avg_depth)
            pothole_severity_results.append((x1, y1, x2, y2, severity, avg_depth))

        return pothole_severity_results

def main():
    """Main function to execute pothole detection on video."""
    yolo_model_path = "D:/mini project/runs/detect/train18/weights/best.pt"
    image_path = "test_images/pothole_example.jpg"  # Change this to your image path
    
    detector = PotholeDetector(yolo_model_path)
    results = detector.process_and_visualize_image(image_path)
    
    if results:
        for res in results:
            logger.info(f"Detected Pothole: {res}")
    else:
        logger.info("No potholes detected.")

if __name__ == "__main__":
    main()