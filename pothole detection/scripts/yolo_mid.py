import os
import cv2
import torch
import logging
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
from ultralytics import YOLO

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
       
        Args:
            yolo_model_path (str): Path to pre-trained YOLO model
            severity_thresholds (dict, optional): Custom depth thresholds for severity
            output_dir (str, optional): Directory to save results
        """
        # Create output directory
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        # Device configuration
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

        # Default severity thresholds
        self.SEVERITY_THRESHOLDS = severity_thresholds or {
            "shallow": 0.3,   # Depth < 30% of max depth → Shallow
            "moderate": 0.6,  # Depth 30-60% → Moderate
            "severe": 1.0     # Depth > 60% → Severe
        }

        # Load models
        try:
            self.yolo_model = YOLO(yolo_model_path).to(self.device)
           
            # Load MiDaS Large model instead of DPT_Hybrid
            self.midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_large").to(self.device)
            self.midas.eval()
           
            # Load MiDaS transforms for the large model
            midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
           
            # Use appropriate transform for MiDaS Large
            self.transform = midas_transforms.default_transform
           
            logger.info("Models loaded successfully")
            logger.info("Using MiDaS Large model for depth estimation")
        except Exception as e:
            logger.error(f"Model loading failed: {e}")
            raise

    def process_and_visualize_image(self, image_path: str) -> Optional[List[Tuple]]:
        """
        Detect potholes, estimate depth, and create comprehensive visualizations
       
        Args:
            image_path (str): Path to input image
       
        Returns:
            Optional list of pothole detection results
        """
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            logger.error(f"Cannot read image: {image_path}")
            return None

        # Convert to RGB for processing
        frame_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Detect potholes using YOLO
        results = self.yolo_model.predict(
            image,
            conf=0.3,  # Confidence threshold
            iou=0.5,   # Intersection over Union threshold
            device=self.device
        )

        # Check if any potholes were detected
        if len(results[0].boxes) == 0:
            logger.info(f"No potholes detected in {image_path}")
            return []

        pothole_severity_results = []

        # Create a figure for multiple subplots
        fig, axes = plt.subplots(len(results[0].boxes), 3, figsize=(15, 5 * len(results[0].boxes)))
       
        # Ensure axes is always a 2D array
        if len(results[0].boxes) == 1:
            axes = axes.reshape(1, -1)

        for idx, box in enumerate(results[0].boxes.xyxy):
            x1, y1, x2, y2 = map(int, box)
           
            # Crop pothole ROI
            pothole_roi = frame_rgb[y1:y2, x1:x2]
           
            # Validate ROI
            if pothole_roi.size == 0 or pothole_roi.shape[0] < 10 or pothole_roi.shape[1] < 10:
                logger.warning(f"Skipping small ROI in {image_path}")
                continue
           
            # MiDaS Large expects specific input dimensions
            # Process pothole ROI for depth estimation
            input_tensor = self.transform(pothole_roi).to(self.device)
            input_tensor = input_tensor.unsqueeze(0) if len(input_tensor.shape) == 3 else input_tensor

            with torch.no_grad():
                depth_prediction = self.midas(input_tensor)
               
                # MiDaS Large returns the inverse depth, so we invert it back
                depth_prediction = torch.reciprocal(depth_prediction + 1e-6)
                depth_prediction = depth_prediction.squeeze().cpu().numpy()

            # Normalize depth map for visualization
            depth_map = (depth_prediction - depth_prediction.min()) / (depth_prediction.max() - depth_prediction.min() + 1e-10)
            avg_depth = np.mean(depth_map)

            # Classify severity
            severity = self._classify_severity(avg_depth)

            # Store results
            pothole_severity_results.append((x1, y1, x2, y2, severity, avg_depth))

            # Visualization
            # Original image with bounding box
            axes[idx, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            axes[idx, 0].add_patch(plt.Rectangle((x1, y1), x2-x1, y2-y1,
                                     fill=False, edgecolor='red', linewidth=2))
            axes[idx, 0].set_title(f'Detected Pothole {idx+1}')
            axes[idx, 0].axis('off')

            # Cropped pothole ROI
            axes[idx, 1].imshow(pothole_roi)
            axes[idx, 1].set_title(f'Pothole ROI {idx+1}')
            axes[idx, 1].axis('off')

            # Depth map visualization
            depth_heatmap = axes[idx, 2].imshow(depth_map, cmap='plasma')  # Changed to plasma colormap for better depth visualization
            axes[idx, 2].set_title(f'Depth Map - {severity} (Avg: {avg_depth:.2f})')
            axes[idx, 2].axis('off')
           
            # Add colorbar
            plt.colorbar(depth_heatmap, ax=axes[idx, 2], fraction=0.046, pad=0.04)

        # Adjust layout and save
        plt.tight_layout()
        output_path = os.path.join(
            self.output_dir,
            f"{os.path.splitext(os.path.basename(image_path))[0]}_pothole_analysis.png"
        )
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Pothole analysis saved: {output_path}")

        return pothole_severity_results

    def process_video(self, video_path: str, output_video_path: Optional[str] = None,
                      save_frames: bool = False, frames_dir: Optional[str] = None) -> None:
        """
        Process video for pothole detection and depth estimation
       
        Args:
            video_path (str): Path to input video
            output_video_path (str, optional): Path to save output video
            save_frames (bool): Whether to save individual frames
            frames_dir (str, optional): Directory to save frames
        """
        if save_frames and frames_dir is None:
            frames_dir = os.path.join(self.output_dir, "video_frames")
            os.makedirs(frames_dir, exist_ok=True)
           
        # Initialize video capture
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Cannot open video: {video_path}")
            return
           
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
       
        # Initialize video writer if output path is provided
        if output_video_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
       
        frame_count = 0
       
        logger.info(f"Processing video: {video_path}")
       
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
               
            # Process every 5th frame for efficiency
            if frame_count % 5 == 0:
                logger.info(f"Processing frame {frame_count}")
               
                # Convert to RGB for processing
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
               
                # Detect potholes
                results = self.yolo_model.predict(
                    frame_rgb,
                    conf=0.3,
                    iou=0.5,
                    device=self.device
                )
               
                # Draw bounding boxes and add severity labels
                for box in results[0].boxes.xyxy:
                    x1, y1, x2, y2 = map(int, box)
                   
                    # Crop pothole ROI
                    pothole_roi = frame_rgb[y1:y2, x1:x2]
                   
                    # Skip small ROIs
                    if pothole_roi.size == 0 or pothole_roi.shape[0] < 10 or pothole_roi.shape[1] < 10:
                        continue
                       
                    # Process for depth estimation
                    input_tensor = self.transform(pothole_roi).to(self.device)
                    input_tensor = input_tensor.unsqueeze(0)
                   
                    with torch.no_grad():
                        depth_prediction = self.midas(input_tensor)
                        depth_prediction = torch.reciprocal(depth_prediction + 1e-6)
                        depth_prediction = depth_prediction.squeeze().cpu().numpy()
                       
                    # Normalize depth
                    depth_map = (depth_prediction - depth_prediction.min()) / (depth_prediction.max() - depth_prediction.min() + 1e-10)
                    avg_depth = np.mean(depth_map)
                   
                    # Classify severity
                    severity = self._classify_severity(avg_depth)
                   
                    # Set color based on severity
                    if severity == "Shallow":
                        color = (0, 255, 0)  # Green
                    elif severity == "Moderate":
                        color = (0, 165, 255)  # Orange
                    else:
                        color = (0, 0, 255)  # Red
                       
                    # Draw bounding box and label
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{severity} ({avg_depth:.2f})", (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
               
                # Save processed frame if requested
                if save_frames:
                    frame_path = os.path.join(frames_dir, f"frame_{frame_count:04d}.jpg")
                    cv2.imwrite(frame_path, frame)
                   
            # Write frame to output video
            if output_video_path:
                out.write(frame)
               
            frame_count += 1
           
        # Release resources
        cap.release()
        if output_video_path:
            out.release()
            logger.info(f"Output video saved: {output_video_path}")

    def _classify_severity(self, avg_depth: float) -> str:
        """
        Classify pothole severity based on depth
       
        Args:
            avg_depth (float): Normalized average depth
       
        Returns:
            str: Severity classification
        """
        if avg_depth < self.SEVERITY_THRESHOLDS["shallow"]:
            return "Shallow"
        elif avg_depth < self.SEVERITY_THRESHOLDS["moderate"]:
            return "Moderate"
        else:
            return "Severe"

    def batch_process(self, images_dir: str) -> dict:
        """
        Process a batch of images in a directory
       
        Args:
            images_dir (str): Directory containing images
           
        Returns:
            dict: Summary of pothole detection results
        """
        summary = {
            "total_images": 0,
            "images_with_potholes": 0,
            "total_potholes": 0,
            "severity_counts": {
                "Shallow": 0,
                "Moderate": 0,
                "Severe": 0
            }
        }
       
        # List all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = [
            os.path.join(images_dir, f) for f in os.listdir(images_dir)
            if os.path.splitext(f.lower())[1] in image_extensions
        ]
       
        summary["total_images"] = len(image_files)
       
        # Process each image
        for image_path in image_files:
            logger.info(f"Processing {image_path}")
            results = self.process_and_visualize_image(image_path)
           
            if results and len(results) > 0:
                summary["images_with_potholes"] += 1
                summary["total_potholes"] += len(results)
               
                # Count severities
                for _, _, _, _, severity, _ in results:
                    summary["severity_counts"][severity] += 1
                   
        # Generate summary report
        report_path = os.path.join(self.output_dir, "batch_summary.txt")
        with open(report_path, 'w') as f:
            f.write("Pothole Detection Batch Summary\n")
            f.write("==============================\n\n")
            f.write(f"Total images processed: {summary['total_images']}\n")
            f.write(f"Images with potholes: {summary['images_with_potholes']}\n")
            f.write(f"Total potholes detected: {summary['total_potholes']}\n\n")
            f.write("Severity distribution:\n")
            for severity, count in summary["severity_counts"].items():
                percentage = 0 if summary["total_potholes"] == 0 else (count / summary["total_potholes"]) * 100
                f.write(f"  - {severity}: {count} ({percentage:.1f}%)\n")
               
        logger.info(f"Batch summary saved to {report_path}")
        return summary

def main():
    """
    Main execution function for pothole detection
    """
    # Update with your specific model path
    yolo_model_path = "runs/detect/train18/weights/best.pt"
   
    # Test image path
    image_path = "test_images/pothole_example.jpg"
   
    try:
        # Initialize detector
        detector = PotholeDetector(yolo_model_path)
       
        # Process and visualize image
        pothole_data = detector.process_and_visualize_image(image_path)
       
        if pothole_data:
            logger.info("\nPothole Severity Results:")
            for (x1, y1, x2, y2, severity, depth) in pothole_data:
                logger.info(
                    f"Pothole at [{x1}, {y1}] → [{x2}, {y2}] | "
                    f"Severity: {severity} | Avg Depth: {depth:.2f}"
                )
        else:
            logger.warning("No potholes detected.")
   
    except Exception as e:
        logger.error(f"Execution error: {e}")

if __name__ == "__main__":
    main()