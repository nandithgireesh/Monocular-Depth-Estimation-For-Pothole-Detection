from ultralytics import YOLO

if __name__ == '__main__':
    # Load the model
    model = YOLO('yolov8m.pt')  # Load a pretrained model
    
    # Train the model
    model.train(
        data="pothole detection/data.yaml", 
        epochs=50, 
        imgsz=512, 
        batch=2, 
        device=0,
        workers=2
    )