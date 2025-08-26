import cv2
from ultralytics import YOLO

model = YOLO("runs/detect/train18/weights/best.pt")  # Use trained model
cap = cv2.VideoCapture(0)  # Webcam

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    results = model.predict(frame, conf=0.3, iou=0.5)
    annotated_frame = results[0].plot()  # Draw boxes
    cv2.imshow("Pothole Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
