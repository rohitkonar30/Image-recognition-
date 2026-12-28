import cv2
from ultralytics import YOLO

model = YOLO("yolo26n.pt")

# Capture video from the webcam for processing
for result in model.predict(source=0, device="mps", imgsz=1280, conf=0.48, stream=True):
    frame = result.plot()
    cv2.imshow("YOLO Live", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()