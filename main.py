import cv2
import torch
from ultralytics import YOLO

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

model = YOLO("yolo26n.pt")

# Capture video from the webcam for processing
for result in model.predict(source=0, device=device, imgsz=1280, conf=0.48, stream=True):
    frame = result.plot()
    cv2.imshow("YOLO Live", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
