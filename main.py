# from ultralytics import YOLO

# model = YOLO("yolo26n.pt")  # Downloads nano weights automatically on first run
# results = model.predict(
#     source="https://ultralytics.com/images/bus.jpg",
#     imgsz=640,
#     conf=0.25,
#     device="mps",
#     save=True,
# )
# from ultralytics import YOLO

# model = YOLO("yolo26n.pt")
# model.predict(
#     source=0,
#     show=True,
#     imgsz=640,
#     conf=0.35,
#     device="mps",
#     stream=True,
# )
import cv2
from ultralytics import YOLO

model = YOLO("yolo26n.pt")

# Change device="cpu" if device="mps" throws an error
for result in model.predict(source=0, device="mps", imgsz=1280, conf=0.48, stream=True):
    frame = result.plot()
    cv2.imshow("YOLO Live", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()