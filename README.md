# Image Recognition Using YOLO

Real-time webcam object detection built with Python, OpenCV, and Ultralytics YOLO (`yolo26n.pt`).

## Features

- Live webcam capture (`source=0`) with bounding-box overlays in a window titled `YOLO Live`
- Apple Silicon GPU acceleration (`device="mps"`), running at `imgsz=1280` and confidence threshold `conf=0.48`
- Streaming frame processing (`stream=True`) for low memory usage

## Requirements

- Python 3
- A working webcam
- Packages listed in `requirements.txt` (`ultralytics`, `opencv-python`, `torch`, `torchvision`, `numpy`, `Pillow`)
- Apple Silicon Mac for `device="mps"` as currently written (change `device` in `main.py` to `"cuda"` for NVIDIA GPUs or `"cpu"` on other machines)

## Setup

1. Clone the repository and move into the project folder:

   ```bash
   git clone https://github.com
   cd Image-recognition-
   ```

2. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   On Windows (PowerShell), activate it with `.venv\Scripts\Activate.ps1`.

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Make sure `yolo26n.pt` is in the project root folder (it is excluded from Git via `.gitignore`). Ultralytics will also attempt to download missing standard weights automatically on first run if internet access is available.

## Usage

Run the webcam detection script:

```bash
python main.py
```

Press **`q`** while the `YOLO Live` window is focused to stop detection and close the window.

## Project Structure

```text
.
├── .gitignore
├── LICENSE
├── README.md
├── main.py
└── requirements.txt
```


## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
## Acknowledgment
README drafted with AI assistance and reviewed against the project setup.