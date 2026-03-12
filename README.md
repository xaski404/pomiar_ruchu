# AISP PROJECT — YOLOv8 + Supervision Video Analysis

Real-time object detection, tracking, ROI counting, and heatmap generation on video files.

## Features

- **YOLOv8 detection** — detects pedestrians, cars, motorcycles, buses, trucks
- **ByteTrack tracking** — assigns persistent IDs across frames
- **ROI polygon zone** — counts objects entering a configurable region
- **Heatmap overlay** — visualises areas of high object density
- **Trace annotation** — draws movement paths for tracked objects

## Setup

```bash
pip install -r requirements.txt
```

## Configuration

Edit the top of `main.py`:

| Variable | Description |
|---|---|
| `VIDEO_PATH` | Path to your input video file |
| `MODEL_ID` | YOLOv8 model variant (`yolov8n.pt`, `yolov8s.pt`, etc.) |
| `CLASSES_OF_INTEREST` | COCO class IDs to detect (0=person, 2=car, 3=motorcycle, 5=bus, 7=truck) |
| `ROI_POINTS` | NumPy array of `[x, y]` polygon vertices for the region of interest |

## Run

```bash
python main.py
```

Press **`q`** to stop. The final ROI count is printed to the console.
