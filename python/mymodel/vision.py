"""General-purpose Vision frontend for images, video frames, and object detection (YOLO-style).

Architecture choice:
- Python handles flexible image/video decoding (Pillow / OpenCV).
- Rust handles hot-path compute (tensors, Conv blocks, IoU, NMS).
"""

from pathlib import Path
from .tensor import tensor


def load_image_tensor(path: str, size=(224, 224), device: str = "cpu"):
    """Load an image file into a `[1, 3, H, W]` normalized f32 MyModel Tensor."""
    from PIL import Image
    import numpy as np

    img = Image.open(Path(path)).convert("RGB").resize((size[1], size[0]))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    chw = arr.transpose(2, 0, 1).reshape(-1).tolist()
    return tensor(chw, (1, 3, size[0], size[1]), dtype="f32", device=device)


def load_video_tensor(path: str, max_frames: int = 16, size=(224, 224), device: str = "cpu"):
    """Load a video file into a `[1, T, 3, H, W]` normalized f32 MyModel Tensor."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (size[1], size[0]))
            frames.append(frame.astype(np.float32) / 255.0)
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"no frames decoded from video: {path}")

    arr = np.stack(frames, axis=0).transpose(0, 3, 1, 2)  # [T, 3, H, W]
    t = arr.shape[0]
    return tensor(arr.reshape(-1).tolist(), (1, t, 3, size[0], size[1]), dtype="f32", device=device)
