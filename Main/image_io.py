from pathlib import Path
import cv2
import numpy as np

def read_image(path,flags):
    try:
        data=Path(path).read_bytes()
        return cv2.imdecode(np.frombuffer(data,np.uint8),flags) if data else None
    except OSError:
        return None
