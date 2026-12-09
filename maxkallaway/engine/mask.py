# BiRefNet-lite (MIT) адам маскасы. frames: list of HxWx3 uint8 → list of HxW float32 [0,1]
import numpy as np, onnxruntime as ort
from PIL import Image
_s = None
def session(path):
    global _s
    if _s is None:
        o = ort.SessionOptions(); o.intra_op_num_threads = 4
        _s = ort.InferenceSession(path, o, providers=['CPUExecutionProvider'])
    return _s
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
def mask(model, fr):
    s = session(model); h, w = fr.shape[:2]
    x = np.asarray(Image.fromarray(fr).resize((1024, 1024), Image.BILINEAR), np.float32) / 255
    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
    y = s.run(None, {'input_image': x})[0][0, 0]
    y = 1 / (1 + np.exp(-y)) if y.min() < 0 or y.max() > 1 else y
    return np.asarray(Image.fromarray((y*255).astype(np.uint8)).resize((w, h), Image.BILINEAR), np.float32) / 255
