"""Vision tools for the edge app: the same measurements as the Kaggle app, but every model is an ONNX file run by onnxruntime on the CPU
(no PyTorch needed)."""
from pathlib import Path
import os
import numpy as np, cv2, onnxruntime as ort
from PIL import Image
import wheat_assistant as WA


class OnnxModel:
    def __init__(self, path, threads=None):
        so = ort.SessionOptions(); so.intra_op_num_threads = threads or os.cpu_count() or 2
        self.path = Path(path)
        self.s = ort.InferenceSession(str(path), so, providers=['CPUExecutionProvider']); self.inp = self.s.get_inputs()[0].name

    def __call__(self, x):
        return self.s.run(None, {self.inp: x.astype(np.float32)})[0]

    def size_mb(self):
        return sum(f.stat().st_size for f in self.path.parent.glob(self.path.name + '*')) / 1e6


def to_input(img):
    """uint8 RGB image -> 1 x 3 x H x W float array, normalised like in training."""
    return (((img.astype(np.float32) / 255 - WA.MEAN) / WA.STD).transpose(2, 0, 1))[None]


class EdgeVision(WA.VisionTools):
    def __init__(self, model_dir, cfg):
        md = Path(model_dir)
        super().__init__(build_seg=None, seg={0: (None, None, cfg['seg_threshold'])}, flags={0: tuple(cfg['flag_cutoffs'])}, cls=None,
                         rule='segmentation', photo_rust_pct=cfg['photo_rust_pct'], disease={0: 'onnx'}, septoria_min=cfg['septoria_min'],
                         abstain=False, device='cpu')
        self.U, self.D = OnnxModel(md / cfg['unet']), OnnxModel(md / cfg['dinov2'])
        self.M = OnnxModel(md / cfg['septoria'])

    def segment_probs(self, img, folds):
        x = to_input(np.asarray(Image.fromarray(img).resize((WA.SEG_W, WA.SEG_H), Image.BILINEAR)))
        sig = lambda z: 1 / (1 + np.exp(-z))
        return sig(self.U(x))[0, 0], sig(self.D(x))[0, 0]

    def disease_probs(self, img, dfolds):
        s = int(self.disease_size * 1.15)
        x = cv2.resize(np.asarray(Image.fromarray(img).resize((s, s), Image.BILINEAR)), (self.disease_size,) * 2, interpolation=cv2.INTER_AREA)
        z = self.M(to_input(x))[0]; p = np.exp(z - z.max()); p /= p.sum()
        return dict(healthy=round(float(p[0]), 3), septoria=round(float(p[1]), 3), rust=round(float(p[2]), 3), top=WA.DISEASES[int(p.argmax())])
