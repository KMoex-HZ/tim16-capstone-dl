"""Inferensi CNN ONNX pada jendela validasi.

    python -m src.inferensi.inferensi
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

TARAF = [0, 128, 255]


def prediksi(sess, x: np.ndarray) -> np.ndarray:
    logit = sess.run(None, {"x": x.astype(np.float32)})[0]
    kipas = logit[:, :3].argmax(1)
    pompa = (logit[:, 3] > 0).astype(np.int64)
    lampu = (logit[:, 4] > 0).astype(np.int64)
    return kipas * 4 + pompa * 2 + lampu


if __name__ == "__main__":
    _, _, Xva, yva, _, _ = data.muat()
    sess = ort.InferenceSession(str(AKAR / "artefak" / "cnn_l1.onnx"), providers=["CPUExecutionProvider"])
    pred = prediksi(sess, np.asarray(Xva[:5]))
    kt, pt, lt = data.urai_kode_label(np.asarray(yva[:5]))
    kp, pp, lp = data.urai_kode_label(pred)
    for i in range(5):
        print(f"val[{i}] label={TARAF[kt[i]]}/{pt[i]}/{lt[i]} prediksi={TARAF[kp[i]]}/{pp[i]}/{lp[i]}")
