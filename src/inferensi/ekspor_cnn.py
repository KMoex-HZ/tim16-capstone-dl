"""Latih CNN 1D (L1+R0, seed 1), ekspor ONNX, ukur KB dan latensi, contoh inferensi validasi.

    python -m src.inferensi.ekspor_cnn
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

SEED = 1
EPOCH = 40
OUT = AKAR / "artefak"
TARAF_KIPAS = [0, 128, 255]


def main() -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import onnxruntime as ort

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    Xtr, ytr, Xva, yva, _, _ = data.muat()
    Xtr = np.asarray(Xtr, dtype=np.float32)
    Xva = np.asarray(Xva, dtype=np.float32)

    def blok(ci, co, k):
        return nn.Sequential(nn.Conv1d(ci, co, kernel_size=k, padding=k // 2, bias=False),
                             nn.BatchNorm1d(co), nn.GELU(), nn.MaxPool1d(2))

    class CNN1D(nn.Module):
        def __init__(self, lebar=32, dropout=0.25, num_logits=5):
            super().__init__()
            self.tubuh = nn.Sequential(blok(1, lebar, 9), blok(lebar, lebar * 2, 7),
                                       blok(lebar * 2, lebar * 4, 5), blok(lebar * 4, lebar * 4, 3))
            self.kumpul = nn.AdaptiveAvgPool1d(1)
            self.norm = nn.LayerNorm(lebar * 4)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(lebar * 4, num_logits)

        def forward(self, x):
            h = self.kumpul(self.tubuh(x)).squeeze(-1)
            return self.head(self.drop(self.norm(h)))

    def dekode(logit: np.ndarray) -> np.ndarray:
        kipas = logit[:, :3].argmax(1)
        pompa = (logit[:, 3] > 0).astype(np.int64)
        lampu = (logit[:, 4] > 0).astype(np.int64)
        return kipas * 4 + pompa * 2 + lampu

    model = CNN1D()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCH)
    X = torch.tensor(Xtr)
    y = torch.tensor(np.asarray(ytr), dtype=torch.long)
    g = torch.Generator().manual_seed(SEED)
    t0 = time.time()
    for ep in range(EPOCH):
        model.train()
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 64):
            idx = perm[i:i + 64]
            by = y[idx]
            yk = torch.div(by, 4, rounding_mode="floor")
            yb = torch.stack([((by >> 1) & 1).float(), (by & 1).float()], dim=1)
            opt.zero_grad()
            out = model(X[idx])
            loss = F.cross_entropy(out[:, :3], yk) + F.binary_cross_entropy_with_logits(out[:, 3:], yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()
    print(f"latih selesai {time.time() - t0:.0f} dtk (epoch akhir dipakai)")

    model.eval()
    OUT.mkdir(exist_ok=True)
    berkas = OUT / "cnn_l1.onnx"
    dummy = torch.zeros(1, 1, 400)
    try:
        torch.onnx.export(model, dummy, str(berkas), input_names=["x"], output_names=["logit"],
                          opset_version=17, dynamo=False, dynamic_axes={"x": {0: "b"}, "logit": {0: "b"}})
    except TypeError:
        torch.onnx.export(model, dummy, str(berkas), input_names=["x"], output_names=["logit"],
                          opset_version=17, dynamic_axes={"x": {0: "b"}, "logit": {0: "b"}})

    sess = ort.InferenceSession(str(berkas), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(torch.tensor(Xva)).numpy()
    onnx_out = sess.run(None, {"x": Xva})[0]
    selisih = float(np.abs(ref - onnx_out).max())

    pred = dekode(onnx_out)
    f1 = data.hitung_f1_alat(np.asarray(yva), pred)

    satu = Xva[:1]
    for _ in range(20):
        sess.run(None, {"x": satu})
    waktu = []
    for _ in range(200):
        a = time.perf_counter()
        sess.run(None, {"x": satu})
        waktu.append((time.perf_counter() - a) * 1000)
    ukuran_kb = os.path.getsize(berkas) / 1024

    rng = np.random.default_rng(0)
    pilih = sorted(rng.choice(len(Xva), size=5, replace=False).tolist())
    kt, pt, lt = data.urai_kode_label(np.asarray(yva))
    kp, pp, lp = data.urai_kode_label(pred)
    baris = ["| Jendela | Label (kipas/pompa/lampu) | Prediksi | Benar? |", "|---|---|---|---|"]
    for i in pilih:
        lab = f"{TARAF_KIPAS[kt[i]]} / {'nyala' if pt[i] else 'mati'} / {'nyala' if lt[i] else 'mati'}"
        pre = f"{TARAF_KIPAS[kp[i]]} / {'nyala' if pp[i] else 'mati'} / {'nyala' if lp[i] else 'mati'}"
        baris.append(f"| val[{i}] | {lab} | {pre} | {'ya' if lab == pre else 'tidak'} |")

    hasil = {"model": "cnn_l1", "seed": SEED, "ukuran_kb": round(ukuran_kb, 1),
             "latensi_median_ms": round(statistics.median(waktu), 3),
             "latensi_p95_ms": round(float(np.percentile(waktu, 95)), 3),
             "selisih_maks_torch_onnx": selisih, **f1}
    (OUT / "cnn_l1_ukur.json").write_text(json.dumps(hasil, indent=2) + "\n", encoding="utf-8")
    (OUT / "cnn_l1_contoh.md").write_text("\n".join(baris) + "\n", encoding="utf-8")
    print(json.dumps(hasil, indent=2))
    print("\n".join(baris))


if __name__ == "__main__":
    main()
