"""Latih Transformer R1 (seed 1), ekspor ONNX, ukur KB dan latensi (termasuk ekstraksi fitur), contoh validasi.

    python -m src.inferensi.ekspor_trf
"""
from __future__ import annotations

import importlib.util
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


def muat_modul_teman():
    p = AKAR / "models" / "123450071" / "run.py"
    spec = importlib.util.spec_from_file_location("run_trf", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def hitung_mentah(X: np.ndarray):
    """Salinan _hitung dari models/123450071/run.py: (N,1,400) -> kanal (N,2,400), fitur (N,8), belum dinormalisasi."""
    sig = X[:, 0, :].astype(np.float32)
    riak = np.diff(sig, axis=1, prepend=sig[:, :1])
    x2 = np.stack([sig, riak], axis=1)
    ac = sig - sig.mean(axis=1, keepdims=True)
    rms_ac = np.sqrt(np.mean(ac ** 2, axis=1)) + 1e-6
    ptp = ac.max(axis=1) - ac.min(axis=1)
    kurt = np.mean(ac ** 4, axis=1) / (rms_ac ** 4 + 1e-8)
    diff_rms = np.sqrt(np.mean(np.diff(ac, axis=1) ** 2, axis=1))
    spek = np.abs(np.fft.rfft(ac, axis=1)) ** 2
    frek = np.fft.rfftfreq(sig.shape[1], d=1.0 / data.LAJU_HZ)
    pita = []
    for f0, f1 in ((0.0, 5.0), (5.0, 25.0), (25.0, 60.0), (60.0, 100.1)):
        mask = (frek > f0) & (frek <= f1)
        pita.append(np.log1p(spek[:, mask].sum(axis=1)))
    fitur = np.stack([rms_ac, ptp, kurt, diff_rms, *pita], axis=1).astype(np.float32)
    return x2, fitur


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

    # statistik normalisasi dari data latih saja
    x2_tr, f_tr = hitung_mentah(Xtr)
    mu_riak = x2_tr[:, 1:2, :].mean(axis=(0, 2), keepdims=True)
    sd_riak = x2_tr[:, 1:2, :].std(axis=(0, 2), keepdims=True) + 1e-6
    mu_f = f_tr.mean(axis=0, keepdims=True)
    sd_f = f_tr.std(axis=0, keepdims=True) + 1e-6

    def siapkan(X):
        x2, f = hitung_mentah(X)
        x2 = x2.copy()
        x2[:, 1:2, :] = (x2[:, 1:2, :] - mu_riak) / sd_riak
        f = (f - mu_f) / sd_f
        return x2.astype(np.float32), f.astype(np.float32)

    # cek: sama dengan fungsi asli milik teman
    teman = muat_modul_teman()
    (a_tr, b_tr), (a_va, b_va), _ = teman._ekstrak_bentuk_riak(Xtr, Xva, None)
    x2_tr_n, f_tr_n = siapkan(Xtr)
    x2_va_n, f_va_n = siapkan(Xva)
    beda_fitur = max(float(np.abs(a_va - x2_va_n).max()), float(np.abs(b_va - f_va_n).max()),
                     float(np.abs(a_tr - x2_tr_n).max()), float(np.abs(b_tr - f_tr_n).max()))
    print(f"selisih maks fitur vs fungsi teman: {beda_fitur:.2e}")

    class TimeSeriesTransformer(nn.Module):
        def __init__(self, seq_len=400, in_ch=2, patch_size=10, d_model=64, nhead=4, num_layers=2,
                     dim_feedforward=128, dropout=0.2, num_logits=5, n_fitur_spek=8):
            super().__init__()
            self.patch_size = patch_size
            num_patches = seq_len // patch_size
            self.patch_proj = nn.Linear(patch_size * in_ch, d_model)
            self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model) * 0.02)
            self.spek_proj = nn.Linear(n_fitur_spek, d_model)
            self.drop_in = nn.Dropout(dropout)
            layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                                               dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, num_logits)

        def forward(self, x, f):
            b, c, t = x.shape
            x = x.transpose(1, 2).reshape(b, t // self.patch_size, self.patch_size * c)
            token = self.patch_proj(x) + self.pos_embed
            token = torch.cat([token, self.spek_proj(f).unsqueeze(1)], dim=1)
            token = self.drop_in(token)
            token = self.encoder(token)
            return self.head(self.norm(token.mean(dim=1)))

    def dekode(logit: np.ndarray) -> np.ndarray:
        kipas = logit[:, :3].argmax(1)
        pompa = (logit[:, 3] > 0).astype(np.int64)
        lampu = (logit[:, 4] > 0).astype(np.int64)
        return kipas * 4 + pompa * 2 + lampu

    model = TimeSeriesTransformer()
    n_param = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCH)
    X = torch.tensor(x2_tr_n)
    Fi = torch.tensor(f_tr_n)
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
            out = model(X[idx], Fi[idx])
            loss = F.cross_entropy(out[:, :3], yk) + F.binary_cross_entropy_with_logits(out[:, 3:], yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()
    print(f"latih selesai {time.time() - t0:.0f} dtk (epoch akhir dipakai), param={n_param}")

    model.eval()
    OUT.mkdir(exist_ok=True)
    berkas = OUT / "trf_r1.onnx"
    dx, df = torch.zeros(1, 2, 400), torch.zeros(1, 8)
    kw = dict(input_names=["x", "f"], output_names=["logit"], opset_version=17,
              dynamic_axes={"x": {0: "b"}, "f": {0: "b"}, "logit": {0: "b"}})
    try:
        torch.onnx.export(model, (dx, df), str(berkas), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(model, (dx, df), str(berkas), **kw)

    sess = ort.InferenceSession(str(berkas), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(torch.tensor(x2_va_n), torch.tensor(f_va_n)).numpy()
    onnx_out = sess.run(None, {"x": x2_va_n, "f": f_va_n})[0]
    selisih = float(np.abs(ref - onnx_out).max())

    pred = dekode(onnx_out)
    f1 = data.hitung_f1_alat(np.asarray(yva), pred)

    # latensi satu jendela: ekstraksi fitur + ONNX
    satu = Xva[:1]
    def sekali():
        x2, f = siapkan(satu)
        return sess.run(None, {"x": x2, "f": f})
    for _ in range(20):
        sekali()
    w_total, w_onnx = [], []
    x2s, fs = siapkan(satu)
    for _ in range(200):
        a = time.perf_counter()
        sekali()
        w_total.append((time.perf_counter() - a) * 1000)
        a = time.perf_counter()
        sess.run(None, {"x": x2s, "f": fs})
        w_onnx.append((time.perf_counter() - a) * 1000)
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

    hasil = {"model": "trf_r1", "seed": SEED, "param": n_param, "ukuran_kb": round(ukuran_kb, 1),
             "latensi_total_median_ms": round(statistics.median(w_total), 3),
             "latensi_onnx_saja_median_ms": round(statistics.median(w_onnx), 3),
             "latensi_total_p95_ms": round(float(np.percentile(w_total, 95)), 3),
             "selisih_maks_torch_onnx": selisih, "selisih_fitur_vs_teman": beda_fitur, **f1}
    (OUT / "trf_r1_ukur.json").write_text(json.dumps(hasil, indent=2) + "\n", encoding="utf-8")
    (OUT / "trf_r1_contoh.md").write_text("\n".join(baris) + "\n", encoding="utf-8")
    print(json.dumps(hasil, indent=2))
    print("\n".join(baris))


if __name__ == "__main__":
    main()
