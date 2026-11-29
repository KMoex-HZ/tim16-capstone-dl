"""run.py jalur RNN (GRU atas deret tegangan bus_mV, 400 langkah x 1 fitur). Tim 16.

Target per alat (multi-label): kipas 3 taraf (softmax), pompa dan lampu (sigmoid).
Prediksi digabung kembali menjadi kode 0..11 untuk penilai tim.

    python models/123450035/run.py --seed 1 [--final]
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)

NIM = Path(__file__).resolve().parent.name     # nama folder = NIM
JALUR = "rnn"

EPOCH = 25
BATCH = 64
LR = 3e-3
HIDDEN = 64
DROPOUT = 0.2
CLIP = 1.0


def latih_dan_prediksi(seed: int, final: bool):
    """Kembalikan (pred_val, pred_test|None) berupa kode 0..11."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    Xtr, ytr, Xva, yva, Xte, _ = data.muat()

    def ke_seq(X):
        t = torch.tensor(np.asarray(X, dtype=np.float32))   # (N, 1, 400)
        return t.transpose(1, 2).contiguous()                # (N, 400, 1)

    def target(y):
        kipas, pompa, lampu = data.urai_kode_label(np.asarray(y))
        return (torch.tensor(kipas, dtype=torch.long),
                torch.tensor(pompa, dtype=torch.float32),
                torch.tensor(lampu, dtype=torch.float32))

    X, Xv = ke_seq(Xtr), ke_seq(Xva)
    yk, yp, yl = target(ytr)

    class ModelRNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.GRU(1, HIDDEN, num_layers=1, batch_first=True)
            self.drop = nn.Dropout(DROPOUT)
            self.fc = nn.Linear(HIDDEN, 5)   # 3 taraf kipas + 1 pompa + 1 lampu

        def forward(self, x):
            _, h = self.rnn(x)
            return self.fc(self.drop(h[-1]))

    def ke_kode(logit):
        kipas = logit[:, :3].argmax(1)
        pompa = (logit[:, 3] > 0).long()
        lampu = (logit[:, 4] > 0).long()
        return (kipas * 4 + pompa * 2 + lampu).numpy()

    model = ModelRNN()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed)

    for ep in range(EPOCH):
        model.train()
        perm = torch.randperm(len(X), generator=g)
        total = 0.0
        for i in range(0, len(X), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            out = model(X[idx])
            loss = (F.cross_entropy(out[:, :3], yk[idx])
                    + F.binary_cross_entropy_with_logits(out[:, 3], yp[idx])
                    + F.binary_cross_entropy_with_logits(out[:, 4], yl[idx]))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            pv = ke_kode(model(Xv))
        f1 = data.hitung_f1_alat(np.asarray(yva), pv)["val_f1_alat"]
        print(f"epoch {ep + 1:02d}/{EPOCH} loss={total / len(X):.4f} val_f1_alat={f1:.3f}", flush=True)

    model.eval()
    with torch.no_grad():
        pred_val = ke_kode(model(Xv))
        pred_test = ke_kode(model(ke_seq(Xte))) if final and Xte is not None else None
    return pred_val, pred_test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()
    t0 = time.time()
    pred_val, pred_test = latih_dan_prediksi(a.seed, a.final)
    durasi = time.time() - t0
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val))
    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
                "--pred-val", str(out / "pred_val.npy"), "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)

    _, _, _, y_val, _, _ = data.muat()
    f1 = data.hitung_f1_alat(np.asarray(y_val), np.asarray(pred_val))
    (out / "f1_alat_val.json").write_text(json.dumps(f1, indent=2) + "\n", encoding="utf-8")
    print("F1 per alat (val):", json.dumps(f1))


if __name__ == "__main__":
    main()
