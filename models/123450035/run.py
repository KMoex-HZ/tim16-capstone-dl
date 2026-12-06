"""run.py jalur RNN (GRU atas deret tegangan bus_mV). Tim 16. Sprint 2.

    python models/123450035/run.py --seed 1
    python models/123450035/run.py --seed 1 --kepala k1 --ablation
    python models/123450035/run.py --seed 1 --masukan sinyal_diff --ablation

--kepala k0   : 3 softmax kipas + 2 sigmoid pompa/lampu (Sprint 1)
--kepala k1   : satu softmax 12 kode gabungan
--masukan sinyal      : 400 langkah x 1 fitur (Sprint 1)
--masukan sinyal_diff : 400 langkah x 2 fitur (sinyal + selisih antar titik)
--ablation    : hasil ke results/<nim>/ablation_*.json, metrics.json tidak ditimpa
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)

NIM = Path(__file__).resolve().parent.name
JALUR = "rnn"

EPOCH = 25
BATCH = 64
LR = 3e-3
HIDDEN = 64
DROPOUT = 0.2
CLIP = 1.0


def latih_dan_prediksi(seed: int, final: bool, kepala: str, masukan: str):
    import torch
    from torch import nn
    import torch.nn.functional as F

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    Xtr, ytr, Xva, yva, Xte, _ = data.muat()
    n_fitur = 2 if masukan == "sinyal_diff" else 1

    # skala kanal selisih dihitung dari data latih saja
    d_tr = np.diff(np.asarray(Xtr, dtype=np.float32), axis=2)
    sd_diff = float(d_tr.std()) + 1e-6

    def ke_seq(X):
        x = np.asarray(X, dtype=np.float32)                  # (N, 1, 400)
        if masukan == "sinyal_diff":
            d = np.diff(x, axis=2, prepend=x[:, :, :1]) / sd_diff
            x = np.concatenate([x, d], axis=1)               # (N, 2, 400)
        return torch.tensor(x).transpose(1, 2).contiguous()  # (N, 400, F)

    X, Xv = ke_seq(Xtr), ke_seq(Xva)
    kipas, pompa, lampu = data.urai_kode_label(np.asarray(ytr))
    yk = torch.tensor(kipas, dtype=torch.long)
    yp = torch.tensor(pompa, dtype=torch.float32)
    yl = torch.tensor(lampu, dtype=torch.float32)
    y12 = torch.tensor(np.asarray(ytr), dtype=torch.long)

    n_out = 12 if kepala == "k1" else 5

    class ModelRNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.GRU(n_fitur, HIDDEN, num_layers=1, batch_first=True)
            self.drop = nn.Dropout(DROPOUT)
            self.fc = nn.Linear(HIDDEN, n_out)

        def forward(self, x):
            _, h = self.rnn(x)
            return self.fc(self.drop(h[-1]))

    def ke_kode(logit):
        if kepala == "k1":
            return logit.argmax(1).numpy()
        k = logit[:, :3].argmax(1)
        p = (logit[:, 3] > 0).long()
        l = (logit[:, 4] > 0).long()
        return (k * 4 + p * 2 + l).numpy()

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
            if kepala == "k1":
                loss = F.cross_entropy(out, y12[idx])
            else:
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
    ap.add_argument("--final", action="store_true", help="JANGAN dipakai di Sprint 2")
    ap.add_argument("--kepala", choices=["k0", "k1"], default="k1")
    ap.add_argument("--masukan", choices=["sinyal", "sinyal_diff"], default="sinyal")
    ap.add_argument("--ablation", action="store_true", help="simpan ke ablation_*.json, tidak menimpa metrics.json")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()
    t0 = time.time()
    pred_val, pred_test = latih_dan_prediksi(a.seed, a.final, a.kepala, a.masukan)
    durasi = time.time() - t0
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)

    _, _, _, y_val, _, _ = data.muat()
    f1 = data.hitung_f1_alat(np.asarray(y_val), np.asarray(pred_val))

    if a.ablation:
        kasus = {"kepala": a.kepala, "masukan": a.masukan, "seed": a.seed,
                 "durasi_detik": round(durasi, 1), **f1}
        berkas = out / f"ablation_{a.kepala}_{a.masukan}_seed{a.seed}.json"
        berkas.write_text(json.dumps(kasus, indent=2) + "\n", encoding="utf-8")
        print("ABLATION", json.dumps(kasus))
        return

    np.save(out / "pred_val.npy", np.asarray(pred_val))
    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
                "--pred-val", str(out / "pred_val.npy"), "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)

    (out / "f1_alat_val.json").write_text(json.dumps(f1, indent=2) + "\n", encoding="utf-8")
    shutil.copy(out / "metrics.json", out / f"metrics_seed{a.seed}.json")
    shutil.copy(out / "f1_alat_val.json", out / f"f1_alat_seed{a.seed}.json")
    print("F1 per alat (val):", json.dumps(f1))


if __name__ == "__main__":
    main()
