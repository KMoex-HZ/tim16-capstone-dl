"""Jalur CNN 1D (cnn) — 123450019.

    python models/123450019/run.py --seed 1 [--final]
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

NIM = Path(__file__).resolve().parent.name     # 123450019
JALUR = "cnn"                                   # jalur CNN


def latih_dan_prediksi(seed: int, final: bool, varian: str = "l1"):
    """Melatih CNN 1D pada deret tegangan rel bus_mV (1, 400)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xtr, ytr, Xva, yva, Xte, _ = data.muat()

    if final and varian != "l1":
        raise SystemExit("--final hanya untuk varian l1")
    l0 = varian == "l0"
    ytr_pakai = (ytr ^ 1) if l0 else ytr            # L0: perintah mentah (terbalik)
    ke_fisik = (lambda p: p ^ 1) if l0 else (lambda p: p)
    if varian == "r1":                               # R1: + selisih sampel + sinyal tanpa mean
        def _turunan(X):
            return np.diff(X, axis=2, prepend=X[:, :, :1]), X - X.mean(axis=2, keepdims=True)
        dtr, ctr = _turunan(Xtr)
        dva, cva = _turunan(Xva)
        sd, sc = dtr.std() + 1e-6, ctr.std() + 1e-6  # skala dari data latih saja
        Xtr = np.concatenate([Xtr, dtr / sd, ctr / sc], axis=1).astype(np.float32)
        Xva = np.concatenate([Xva, dva / sd, cva / sc], axis=1).astype(np.float32)

    class CNN1D(nn.Module):
        """Empat blok konvolusi dengan kernel mengecil.

        Kernel 9 di lapis pertama menangkap kemelorotan rel yang lambat saat
        beban menyala; kernel 3 di lapis akhir menangkap riak berfrekuensi
        tinggi dari kipas. MaxPool menyusutkan 400 -> 25, lalu rata-rata
        global membuat keluaran tidak bergantung pada posisi kejadian di
        dalam jendela.
        """

        def __init__(
            self,
            in_ch: int = 1,
            lebar: int = 32,
            dropout: float = 0.25,
            num_logits: int = 5,  # 3 taraf kipas + 1 pompa + 1 lampu
        ):
            super().__init__()

            def blok(ci: int, co: int, k: int) -> nn.Sequential:
                return nn.Sequential(
                    nn.Conv1d(ci, co, kernel_size=k, padding=k // 2, bias=False),
                    nn.BatchNorm1d(co),
                    nn.GELU(),
                    nn.MaxPool1d(2),
                )

            self.tubuh = nn.Sequential(
                blok(in_ch, lebar, 9),            # 400 -> 200
                blok(lebar, lebar * 2, 7),        # 200 -> 100
                blok(lebar * 2, lebar * 4, 5),    # 100 -> 50
                blok(lebar * 4, lebar * 4, 3),    # 50  -> 25
            )
            self.kumpul = nn.AdaptiveAvgPool1d(1)
            self.norm = nn.LayerNorm(lebar * 4)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(lebar * 4, num_logits)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, 1, 400) -> (B, 128, 25) -> (B, 128)
            h = self.kumpul(self.tubuh(x)).squeeze(-1)
            h = self.drop(self.norm(h))
            return self.head(h)

    def dekode_kode(logits: torch.Tensor) -> np.ndarray:
        kipas = logits[:, :3].argmax(dim=1)
        pompa = (logits[:, 3] > 0).long()
        lampu = (logits[:, 4] > 0).long()
        return (kipas * 4 + pompa * 2 + lampu).cpu().numpy().astype(np.int64)

    model = CNN1D(in_ch=int(Xtr.shape[1])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    epochs = 40
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ds_train = TensorDataset(
        torch.tensor(Xtr, dtype=torch.float32),
        torch.tensor(ytr_pakai, dtype=torch.long),
    )
    loader = DataLoader(ds_train, batch_size=64, shuffle=True)
    va_tensor = torch.tensor(Xva, dtype=torch.float32, device=device)

    skor_terbaik = -1.0
    bobot_terbaik = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            y_kipas = torch.div(by, 4, rounding_mode="floor")
            y_biner = torch.stack([((by >> 1) & 1).float(), (by & 1).float()], dim=1)

            optimizer.zero_grad()
            out = model(bx)
            loss = F.cross_entropy(out[:, :3], y_kipas) + F.binary_cross_entropy_with_logits(out[:, 3:], y_biner)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            pred_va_ep = ke_fisik(dekode_kode(model(va_tensor)))
            skor_ep = data.hitung_f1_alat(yva, pred_va_ep)["val_f1_alat"]
            if skor_ep >= skor_terbaik:
                skor_terbaik = skor_ep
                bobot_terbaik = copy.deepcopy(model.state_dict())

    model.eval()
    with torch.no_grad():
        pred_last = ke_fisik(dekode_kode(model(va_tensor)))   # epoch terakhir
    model.load_state_dict(bobot_terbaik)
    model.eval()
    with torch.no_grad():
        pred_val = ke_fisik(dekode_kode(model(va_tensor)))
        ringkasan = data.hitung_f1_alat(yva, pred_val)
        print(f"F1 per alat (validasi): {ringkasan['val_f1_alat']} | Rinci: {ringkasan['val_f1_rinci']}")

        pred_test = None
        if final and Xte is not None:
            te_tensor = torch.tensor(Xte, dtype=torch.float32, device=device)
            pred_test = dekode_kode(model(te_tensor))

    return pred_val, pred_test, pred_last


def metrik_rinci(y, p) -> dict:
    from sklearn.metrics import f1_score
    k, po, la = data.urai_kode_label(y)
    kp, pp, lp = data.urai_kode_label(p)
    satu = (po + la) == 1
    return {
        "acc": float((y == p).mean()),
        "macro_f1": float(f1_score(y, p, average="macro")),
        "f1_kipas_macro": float(f1_score(k, kp, average="macro")),
        "f1_pompa_nyala": float(f1_score(po, pp)),
        "f1_pompa_mati": float(f1_score(po, pp, pos_label=0)),
        "f1_lampu_nyala": float(f1_score(la, lp)),
        "f1_lampu_mati": float(f1_score(la, lp, pos_label=0)),
        "satu_nyala_tertukar": int((satu & (pp == la) & (lp == po)).sum()),
        "satu_nyala_total": int(satu.sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--varian", choices=["l1", "l0", "r1"], default="l1")
    ap.add_argument("--tag", default="", help="diisi = mode ablation, metrics.json tidak disentuh")
    a = ap.parse_args()

    t0 = time.time()
    pred_val, pred_test, pred_last = latih_dan_prediksi(a.seed, a.final, a.varian)
    durasi = time.time() - t0

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)

    if a.varian != "l1" or a.tag:                      # mode ablation
        _, _, _, yva, _, _ = data.muat()
        hasil = {"varian": a.varian, "seed": a.seed, "durasi_detik": round(durasi, 1),
                 "n_val": int(len(yva)),
                 "ckpt_terbaik_val": metrik_rinci(yva, np.asarray(pred_val)),
                 "epoch_terakhir": metrik_rinci(yva, np.asarray(pred_last))}
        (out / "ablasi").mkdir(exist_ok=True)
        (out / "ablasi" / f"{a.varian}_seed{a.seed}{a.tag}.json").write_text(
            json.dumps(hasil, indent=1), encoding="utf-8")
        for nama in ("ckpt_terbaik_val", "epoch_terakhir"):
            print(nama, {k: round(v, 4) for k, v in hasil[nama].items()})
        return

    np.save(out / "pred_val.npy", np.asarray(pred_val))
    perintah = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
        "--pred-val", str(out / "pred_val.npy"),
        "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat,
    ]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]

    subprocess.run(perintah, check=True, cwd=AKAR)
    shutil.copyfile(out / "metrics.json", out / f"metrics_seed{a.seed}.json")   # simpan per seed

    _, _, _, y_val_f1, _, _ = data.muat()
    f1_alat = data.hitung_f1_alat(np.asarray(y_val_f1), np.asarray(pred_val))
    (out / f"f1_alat_seed{a.seed}.json").write_text(json.dumps(f1_alat, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()