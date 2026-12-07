"""Jalur AE (123450079).

    python models/123450079/run.py --seed 1
    python models/123450079/run.py --seed 1 --varian beku
    python models/123450079/run.py --seed 1 --simulasi
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import subprocess
import sys
import tempfile
import time
from itertools import product
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.common import evaluate  # noqa: E402
from src.protokol import data  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "ae"


def _buat_folder_simulasi(folder: Path, n_ulangan: int = 15) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(16)
    t_sekarang, durasi, jeda = 1000.0, 6.0, 1.0
    baris_label, baris_aktuator, baris_daya = [], [], []
    no = 0
    for ulangan in range(1, n_ulangan + 1):
        for kipas, pompa, lampu in product([0, 128, 255], [0, 255], [0, 255]):
            no += 1
            t_mulai, t_selesai = t_sekarang, t_sekarang + durasi
            baris_label.append({"no": no, "ulangan": ulangan, "kipas": kipas, "pompa": pompa, "lampu": lampu,
                                "lux": 60.0 if lampu > 0 else 230.0,
                                "t_mulai_host": f"{t_mulai:.4f}", "t_selesai_host": f"{t_selesai:.4f}"})
            baris_aktuator.extend([
                {"t_host": f"{t_mulai:.4f}", "nama": "kipas", "nilai": kipas},
                {"t_host": f"{t_mulai:.4f}", "nama": "pompa", "nilai": pompa},
                {"t_host": f"{t_mulai:.4f}", "nama": "lampu", "nilai": 1 if lampu > 0 else 0},
            ])
            beban = (kipas / 255.0) * 120.0 + (pompa > 0) * 180.0 + (lampu == 0) * 90.0
            for k in range(int(durasi * data.LAJU_HZ) + 20):
                th = t_mulai + k / data.LAJU_HZ
                v = 5000.0 - beban + float(rng.normal(0.0, 2.0))
                baris_daya.append([f"{th:.4f}", f"{(th - 1000.0) * 1000.0:.2f}", "kipas", "0.0", f"{v:.2f}"])
            t_sekarang = t_selesai + jeda
    for nama, kolom, baris in [("label.csv", list(baris_label[0].keys()), baris_label),
                               ("aktuator.csv", ["t_host", "nama", "nilai"], baris_aktuator)]:
        with (folder / nama).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=kolom)
            w.writeheader()
            w.writerows(baris)
    with (folder / "daya.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_host", "t_esp_ms", "kanal", "arus_mA", "bus_mV"])
        w.writerows(baris_daya)
    return folder


def latih_dan_prediksi(seed: int, final: bool, folder_sesi=None, varian: str = "akhir"):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if varian == "tanpa-koreksi-lampu":
        data.deteksi_lampu_terbalik = lambda b: False
        folder_sesi = [data.manifest.AKAR / "data" / n for n in data.SESI_AKTIF]

    Xtr, ytr, Xva, yva, Xte, _ = data.muat(folder_sesi=folder_sesi)
    print(f"[AE] X_train={Xtr.shape} X_val={Xva.shape} (bus_mV, jendela 2 s) | kelas={len(set(ytr.tolist()))}")
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=device)
    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=device)
    ytr_t = torch.tensor(ytr, dtype=torch.long, device=device)

    class AE(nn.Module):
        def __init__(self, z: int = 32):
            super().__init__()
            # (1, 400) -> (16, 200) -> (32, 100) -> (64, 50) -> z
            self.enc = nn.Sequential(
                nn.Conv1d(1, 16, 7, 2, 3), nn.ReLU(),
                nn.Conv1d(16, 32, 7, 2, 3), nn.ReLU(),
                nn.Conv1d(32, 64, 7, 2, 3), nn.ReLU(),
                nn.Flatten(), nn.Linear(64 * 50, z),
            )
            self.fc = nn.Linear(z, 64 * 50)
            self.dec = nn.Sequential(
                nn.ConvTranspose1d(64, 32, 8, 2, 3), nn.ReLU(),
                nn.ConvTranspose1d(32, 16, 8, 2, 3), nn.ReLU(),
                nn.ConvTranspose1d(16, 1, 8, 2, 3),
            )

        def forward(self, x):
            z = self.enc(x)
            return self.dec(F.relu(self.fc(z)).view(-1, 64, 50)), z

    def dekode_kode(logits: torch.Tensor) -> np.ndarray:
        kipas = logits[:, :3].argmax(dim=1)
        pompa = (logits[:, 3] > 0).long()
        lampu = (logits[:, 4] > 0).long()
        return (kipas * 4 + pompa * 2 + lampu).cpu().numpy().astype(np.int64)

    # tahap 1
    ae = AE().to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    epoch_ae, batch = 40, 64
    mse_terbaik, bobot_ae = 1e9, copy.deepcopy(ae.state_dict())
    for _ in range(epoch_ae):
        ae.train()
        for i in torch.randperm(len(Xtr_t), device=device).split(batch):
            opt.zero_grad()
            rec, _ = ae(Xtr_t[i])
            F.mse_loss(rec, Xtr_t[i]).backward()
            opt.step()
        ae.eval()
        with torch.no_grad():
            mse_val = F.mse_loss(ae(Xva_t)[0], Xva_t).item()
        if mse_val < mse_terbaik:
            mse_terbaik, bobot_ae = mse_val, copy.deepcopy(ae.state_dict())
    ae.load_state_dict(bobot_ae)
    ae.eval()
    print(f"MSE rekonstruksi validasi terbaik: {mse_terbaik:.4f}")

    # tahap 2
    beku = varian == "beku"
    bobot_rek = 0.0 if varian == "tanpa-rekonstruksi" else 1.0
    kepala = nn.Linear(32, 5).to(device)
    params = list(kepala.parameters()) if beku else list(ae.parameters()) + list(kepala.parameters())
    opt2 = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-4)
    y_kipas = torch.div(ytr_t, 4, rounding_mode="floor")
    y_biner = torch.stack([((ytr_t >> 1) & 1).float(), (ytr_t & 1).float()], dim=1)
    skor_terbaik = -1.0
    bobot_terbaik = (copy.deepcopy(ae.state_dict()), copy.deepcopy(kepala.state_dict()))
    for _ in range(60):
        ae.eval() if beku else ae.train()
        kepala.train()
        for i in torch.randperm(len(Xtr_t), device=device).split(batch):
            opt2.zero_grad()
            if beku:
                with torch.no_grad():
                    z = ae.enc(Xtr_t[i])
                loss = (F.cross_entropy(kepala(z)[:, :3], y_kipas[i])
                        + F.binary_cross_entropy_with_logits(kepala(z)[:, 3:], y_biner[i]))
            else:
                rec, z = ae(Xtr_t[i])
                out = kepala(z)
                loss = (F.cross_entropy(out[:, :3], y_kipas[i])
                        + F.binary_cross_entropy_with_logits(out[:, 3:], y_biner[i])
                        + bobot_rek * F.mse_loss(rec, Xtr_t[i]))
            loss.backward()
            opt2.step()
        ae.eval()
        kepala.eval()
        with torch.no_grad():
            skor = data.hitung_f1_alat(yva, dekode_kode(kepala(ae.enc(Xva_t))))["val_f1_alat"]
        if skor >= skor_terbaik:
            skor_terbaik = skor
            bobot_terbaik = (copy.deepcopy(ae.state_dict()), copy.deepcopy(kepala.state_dict()))
    ae.load_state_dict(bobot_terbaik[0])
    kepala.load_state_dict(bobot_terbaik[1])
    ae.eval()
    kepala.eval()

    with torch.no_grad():
        pred_val = dekode_kode(kepala(ae.enc(Xva_t)))
        ringkasan = data.hitung_f1_alat(yva, pred_val)
        print(f"F1 per alat (validasi): {ringkasan['val_f1_alat']} | Rinci: {ringkasan['val_f1_rinci']}")
        pred_test = None
        if final and Xte is not None:
            pred_test = dekode_kode(kepala(ae.enc(torch.tensor(Xte, dtype=torch.float32, device=device))))
    return pred_val, pred_test, yva


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--varian", default="akhir", choices=["akhir", "beku", "tanpa-rekonstruksi", "tanpa-koreksi-lampu"])
    ap.add_argument("--simulasi", action="store_true", help="uji kerangka pada sesi simulasi sementara (tidak menulis results/)")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()
    if a.simulasi:
        with tempfile.TemporaryDirectory() as tmp:
            sim_dir = _buat_folder_simulasi(Path(tmp) / "sesi-simulasi")
            t0 = time.time()
            pred_val, _, yva_sim = latih_dan_prediksi(a.seed, False, folder_sesi=[sim_dir])
            m = evaluate.metrik_klasifikasi(yva_sim, pred_val)
            print(f"[Simulasi Selesai] durasi={time.time() - t0:.1f}s | n_val={len(yva_sim)} | "
                  f"pred_val={pred_val.shape} | val_acc={m['acc']:.4f} | val_macro_f1={m['macro_f1']:.4f}")
        return
    t0 = time.time()
    pred_val, pred_test, yva = latih_dan_prediksi(a.seed, a.final, varian=a.varian)
    durasi = time.time() - t0
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    ringkas = data.hitung_f1_alat(yva, np.asarray(pred_val))
    if a.varian != "akhir":
        m = evaluate.metrik_klasifikasi(yva, np.asarray(pred_val))
        berkas = out / f"ablation_{a.varian}_seed{a.seed}.json"
        berkas.write_text(json.dumps({"varian": a.varian, "seed": a.seed, "durasi_detik": round(durasi, 1),
                                      "val_acc": round(m["acc"], 6), "val_macro_f1": round(m["macro_f1"], 6),
                                      **ringkas}, indent=2), encoding="utf-8")
        print("ablation ->", berkas.relative_to(AKAR))
        return
    np.save(out / "pred_val.npy", np.asarray(pred_val))
    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
                "--pred-val", str(out / "pred_val.npy"), "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)
    (out / f"metrics_seed{a.seed}.json").write_text((out / "metrics.json").read_text(encoding="utf-8"), encoding="utf-8")
    (out / f"f1_alat_seed{a.seed}.json").write_text(json.dumps(ringkas, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
