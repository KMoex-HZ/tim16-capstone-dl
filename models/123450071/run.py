"""Jalur Transformer Encoder (trf) — 123450071 (Khairunnisa Maharani).

    python models/123450071/run.py --seed 1 [--final]
    python models/123450071/run.py --seed 1 --varian R0
    python models/123450071/run.py --seed 1 --simulasi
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

NIM = Path(__file__).resolve().parent.name     # 123450071
JALUR = "trf"                                   # jalur Transformer
KONFIGURASI_AKHIR = "R1"                        # penyempurnaan bentuk riak + FFT (Sprint 2)


def _buat_folder_simulasi(folder: Path, n_ulangan: int = 15) -> Path:
    """Bangkitkan sesi simulasi sementara (15 ulangan x 12 kombinasi @ 200 Hz)."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(16)
    t_sekarang = 1000.0
    durasi = 6.0
    jeda = 1.0

    baris_label, baris_aktuator, baris_daya = [], [], []
    kombinasi = list(product([0, 128, 255], [0, 255], [0, 255]))
    no = 0
    for ulangan in range(1, n_ulangan + 1):
        for kipas, pompa, lampu in kombinasi:
            no += 1
            t_mulai, t_selesai = t_sekarang, t_sekarang + durasi
            baris_label.append({
                "no": no,
                "ulangan": ulangan,
                "kipas": kipas,
                "pompa": pompa,
                "lampu": lampu,
                "lux": 60.0 if lampu > 0 else 230.0,
                "t_mulai_host": f"{t_mulai:.4f}",
                "t_selesai_host": f"{t_selesai:.4f}",
            })
            baris_aktuator.extend([
                {"t_host": f"{t_mulai:.4f}", "nama": "kipas", "nilai": kipas},
                {"t_host": f"{t_mulai:.4f}", "nama": "pompa", "nilai": pompa},
                {"t_host": f"{t_mulai:.4f}", "nama": "lampu", "nilai": 1 if lampu > 0 else 0},
            ])
            n_sampel = int(durasi * data.LAJU_HZ) + 20
            beban = (kipas / 255.0) * 120.0 + (pompa > 0) * 180.0 + (lampu == 0) * 90.0
            for k in range(n_sampel):
                th = t_mulai + k / data.LAJU_HZ
                te_ms = (th - 1000.0) * 1000.0
                v = 5000.0 - beban + float(rng.normal(0.0, 2.0))
                baris_daya.append([f"{th:.4f}", f"{te_ms:.2f}", "kipas", "0.0", f"{v:.2f}"])
            t_sekarang = t_selesai + jeda

    with (folder / "label.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(baris_label[0].keys()))
        w.writeheader()
        w.writerows(baris_label)
    with (folder / "aktuator.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["t_host", "nama", "nilai"])
        w.writeheader()
        w.writerows(baris_aktuator)
    with (folder / "daya.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_host", "t_esp_ms", "kanal", "arus_mA", "bus_mV"])
        w.writerows(baris_daya)
    return folder


def _ekstrak_bentuk_riak(
    Xtr: np.ndarray,
    Xva: np.ndarray,
    Xte: np.ndarray | None,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray] | None]:
    """Ekstrak kanal riak AC (diff) dan 8 fitur spektrum/kurtosis, dinormalisasi dari X_train saja."""
    def _hitung(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sig = X[:, 0, :].astype(np.float32)
        riak = np.diff(sig, axis=1, prepend=sig[:, :1])
        X_2ch = np.stack([sig, riak], axis=1)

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
        return X_2ch, fitur

    Xtr_2, f_tr = _hitung(Xtr)
    Xva_2, f_va = _hitung(Xva)
    Xte_2_f = _hitung(Xte) if Xte is not None else (None, None)

    mu_riak = Xtr_2[:, 1:2, :].mean(axis=(0, 2), keepdims=True)
    sd_riak = Xtr_2[:, 1:2, :].std(axis=(0, 2), keepdims=True) + 1e-6
    Xtr_2[:, 1:2, :] = (Xtr_2[:, 1:2, :] - mu_riak) / sd_riak
    Xva_2[:, 1:2, :] = (Xva_2[:, 1:2, :] - mu_riak) / sd_riak

    mu_f = f_tr.mean(axis=0, keepdims=True)
    sd_f = f_tr.std(axis=0, keepdims=True) + 1e-6
    f_tr = (f_tr - mu_f) / sd_f
    f_va = (f_va - mu_f) / sd_f

    if Xte is not None and Xte_2_f[0] is not None:
        Xte_2, f_te = Xte_2_f
        Xte_2[:, 1:2, :] = (Xte_2[:, 1:2, :] - mu_riak) / sd_riak
        f_te = (f_te - mu_f) / sd_f
        te_out = (Xte_2, f_te)
    else:
        te_out = None

    return (Xtr_2, f_tr), (Xva_2, f_va), te_out


def _hitung_tertukar_pompa_lampu(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """Hitung kasus 'hanya satu menyala (pompa saja / lampu saja), ditebak yang lain'."""
    pompa_saja = 2   # kipas=0, pompa=1, lampu=0
    lampu_saja = 1   # kipas=0, pompa=0, lampu=1
    pompa_ke_lampu = int(((y_true == pompa_saja) & (y_pred == lampu_saja)).sum())
    lampu_ke_pompa = int(((y_true == lampu_saja) & (y_pred == pompa_saja)).sum())
    return {
        "n_pompa_saja": int((y_true == pompa_saja).sum()),
        "n_lampu_saja": int((y_true == lampu_saja).sum()),
        "pompa_tebak_lampu": pompa_ke_lampu,
        "lampu_tebak_pompa": lampu_ke_pompa,
        "total_tertukar": pompa_ke_lampu + lampu_ke_pompa,
    }


def latih_dan_prediksi(
    seed: int,
    final: bool,
    folder_sesi: list[Path] | None = None,
    varian: str = KONFIGURASI_AKHIR,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Melatih Transformer Encoder 1D ringan pada bus_mV."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xtr, ytr, Xva, yva, Xte, _ = data.muat(folder_sesi=folder_sesi)

    # L0: pakai perintah lampu mentah (terbalik) saat latih, tetap diuji terhadap keadaan fisik
    ytr_latih = (ytr ^ 1) if varian == "L0" else ytr
    pakai_riak = varian == "R1"
    pakai_softmax12 = varian == "K1"

    if pakai_riak:
        (Xtr_in, f_tr), (Xva_in, f_va), te_pack = _ekstrak_bentuk_riak(Xtr, Xva, Xte if final else None)
    else:
        Xtr_in, f_tr = Xtr, np.zeros((len(Xtr), 1), dtype=np.float32)
        Xva_in, f_va = Xva, np.zeros((len(Xva), 1), dtype=np.float32)
        te_pack = (Xte, np.zeros((len(Xte), 1), dtype=np.float32)) if (final and Xte is not None) else None

    class TimeSeriesTransformer(nn.Module):
        def __init__(
            self,
            seq_len: int = 400,
            in_ch: int = 2 if pakai_riak else 1,
            patch_size: int = 10,
            d_model: int = 64,
            nhead: int = 4,
            num_layers: int = 2,
            dim_feedforward: int = 128,
            dropout: float = 0.2,
            num_logits: int = 12 if pakai_softmax12 else 5,
            n_fitur_spek: int = 8 if pakai_riak else 0,
        ):
            super().__init__()
            assert seq_len % patch_size == 0
            self.patch_size = patch_size
            self.n_fitur_spek = n_fitur_spek
            num_patches = seq_len // patch_size

            self.patch_proj = nn.Linear(patch_size * in_ch, d_model)
            self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model) * 0.02)
            self.spek_proj = nn.Linear(n_fitur_spek, d_model) if n_fitur_spek > 0 else None
            self.drop_in = nn.Dropout(dropout)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, num_logits)

        def forward(self, x: torch.Tensor, f: torch.Tensor | None = None) -> torch.Tensor:
            b, c, t = x.shape
            x = x.transpose(1, 2).reshape(b, t // self.patch_size, self.patch_size * c)
            token = self.patch_proj(x) + self.pos_embed
            if self.spek_proj is not None and f is not None:
                token = torch.cat([token, self.spek_proj(f).unsqueeze(1)], dim=1)
            token = self.drop_in(token)
            token = self.encoder(token)
            return self.head(self.norm(token.mean(dim=1)))

    def dekode_kode(logits: torch.Tensor) -> np.ndarray:
        if pakai_softmax12:
            return logits.argmax(dim=1).cpu().numpy().astype(np.int64)
        kipas = logits[:, :3].argmax(dim=1)
        pompa = (logits[:, 3] > 0).long()
        lampu = (logits[:, 4] > 0).long()
        return (kipas * 4 + pompa * 2 + lampu).cpu().numpy().astype(np.int64)

    model = TimeSeriesTransformer().to(device)
    n_param = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    epochs = 40
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ds_train = TensorDataset(
        torch.tensor(Xtr_in, dtype=torch.float32),
        torch.tensor(f_tr, dtype=torch.float32),
        torch.tensor(ytr_latih, dtype=torch.long),
    )
    loader = DataLoader(ds_train, batch_size=64, shuffle=True)
    va_tensor = torch.tensor(Xva_in, dtype=torch.float32, device=device)
    va_fitur = torch.tensor(f_va, dtype=torch.float32, device=device)

    with torch.no_grad():
        contoh_logit = model(va_tensor[:2], va_fitur[:2])
    print(
        f"[Transformer {varian} | seed={seed}] param={n_param} | X_train={Xtr_in.shape}, X_val={Xva_in.shape} | "
        f"logit={tuple(contoh_logit.shape)}"
    )

    skor_terbaik = -1.0
    bobot_terbaik = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        for bx, bf, by in loader:
            bx, bf, by = bx.to(device), bf.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx, bf)
            if pakai_softmax12:
                loss = F.cross_entropy(out, by)
            else:
                y_kipas = torch.div(by, 4, rounding_mode="floor")
                y_biner = torch.stack([((by >> 1) & 1).float(), (by & 1).float()], dim=1)
                loss = F.cross_entropy(out[:, :3], y_kipas) + F.binary_cross_entropy_with_logits(out[:, 3:], y_biner)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            pred_va_ep = dekode_kode(model(va_tensor, va_fitur))
            skor_ep = data.hitung_f1_alat(yva, pred_va_ep)["val_f1_alat"]
            if skor_ep >= skor_terbaik:
                skor_terbaik = skor_ep
                bobot_terbaik = copy.deepcopy(model.state_dict())

    model.load_state_dict(bobot_terbaik)
    model.eval()
    with torch.no_grad():
        pred_val = dekode_kode(model(va_tensor, va_fitur))
        ringkasan = data.hitung_f1_alat(yva, pred_val)
        tukar = _hitung_tertukar_pompa_lampu(yva, pred_val)
        m_klas = evaluate.metrik_klasifikasi(yva, pred_val)
        print(
            f"[{varian} | seed={seed}] val_f1_alat={ringkasan['val_f1_alat']:.4f} "
            f"(kipas={ringkasan['val_f1_rinci']['kipas']:.4f}, pompa={ringkasan['val_f1_rinci']['pompa']:.4f}, "
            f"lampu={ringkasan['val_f1_rinci']['lampu']:.4f}) | "
            f"val_acc={m_klas['acc']:.4f} | val_macro_f1={m_klas['macro_f1']:.4f}"
        )
        print(
            f"[{varian} | seed={seed}] tertukar pompa<->lampu (tunggal): "
            f"pompa->lampu={tukar['pompa_tebak_lampu']}/{tukar['n_pompa_saja']}, "
            f"lampu->pompa={tukar['lampu_tebak_pompa']}/{tukar['n_lampu_saja']}, "
            f"total={tukar['total_tertukar']}"
        )

        pred_test = None
        if final and te_pack is not None:
            te_tensor = torch.tensor(te_pack[0], dtype=torch.float32, device=device)
            te_fitur = torch.tensor(te_pack[1], dtype=torch.float32, device=device)
            pred_test = dekode_kode(model(te_tensor, te_fitur))

    return pred_val, pred_test, yva


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--simulasi", action="store_true", help="uji kerangka pada sesi simulasi sementara")
    ap.add_argument("--varian", default=KONFIGURASI_AKHIR, choices=["L0", "R0", "R1", "K1"])
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    if a.simulasi:
        with tempfile.TemporaryDirectory() as tmp:
            sim_dir = _buat_folder_simulasi(Path(tmp) / "sesi-simulasi")
            t0 = time.time()
            pred_val, _, yva_sim = latih_dan_prediksi(a.seed, False, folder_sesi=[sim_dir], varian=a.varian)
            durasi = time.time() - t0
            m_sim = evaluate.metrik_klasifikasi(yva_sim, pred_val)
            print(
                f"[Simulasi Selesai] durasi={durasi:.1f}s | n_val={len(yva_sim)} | "
                f"val_acc={m_sim['acc']:.4f} | val_macro_f1={m_sim['macro_f1']:.4f}"
            )
        return

    t0 = time.time()
    pred_val, pred_test, yva_real = latih_dan_prediksi(a.seed, a.final, varian=a.varian)
    durasi = time.time() - t0

    # Hanya konfigurasi akhir yang menulis results/123450071/metrics.json agar artefak ablation tidak menimpa
    if a.varian != KONFIGURASI_AKHIR:
        print(f"[Ablation {a.varian}] selesai dalam {durasi:.1f}s (tidak menimpa metrics.json konfigurasi akhir)")
        return

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val))

    perintah = [
        sys.executable,
        "-m",
        "src.common.evaluate",
        "--nim",
        NIM,
        "--model",
        JALUR,
        "--seed",
        str(a.seed),
        "--pred-val",
        str(out / "pred_val.npy"),
        "--durasi",
        f"{durasi:.1f}",
        "--perangkat",
        a.perangkat,
    ]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]

    subprocess.run(perintah, check=True, cwd=AKAR)

    metrics_text = (out / "metrics.json").read_text(encoding="utf-8")
    (out / f"metrics_seed{a.seed}.json").write_text(metrics_text, encoding="utf-8")
    f1_alat = data.hitung_f1_alat(yva_real, np.asarray(pred_val))
    (out / f"f1_alat_seed{a.seed}.json").write_text(
        json.dumps(f1_alat, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    metrics = json.loads(metrics_text)
    print("metrics.json:", json.dumps(metrics))


if __name__ == "__main__":
    main()