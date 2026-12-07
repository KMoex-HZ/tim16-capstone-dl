"""Pembanding non-DL: fitur statistik (+ FFT) lalu Random Forest.

    python -m src.pembanding.baseline_nondl --seed 1
    python -m src.pembanding.baseline_nondl --seed 1 --varian tanpa-fft
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import numpy as np
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier

from src.common import evaluate, manifest
from src.protokol import data

AKAR = manifest.AKAR
FS = data.LAJU_HZ
PITA = [(0, 5), (5, 10), (10, 20), (20, 40), (40, 70), (70, 100)]
PITA_HALUS = [(i * 5, (i + 1) * 5) for i in range(20)]
# nama varian: (pita FFT, pakai FFT, class_weight)
VARIAN = {
    "sprint1": (PITA, True, None),
    "tanpa-fft": (PITA, False, None),
    "bobot-kelas": (PITA, True, "balanced"),
    "fft-halus": (PITA_HALUS, True, None),
    "fft-mutlak": (PITA, "mutlak", None),
}
KONFIGURASI_AKHIR = "tanpa-fft"


def fitur(X, pita=PITA, pakai_fft=True):
    x = X[:, 0, :].astype(np.float64)
    rms = np.sqrt((x ** 2).mean(1))
    puncak = np.abs(x).max(1)
    f = [x.mean(1), x.std(1), rms, puncak, np.ptp(x, axis=1), puncak / (rms + 1e-9),
         kurtosis(x, axis=1), skew(x, axis=1)]
    if pakai_fft:
        sp = np.abs(np.fft.rfft(x - x.mean(1, keepdims=True), axis=1)) ** 2
        fr = np.fft.rfftfreq(x.shape[1], 1 / FS)
        tot = sp.sum(1) + 1e-12
        for lo, hi in pita:
            e = sp[:, (fr >= lo) & (fr < hi)].sum(1)
            f.append(np.log10(e + 1e-12) if pakai_fft == "mutlak" else e / tot)
        f.append(np.log10(tot))
        f.append(fr[sp.argmax(1)])
        f.append((sp * fr).sum(1) / tot)
    return np.nan_to_num(np.stack(f, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--varian", default="akhir", choices=sorted(VARIAN) + ["akhir"])
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()
    nama = KONFIGURASI_AKHIR if a.varian == "akhir" else a.varian
    pita, pakai_fft, bobot = VARIAN[nama]

    t0 = time.time()
    Xtr, ytr, Xva, yva, _, _ = data.muat()
    rf = RandomForestClassifier(n_estimators=300, random_state=a.seed, n_jobs=-1, class_weight=bobot)
    rf.fit(fitur(Xtr, pita, pakai_fft), ytr)
    pred = rf.predict(fitur(Xva, pita, pakai_fft)).astype(np.int64)
    durasi = time.time() - t0

    ringkas = data.hitung_f1_alat(yva, pred)
    print(f"[{nama}] seed {a.seed} | F1 per alat (validasi): {ringkas['val_f1_alat']} | Rinci: {ringkas['val_f1_rinci']}")

    out = AKAR / "results" / "baseline_nondl"
    out.mkdir(parents=True, exist_ok=True)
    if a.varian != "akhir":
        # ablation disimpan sendiri, metrics.json tidak ditimpa
        m = evaluate.metrik_klasifikasi(yva, pred)
        berkas = out / f"ablation_{nama}_seed{a.seed}.json"
        berkas.write_text(json.dumps({"varian": nama, "seed": a.seed, "durasi_detik": round(durasi, 1),
                                      "val_acc": round(m["acc"], 6), "val_macro_f1": round(m["macro_f1"], 6),
                                      **ringkas}, indent=2), encoding="utf-8")
        print("ablation ->", berkas.relative_to(AKAR))
        return

    np.save(out / "pred_val.npy", pred)
    subprocess.run([sys.executable, "-m", "src.common.evaluate", "--nim", "baseline_nondl",
                    "--model", "rf_statfft" if pakai_fft else "rf_stat", "--seed", str(a.seed),
                    "--pred-val", str(out / "pred_val.npy"), "--durasi", f"{durasi:.1f}",
                    "--perangkat", a.perangkat], check=True, cwd=AKAR)
    (out / f"metrics_seed{a.seed}.json").write_text((out / "metrics.json").read_text(encoding="utf-8"), encoding="utf-8")
    (out / f"f1_alat_seed{a.seed}.json").write_text(json.dumps(ringkas, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
