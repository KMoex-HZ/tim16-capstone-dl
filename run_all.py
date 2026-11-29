"""Satu perintah reproduksi tim.

    python run_all.py [--seeds 1 2 3] [--final] [--hanya <nim> ...] [--tanpa-baseline] [--hanya-tabel]

Menjalankan baseline dosen (MLP, ``results/baseline``), pembanding non-DL tim (RF statistik + FFT,
``results/baseline_nondl``), dan ``models/<nim>/run.py`` setiap anggota untuk tiap seed, lalu
merakit ``reports/hasil_komparasi.md`` dari ``results/*/metrics.json`` dan ``pred_val.npy``.

``--hanya-tabel`` tidak melatih apa pun: tabel disusun dari ``results/`` yang sudah di-commit
anggota (hasil antarmesin bisa berbeda untuk seed yang sama).
F1 per alat dihitung ulang dari ``pred_val.npy`` terhadap label validasi yang sama untuk semua baris.
Kolom "Periksa artefak" memakai kriteria README: skema ``metrik/seed/data_hash``, ``data_hash``
sesuai MANIFEST, dan isi ``metrics.json`` sama dengan HEAD (jalankan ulang setelah commit).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parent
PEMBANDING = [
    ("baseline", "MLP dosen (starter)", ["-m", "src.common.baseline"]),
    ("baseline_nondl", "RF statistik + FFT (non-DL)", ["-m", "src.pembanding.baseline_nondl"]),
]


def jalankan(perintah: list[str]) -> None:
    print("$", " ".join(perintah), flush=True)
    subprocess.run(perintah, check=True, cwd=AKAR)


def periksa_artefak(nim: str, dh_manifest: str) -> tuple[dict, dict[str, bool]]:
    berkas = AKAR / "results" / nim / "metrics.json"
    m = json.loads(berkas.read_text("utf-8"))
    rel = berkas.relative_to(AKAR).as_posix()
    tercatat = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=AKAR,
                              capture_output=True).returncode == 0
    cek = {
        "skema": isinstance(m.get("metrik"), dict) and "seed" in m and "data_hash" in m,
        "data_hash": m.get("data_hash") == dh_manifest,
        "sama HEAD": tercatat and subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel],
                                                 cwd=AKAR).returncode == 0,
    }
    return m, cek


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--hanya", nargs="*", default=None, help="NIM tertentu saja")
    ap.add_argument("--tanpa-baseline", action="store_true")
    ap.add_argument("--hanya-tabel", action="store_true", help="susun tabel dari results/ tanpa melatih ulang")
    a = ap.parse_args()

    anggota = sorted(p for p in (AKAR / "models").iterdir() if p.is_dir() and (p / "run.py").exists()
                     and p.name != "TEMPLATE" and (a.hanya is None or p.name in a.hanya))

    if not a.hanya_tabel:
        if not a.tanpa_baseline:
            for _, _, modul in PEMBANDING:
                jalankan([sys.executable, *modul, "--seed", str(a.seeds[0])])
        for m in anggota:
            for s in a.seeds:
                perintah = [sys.executable, str(m / "run.py"), "--seed", str(s)]
                if a.final and s == a.seeds[-1]:
                    perintah.append("--final")
                jalankan(perintah)

    sys.path.insert(0, str(AKAR))
    from src.common import manifest, split
    from src.protokol import data

    dh = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    _, _, _, yva, _, _ = data.muat()

    kepala = ["Jalur", "Model", "seed", "F1 per alat", "F1 kipas", "F1 pompa", "F1 lampu",
              "val_acc", "val_macro_f1", "n_val", "data_hash", "Periksa artefak"]
    baris = ["| " + " | ".join(kepala) + " |", "|" + "---|" * len(kepala)]
    daftar = [(nim, label) for nim, label, _ in PEMBANDING] + [(m.name, None) for m in anggota]
    for nim, label in daftar:
        folder = AKAR / "results" / nim
        if not (folder / "metrics.json").exists():
            baris.append(f"| {nim} | {label or ''} | belum ada results/{nim}/metrics.json |" + " |" * (len(kepala) - 3))
            continue
        m, cek = periksa_artefak(nim, dh)
        f1 = ["—"] * 4
        pv = folder / "pred_val.npy"
        if pv.exists():
            p = np.load(pv)
            if len(p) == len(yva):
                r = data.hitung_f1_alat(yva, p)
                rinci = r["val_f1_rinci"]
                f1 = [f"{r['val_f1_alat']:.4f}"] + [f"{rinci.get(k, float('nan')):.4f}" for k in ("kipas", "pompa", "lampu")]
            else:
                f1 = [f"panjang {len(p)} != {len(yva)}"] + ["—"] * 3
        mt = m.get("metrik", {})
        gagal = [k for k, v in cek.items() if not v]
        status = "LULUS" if not gagal else "GAGAL: " + ", ".join(gagal)
        baris.append("| " + " | ".join([
            nim, label or str(m.get("model", "")), str(m.get("seed", "")), *f1,
            f"{mt.get('val_acc', float('nan')):.4f}", f"{mt.get('val_macro_f1', float('nan')):.4f}",
            str(m.get("n_val", "")), f"`{str(m.get('data_hash', ''))[:8]}…`", status]) + " |")

    catatan = (f"\n\ndata_hash MANIFEST: `{dh}` · n_val label validasi: {len(yva)} · "
               "F1 per alat dihitung ulang dari pred_val.npy · Periksa artefak: skema, data_hash, isi sama dengan HEAD.\n")
    (AKAR / "reports").mkdir(exist_ok=True)
    out = AKAR / "reports" / "hasil_komparasi.md"
    out.write_text("# Hasil komparasi (dibangkitkan run_all.py)\n\n" + "\n".join(baris) + catatan, encoding="utf-8")
    print("\n".join(baris))
    print("tabel komparasi ->", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
