"""Bangkitkan 4 cuplikan validasi (kipas saja, pompa saja, lampu saja, kombinasi) tanpa menyentuh data uji."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.protokol import data  # noqa: E402


def buat_cuplikan() -> Path:
    _, _, X_va_raw, y_va, _, _ = data.muat(standar=False)
    _, _, X_va, _, _, _ = data.muat(standar=True)

    k, p, l = data.urai_kode_label(y_va)
    kriteria = [
        ("kipas_saja", (k > 0) & (p == 0) & (l == 0)),
        ("pompa_saja", (k == 0) & (p == 1) & (l == 0)),
        ("lampu_saja", (k == 0) & (p == 0) & (l == 1)),
        ("kombinasi", (k > 0) & (p == 1) & (l == 1)),
    ]

    indeks_terpilih, nama_list = [], []
    for nama, mask in kriteria:
        calon = np.flatnonzero(mask)
        if len(calon) == 0:
            raise ValueError(f"Tidak ditemukan cuplikan validasi untuk kondisi: {nama}")
        indeks_terpilih.append(int(calon[0]))
        nama_list.append(nama)

    out_npz = AKAR / "reports" / "cuplikan_validasi.npz"
    out_md = AKAR / "reports" / "cuplikan_validasi.md"
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    X_sel = X_va[indeks_terpilih].astype(np.float32)
    X_raw_sel = X_va_raw[indeks_terpilih].astype(np.float32)
    y_sel = y_va[indeks_terpilih].astype(np.int64)
    np.savez(out_npz, X=X_sel, X_raw=X_raw_sel, y=y_sel, nama=np.asarray(nama_list))

    baris = [
        "# Cuplikan Validasi Sprint 2 (Tanpa Menyentuh Data Uji)",
        "",
        "Diambil hanya dari split **validasi** (`ulangan` 11 & 14) untuk persiapan inferensi purwarupa `#26`.",
        "",
        "| Cuplikan | Kode | Taraf Kipas | Pompa | Lampu (fisik) | `bus_mV` mentah (rata-rata ± std) |",
        "|---|---|---|---|---|---|",
    ]
    for i, nama in enumerate(nama_list):
        kode = int(y_sel[i])
        ki, po, la = data.urai_kode_label(np.array([kode]))
        taraf_kipas = data.TARAF_KIPAS[int(ki[0])]
        raw = X_raw_sel[i, 0]
        baris.append(
            f"| `{nama}` | `{kode}` | `{taraf_kipas}` | `{int(po[0])}` | `{int(la[0])}` | "
            f"{raw.mean():.1f} ± {raw.std():.1f} mV |"
        )
    out_md.write_text("\n".join(baris) + "\n", encoding="utf-8")
    print(f"Tersimpan {len(nama_list)} cuplikan validasi -> {out_npz.relative_to(AKAR)} & {out_md.relative_to(AKAR)}")
    return out_npz


if __name__ == "__main__":
    buat_cuplikan()