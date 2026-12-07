"""Verifikasi pembekuan protokol Sprint 2: keseragaman data_hash, data uji tertutup, dan cuplikan validasi."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.protokol import data

AKAR = Path(__file__).resolve().parents[1]
HASH_RESMI = "253cd7a1402639fef1ec82033dfc8a58"


def test_semua_metrics_seragam_dan_data_uji_tertutup():
    berkas_metrics = sorted((AKAR / "results").glob("*/metrics.json"))
    assert len(berkas_metrics) >= 5
    for p in berkas_metrics:
        m = json.loads(p.read_text(encoding="utf-8"))
        assert m["data_hash"] == HASH_RESMI, f"{p}: data_hash berbeda ({m['data_hash']})"
        assert m["n_test"] == 0, f"{p}: data uji tidak boleh disentuh sebelum --final!"
        assert m["n_val"] == 470, f"{p}: n_val tidak sesuai protokol"

    pred_uji = list((AKAR / "results").glob("*/pred_test.npy"))
    assert pred_uji == [], f"Ditemukan prediksi data uji sebelum waktunya: {pred_uji}"


def test_cuplikan_validasi_tersedia_dan_sesuai():
    berkas = AKAR / "reports" / "cuplikan_validasi.npz"
    assert berkas.exists(), "Jalankan python -m src.protokol.cuplikan terlebih dahulu"
    with np.load(berkas) as z:
        assert z["X"].shape == (4, 1, 400)
        assert z["X_raw"].shape == (4, 1, 400)
        assert z["nama"].tolist() == ["kipas_saja", "pompa_saja", "lampu_saja", "kombinasi"]
        k, p, l = data.urai_kode_label(z["y"])
        assert (k[0] > 0 and p[0] == 0 and l[0] == 0)
        assert (k[1] == 0 and p[1] == 1 and l[1] == 0)
        assert (k[2] == 0 and p[2] == 0 and l[2] == 1)
        assert (k[3] > 0 and p[3] == 1 and l[3] == 1)