# Hasil komparasi (dibangkitkan run_all.py)

| Jalur | Model | seed | F1 per alat | F1 kipas | F1 pompa | F1 lampu | val_acc | val_macro_f1 | n_val | data_hash | Periksa artefak |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | MLP dosen (starter) | 1 | 0.7411 | 0.7007 | 0.7827 | 0.7400 | 0.1745 | 0.0838 | 470 | `253cd7a1…` | LULUS |
| baseline_nondl | RF statistik + FFT (non-DL) | 3 | 0.9306 | 0.9938 | 0.9096 | 0.8885 | 0.8681 | 0.8019 | 470 | `253cd7a1…` | LULUS |
| 123450019 | cnn | 3 | 0.8863 | 0.9856 | 0.8521 | 0.8211 | 0.7723 | 0.6309 | 470 | `253cd7a1…` | LULUS |
| 123450035 | rnn | 3 | 0.8329 | 0.9376 | 0.7908 | 0.7704 | 0.6872 | 0.5046 | 470 | `253cd7a1…` | LULUS |
| 123450071 | trf | 3 | 0.8663 | 0.9791 | 0.8167 | 0.8030 | 0.7277 | 0.6660 | 470 | `253cd7a1…` | LULUS |
| 123450079 | ae | 3 | 0.8959 | 0.9515 | 0.8740 | 0.8621 | 0.8064 | 0.5371 | 470 | `253cd7a1…` | LULUS |

data_hash MANIFEST: `253cd7a1402639fef1ec82033dfc8a58` · n_val label validasi: 470 · F1 per alat dihitung ulang dari pred_val.npy · Periksa artefak: skema, data_hash, isi sama dengan HEAD.

## Rerata ± sb tiga seed (ddof=1)

| Jalur | Model | n seed | val_acc | val_macro_f1 | F1 per alat | Catatan |
|---|---|---|---|---|---|---|
| baseline | MLP dosen (starter) | 1 | 0.1745 (1 seed) | 0.0838 (1 seed) | — | metrics_seed*.json belum ada; hanya metrics.json |
| baseline_nondl | RF statistik + FFT (non-DL) | 3 | 0.8645 ± 0.0044 | 0.8009 ± 0.0023 | 0.9288 ± 0.0023 | — |
| 123450019 | cnn | 3 | 0.7809 ± 0.0166 | 0.6406 ± 0.0203 | 0.8889 ± 0.0043 | — |
| 123450035 | rnn | 3 | 0.7376 ± 0.0439 | 0.5973 ± 0.0805 | 0.8602 ± 0.0240 | — |
| 123450071 | trf | 1 | 0.7277 (1 seed) | 0.6660 (1 seed) | — | metrics_seed*.json belum ada; hanya metrics.json |
| 123450079 | ae | 3 | 0.8163 ± 0.0089 | 0.6074 ± 0.0610 | 0.9062 ± 0.0091 | — |

Disusun dari results/<jalur>/metrics_seed{1,2,3}.json, simpangan baku ddof=1. F1 per alat hanya untuk jalur yang menyimpan f1_alat_seed*.json. Baseline MLP dosen dijalankan satu seed oleh run_all.py.
