# Hasil komparasi (dibangkitkan run_all.py)

| Jalur | Model | seed | F1 per alat | F1 kipas | F1 pompa | F1 lampu | val_acc | val_macro_f1 | n_val | data_hash | Periksa artefak |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | MLP dosen (starter) | 1 | 0.7411 | 0.7007 | 0.7827 | 0.7400 | 0.1745 | 0.0838 | 470 | `253cd7a1…` | GAGAL: sama HEAD |
| baseline_nondl | RF statistik + FFT (non-DL) | 1 | 0.8778 | 0.9979 | 0.8439 | 0.7915 | 0.7702 | 0.7131 | 470 | `253cd7a1…` | GAGAL: sama HEAD |
| 123450019 | cnn | 3 | 0.8894 | 0.9877 | 0.8346 | 0.8459 | 0.7617 | 0.7095 | 470 | `253cd7a1…` | GAGAL: sama HEAD |
| 123450035 | rnn | 3 | 0.8107 | 0.9135 | 0.7555 | 0.7631 | 0.5723 | 0.3888 | 470 | `253cd7a1…` | GAGAL: sama HEAD |
| 123450071 | trf | 3 | 0.9218 | 0.9938 | 0.8940 | 0.8776 | 0.8319 | 0.7116 | 470 | `253cd7a1…` | GAGAL: sama HEAD |
| 123450079 | ae | 3 | 0.8862 | 0.9635 | 0.8446 | 0.8506 | 0.7532 | 0.5350 | 470 | `253cd7a1…` | GAGAL: sama HEAD |

data_hash MANIFEST: `253cd7a1402639fef1ec82033dfc8a58` · n_val label validasi: 470 · F1 per alat dihitung ulang dari pred_val.npy · Periksa artefak: skema, data_hash, isi sama dengan HEAD.
