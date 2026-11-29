# Hasil komparasi (dibangkitkan run_all.py)

| Jalur | Model | seed | F1 per alat | F1 kipas | F1 pompa | F1 lampu | val_acc | val_macro_f1 | n_val | data_hash | Periksa artefak |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | MLP dosen (starter) | 1 | 0.7508 | 0.7414 | 0.7710 | 0.7400 | 0.2234 | 0.1183 | 470 | `253cd7a1…` | LULUS |
| baseline_nondl | RF statistik + FFT (non-DL) | 1 | 0.8778 | 0.9979 | 0.8439 | 0.7915 | 0.7702 | 0.7131 | 470 | `253cd7a1…` | LULUS |
| 123450019 | cnn | 1 | 0.8865 | 0.9918 | 0.8418 | 0.8260 | 0.7702 | 0.6270 | 470 | `253cd7a1…` | LULUS |
| 123450035 | rnn | 1 | 0.8142 | 0.9331 | 0.7580 | 0.7516 | 0.5426 | 0.3718 | 470 | `253cd7a1…` | LULUS |
| 123450071 | trf | 1 | 0.8843 | 0.9755 | 0.8933 | 0.7842 | 0.7340 | 0.4894 | 470 | `253cd7a1…` | LULUS |
| 123450079 | ae | 1 | 0.9094 | 0.9608 | 0.8812 | 0.8863 | 0.8191 | 0.6412 | 470 | `253cd7a1…` | LULUS |

data_hash MANIFEST: `253cd7a1402639fef1ec82033dfc8a58` · n_val label validasi: 470 · F1 per alat dihitung ulang dari pred_val.npy · Periksa artefak: skema, data_hash, isi sama dengan HEAD.
