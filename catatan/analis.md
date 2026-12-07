# Catatan Analis: pembanding non-DL (123450079)

Pembanding: Random Forest 300 pohon pada fitur dari jendela 2 detik `bus_mV`, 12 kelas, split per ulangan sesuai `src/protokol`. Kode: `src/pembanding/baseline_nondl.py`.

## Ablation fitur dan bobot kelas (seed 1, data validasi)

| Varian | F1 per alat | kipas | pompa | lampu | Kesimpulan |
|---|---|---|---|---|---|
| Sprint 1: statistik + 6 pita FFT relatif | 0,8778 | 0,9979 | 0,8439 | 0,7915 | acuan |
| Statistik saja (tanpa FFT) | **0,9296** | 0,9959 | 0,9077 | 0,8852 | terbaik, pompa dan lampu naik |
| Statistik + FFT 20 pita (5 Hz) | 0,8537 | 0,9979 | 0,8065 | 0,7566 | FFT lebih halus malah turun |
| Statistik + FFT energi mutlak (log) | 0,8707 | 0,9897 | 0,8412 | 0,7811 | tidak membantu pompa |
| Sprint 1 + bobot kelas seimbang | 0,8653 | 0,9959 | 0,8242 | 0,7759 | bobot kelas tidak membantu |

Saran pembimbing menguatkan FFT untuk pompa sudah dicoba (FFT 20 pita dan energi mutlak). Hasilnya F1 pompa turun, bukan naik. Pada data ini, informasi pembeda alat ada di level tegangan (rata-rata, RMS, puncak), dan fitur FFT menambah derau. Itu dugaan dari kepentingan fitur Random Forest (fitur statistik sekitar 77%), belum diuji lebih jauh.

## Konfigurasi akhir (statistik saja), tiga seed

| seed | F1 per alat | val_acc | val_macro_f1 |
|---|---|---|---|
| 1 | 0,9296 | 0,8660 | 0,8026 |
| 2 | 0,9263 | 0,8596 | 0,7983 |
| 3 | 0,9306 | 0,8681 | 0,8019 |
| rerata ± sd | 0,9288 ± 0,0023 | 0,8645 ± 0,0044 | 0,8009 ± 0,0023 |

Rinci rerata ± sd: kipas 0,9945 ± 0,0012; pompa 0,9068 ± 0,0034; lampu 0,8852 ± 0,0033.
Berkas: `results/baseline_nondl/metrics_seed{1,2,3}.json`, `f1_alat_seed{1,2,3}.json`, `ablation_*.json`.

## Batas
Satu sesi meja (dua sesi 17 Nov), split tetap 8/2/5 ulangan, belum tiga lipatan. Tidak dijalankan pada data uji.