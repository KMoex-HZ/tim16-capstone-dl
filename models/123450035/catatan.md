# Catatan model 123450035 (jalur RNN: GRU atas deret tegangan bus_mV)

## Alasan optimizer
Adam (lr 3e-3) karena adaptif dan stabil untuk RNN tanpa penyetelan awal. Gradient clipping 1,0 untuk menjaga stabilitas GRU.

## Regularisasi
Dropout 0,2 sebelum layer klasifikasi, dan gradient clipping 1,0. Tidak ada penyetelan dropout di Sprint 2 (lihat bagian hyperparameter).

## Pencarian hyperparameter (tabel)
Tidak ada pencarian hyperparameter di Sprint 2. Fokus pada dua ablation di bawah. Hyperparameter tetap: hidden 64, 1 lapis GRU, lr 3e-3, batch 64, 25 epoch, dropout 0,2.

## Ablation (>= 2)
Semua ablation: validasi, seed 1, epoch terakhir dipakai (tidak memilih epoch terbaik), data_hash 253cd7a1402639fef1ec82033dfc8a58.

| Varian | F1 alat | kipas | pompa | lampu | Kesimpulan |
|---|---|---|---|---|---|
| K0 + sinyal (Sprint 1) | 0,8142 | 0,9331 | 0,7580 | 0,7516 | patokan |
| K1: softmax 12 kode gabungan | 0,8776 | 0,9408 | 0,8690 | 0,8230 | lebih baik pada seed 1, terutama pompa (+0,111) dan lampu (+0,071); dikonfirmasi tiga seed di bawah |
| K0 + kanal selisih antar titik (R1) | 0,7770 | 0,8957 | 0,7107 | 0,7247 | tidak membantu dan latihan kurang stabil (loss sempat naik di epoch 12 sampai 14) |

Ablation A menguji keputusan Sprint 1 yang menolak K1 karena data per kode tipis. Untuk RNN ini, alasan itu tidak terbukti: K1 justru lebih baik dan lossnya turun lebih mulus. Ablation B menjawab saran fokus pompa dan lampu: menambah kanal selisih tidak membantu, jadi pembeda pompa vs lampu kemungkinan bukan sekadar perubahan cepat sinyal.

## Hasil 3 seed konfigurasi akhir
Konfigurasi akhir: K1 (softmax 12 kode) + masukan sinyal 400 x 1. Dipilih dari hasil validasi ablation, bukan dari data uji. `--final` tidak dijalankan.

| F1 validasi | seed 1 | seed 2 | seed 3 | rerata ± std |
|---|---|---|---|---|
| rata-rata alat | 0,8776 | 0,8702 | 0,8329 | 0,8602 ± 0,0240 |
| kipas | 0,9408 | 0,9443 | 0,9376 | 0,9409 ± 0,0034 |
| pompa | 0,8690 | 0,8549 | 0,7908 | 0,8382 ± 0,0417 |
| lampu | 0,8230 | 0,8114 | 0,7704 | 0,8016 ± 0,0276 |

Std dihitung sampel (n-1). Pembanding Sprint 1 (K0, tiga seed): rata-rata alat 0,796 ± 0,029. Kipas stabil, sedangkan pompa dan lampu paling goyah antar seed.

Keterbatasan: konfigurasi dipilih dari satu seed validasi (470 jendela, 2 ulangan) sehingga selisih kecil antar varian belum tentu bermakna. Hasil akhir tiap run berayun antar epoch, jadi epoch terakhir dipakai apa adanya. Validasi tidak memuat kode 0 dan 4 (akibat split tim).

## Revisi Sprint 1 (selaras spesifikasi kasus)
Target per alat (kipas 3 taraf softmax, pompa dan lampu sigmoid), masukan 400 langkah x 1 fitur sesuai jendela 2 detik @ 200 Hz. Hasil seed 1: F1 alat 0,8142 (kipas 0,9331, pompa 0,7580, lampu 0,7516).
