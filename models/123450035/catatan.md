# Catatan model 123450035 (jalur RNN: GRU atas deret tegangan 5 V)

## Alasan optimizer
Adam (lr 3e-3) karena adaptif dan stabil untuk RNN tanpa penyetelan awal. Gradient clipping 1,0 untuk menjaga stabilitas GRU.

## Regularisasi
Dropout 0,2 sebelum layer klasifikasi. Penyetelan lebih lanjut di Sprint 2.

## Pencarian hyperparameter (tabel)
Sprint 2.

## Ablation (>= 2)
Sprint 2.

## Hasil 3 seed konfigurasi akhir
Sprint 2. Sprint 1: seed 1 saja, val_acc 0,7404, macro-F1 0,6518, F1 alat kipas 0,9516 / pompa 0,7953 / lampu 0,8152.

## Revisi Sprint 1 (selaras spesifikasi kasus)
Target diubah menjadi per alat (kipas 3 taraf softmax, pompa dan lampu sigmoid), masukan 400 langkah x 1 fitur sesuai jendela 2 detik @ 200 Hz. Epoch terakhir dipakai, tidak memilih epoch berdasarkan validasi.
Hasil seed 1 (validasi): F1 per alat rata-rata 0,8142 (kipas 0,9331, pompa 0,7580, lampu 0,7516). Akurasi 12 kode 0,5426 dan macro-F1 12 kode 0,3718 lebih rendah karena ketiga alat harus benar sekaligus. Pelatihan 400 langkah lambat konvergen; tuning di Sprint 2.
