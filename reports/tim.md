# Laporan tim — 16 · Rogue Volt

## Ringkasan
Kami membandingkan lima keluarga model—pembanding non-DL (**Random Forest**) dan empat jalur Deep Learning (**CNN 1D**, **RNN/GRU**, **Transformer**, **Autoencoder**) serta MLP baseline starter—untuk mengenali taraf kecepatan kipas (`0`/`128`/`255`) serta status fisik pompa dan lampu (12 kode) dari sinyal tunggal tegangan rel 5 V (`bus_mV`, 200 Hz, jendela 2 detik) pada Meja 5 Volt Ruang Cerdas. **Temuan utama Sprint 2 (3 seed, `n_test = 0`):** pembanding non-DL berbasis fitur statistik mencapai rata-rata F1 per alat tertinggi (`0,9288 ± 0,0023`, latih `0,6 s`), disusul Autoencoder (`0,9062 ± 0,0091`), CNN 1D (`val_acc 0,7809 ± 0,0166`, F1 per alat `0,8889`), Transformer `R1` dengan fitur riak+FFT (`0,8694 ± 0,0042`), dan RNN/GRU (`0,8602 ± 0,0240`); untuk purwarupa **B-min** dipilih **CNN 1D (`cnn_l1.onnx`)** karena latensi inferensi paling rendah (`0,397 ms`) tanpa memerlukan praproses FFT tambahan.

## Protokol
Seluruh model dievaluasi secara adil pada protokol yang dibekukan (`src/protokol/PROTOKOL.md`, `data_hash`: `253cd7a1402639fef1ec82033dfc8a58`):
- **Data primer:** dua bagian sesi meja 17 Nov 2026 (`sesi-20261117-153501` & `sesi-20261117-182740`), total 180 kondisi (tanpa `buzzer`); 46 kondisi tidak sah dan 397 jendela bercelah `> 50 ms` dikeluarkan, menyisakan **3.355 jendela** (`1.755` latih, `470` validasi, `1.130` uji).
- **Masukan & label:** tegangan rel `bus_mV` `[1, 400]` @ 200 Hz (1 s awal kondisi dibuang; `arus_mA` kipas **tidak dipakai** sebagai `X` karena membocorkan status kipas; modul `INA219` arus total belum terpasang). Perintah lampu yang terbalik di `label.csv` dikoreksi ke keadaan fisik menggunakan sensor `lux` (`koreksi_label_lampu`).
- **Pemisahan beku & normalisasi:** split per `ulangan` (seed 2026): latih `[1, 4, 5, 6, 7, 8, 13, 15]`, validasi `[11, 14]`, dan **uji `[2, 3, 9, 10, 12]` tetap tertutup (`--final` belum dijalankan, `n_test = 0`)**. Normalisasi Z-score dihitung hanya dari `X_train`.
- **Metrik & anggaran:** F1 kipas (macro 3 taraf), F1 pompa, F1 lampu, rata-rata `val_f1_alat`, serta `val_acc` dan `val_macro_f1` dari `src.common.evaluate`; tiap jalur dijalankan 3 seed (`1, 2, 3`) dengan anggaran `≤ 20 menit` CPU laptop per run.

## Hasil

### Tabel komparasi 3 seed pada data validasi (`n_val = 470`, `n_test = 0`)
| Jalur | NIM / Kode | `val_f1_alat` (rerata ± sb) | `F1 kipas` | `F1 pompa` | `F1 lampu` | `val_acc` | `val_macro_f1` | Durasi/run |
|---|---|---|---|---|---|---|---|---|
| Baseline MLP (starter) | `baseline` (seed 1) | `0,7508` | `0,7414` | `0,7710` | `0,7400` | `0,2234` | `0,1183` | `1,8 s` |
| Non-DL RF (statistik saja) | `baseline_nondl` | **`0,9288 ± 0,0023`** | `0,9945 ± 0,0012` | `0,9068 ± 0,0034` | `0,8852 ± 0,0033` | **`0,8645 ± 0,0044`** | **`0,8009 ± 0,0023`** | **`0,6 s`** |
| Autoencoder (Conv1D + FT) | `123450079` | `0,9062 ± 0,0091` | `0,9667 ± 0,0188` | `0,8742 ± 0,0070` | `0,8776 ± 0,0135` | `0,8163 ± 0,0089` | `0,6074 ± 0,0610` | `91,9 ± 2,5 s` |
| CNN 1D (`L1 + R0`, 106.341 param) | `123450019` | `0,8889` *(seed 3: 0,8863)* | `0,9876 ± 0,0036` | `0,8553 ± 0,0154` | `0,8237 ± 0,0025` | `0,7809 ± 0,0166` | `0,6406 ± 0,0203` | `53,8 ± 9,2 s` |
| Transformer (`R1`, 71.877 param) | `123450071` | `0,8694 ± 0,0042` | `0,9763 ± 0,0034` | `0,8200 ± 0,0029` | `0,8117 ± 0,0106` | `0,7177 ± 0,0121` | `0,6176 ± 0,0770` | `17,9 ± 0,9 s` |
| RNN / GRU (`K1`, 1 lapis hidden 64) | `123450035` | `0,8602 ± 0,0240` | `0,9409 ± 0,0034` | `0,8382 ± 0,0417` | `0,8016 ± 0,0276` | `0,7376 ± 0,0439` | `0,5972 ± 0,0805` | `297,5 ± 10,6 s` |

*Catatan: `test_acc` belum ada karena data uji belum dievaluasi (`--final` hanya di akhir).*

### Ringkasan ablation utama tiap jalur (`--seed 1` atau 3 seed)
- **Non-DL RF (`catatan/analis.md`):** Menghilangkan FFT dan memakai fitur statistik saja menaikkan `val_f1_alat` dari `0,8778` (Sprint 1 + 6 pita FFT) menjadi **`0,9296`**, sedangkan menambah FFT 20 pita (`0,8537`) atau bobot kelas (`0,8653`) justru menurunkan performa.
- **CNN (`models/123450019/catatan.md`):** (1) `L0` vs `L1` koreksi lampu setara saat bit label dibalik, namun bukti `lux` (`230` vs `62,5`) membuktikan label mentah terbalik; (2) `R1` (kanal selisih linear) tidak menurunkan pertukaran `pompa↔lampu` (`88,0 ± 3,6` vs `86,7 ± 2,5` dari 280 jendela tunggal).
- **RNN (`models/123450035/catatan.md`):** (1) Kepala softmax 12 kode (`K1`) mengungguli multi-keluaran `K0` (`0,8776` vs `0,8142`); (2) penambahan kanal selisih membuat latihan tidak stabil dan menurunkan F1 alat ke `0,7770`.
- **Transformer (`models/123450071/catatan.md`):** (1) Menghilangkan koreksi lampu (`L0`) menjatuhkan `F1 lampu` dari `0,7842` ke `0,3133` (`val_acc 0,1021`); (2) `R1` (+ kanal riak AC & 8 fitur FFT/kurtosis) memangkas tertukar tunggal `pompa↔lampu` dari `27` kasus (`27/28` pompa→lampu) menjadi **`7` kasus** (`val_macro_f1` naik `0,4894 → 0,6580`); (3) softmax 12 kode (`K1`) membuat `28/28` `pompa_saja` salah ditebak.
- **Autoencoder (`models/123450079/catatan.md`):** (1) Membekukan encoder menurunkan `val_f1_alat` dari `0,9094` ke `0,7535`; (2) menghilangkan *loss* rekonstruksi menurunkan ke `0,8867`; (3) tanpa koreksi lampu menurunkan `F1 lampu` sebesar `0,096`.

### Analisis kesalahan per model
- **Kipas:** hampir sempurna di semua jalur (`F1 0,94–0,99`) karena tiap taraf PWM memberi penurunan tegangan rel yang tegas (`±130 mV` untuk PWM 128 dan `±270 mV` untuk PWM 255).
- **Pompa vs lampu:** menjadi sumber kesalahan terbesar pada CNN (terpusat pada kode 5 dan kode 9 tertukar ke kode 6 dan kode 10), RNN, dan Transformer `R0`. Pada Transformer `R1`, fitur riak+FFT memangkas tertukar kelas tunggal dari 27 menjadi 7–8 kasus, sementara RF statistik saja memisahkan keduanya lebih baik lewat statistik distribusi tegangan dalam jendela.

## Analisis
1. **Fakta eksperimen:** Penurunan rata-rata `bus_mV` saat hanya pompa menyala (`4836,9 ± 23,0 mV` pada cuplikan validasi) dan saat hanya lampu menyala (`4846,1 ± 25,2 mV`) hanya berselisih ~9–22 mV dengan simpangan baku dalam jendela 17–56 mV. Sebaliknya, pada 3 taraf kipas selisihnya mencapai ratusan mV.
2. **Interpretasi:** Karena jejak amplitudo DC pompa dan lampu tumpang tindih pada tegangan rel tunggal, model deret waktu yang hanya mengandalkan pola amplitudo (`CNN R0`, `Transformer R0`, `RNN`) mudah menukar kedua kelas ini—terutama pada validasi yang hanya berisi ~17 kondisi (masing-masing ~28 jendela) dan tidak memuat kode `0` dan `4`. Penambahan fitur spektrum FFT pada Transformer `R1` membantu membedakan kasus tunggal, tetapi pada Random Forest fitur statistik ringkasan sudah menangkap perbedaan sebaran tegangan lebih bersih tanpa terganggu derau spektrum frekuensi tinggi.
3. **Dugaan:** Jika pembacaan arus total (`INA219 0x44`) terpasang, lonjakan arus start/riak motor pompa diperkirakan akan terlihat jauh lebih tajam dibanding gangguan tegangan rel catu bersama (perlu diuji pada pengambilan data baru di masa depan).

## Rekomendasi

### Purwarupa inferensi (kartu #26 — B-min)
Jalur **CNN 1-D (`artefak/cnn_l1.onnx`)** dipilih untuk inferensi purwarupa: ukuran **`421,1 KB`**, latensi median **`0,397 ms`** per jendela (p95 `0,484 ms`, CPU laptop), selisih Torch–ONNX `8,8e-6`, dan `val_f1_alat = 0,8688` (pada ekspor `seed 1`). Jalur ini setara akurasinya dengan **Transformer `R1` (`artefak/trf_r1.onnx`)** (`335,2 KB`, latensi total **`1,098 ms`** termasuk FFT, `val_f1_alat = 0,8634`), tetapi CNN 2,8× lebih cepat dan memiliki pipeline paling sederhana tanpa ekstraksi FFT saat inferensi. Detail dan 5 contoh inferensi validasi ada di `README.md` (`artefak/cnn_l1_contoh.md`).

- **Catatan pembanding & batas berlaku:** Pembanding non-DL (**RF statistik saja**) memiliki F1 validasi tertinggi (`0,9288 ± 0,0023`) dan sangat ringan, sehingga layak dipertimbangkan untuk implementasi non-DL di CPU; sementara di sisi perangkat keras, pemasangan sensor arus total `INA219 0x44` tetap direkomendasikan untuk mengatasi keterbatasan pemisahan pompa vs lampu pada tegangan rel 5 V. Seluruh kesimpulan dibatasi pada 17 kondisi validasi dari 2 ulangan (`--final` belum dievaluasi).

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|
| Khairunnisa Maharani | `123450071` | Transformer (`trf`) | Koordinator, Penjaga Data & Protokol (`#24`, `#28`) | Ringkasan, Protokol, hasil & analisis Transformer, kompilasi akhir `reports/tim.md` & `reports/individu/123450071.md` |
| Anadia Carana | `123450019` | CNN 1D (`cnn`) | Integrator (`#25`, `#27`) | Hasil & analisis kesalahan CNN (`models/123450019/catatan.md`), tabel komparasi `run_all.py` |
| Fabiolla Charissa Putri | `123450035` | RNN / GRU (`rnn`) | Reproduksi & Purwarupa B-min (`#26`) | Hasil & ablation RNN (`models/123450035/catatan.md`), ekspor ONNX & uji purwarupa inferensi |
| Hafsa Fazila Arradhi | `123450079` | Autoencoder (`ae`) | Analis Utama non-DL (`#23`) | Hasil & ablation Autoencoder (`models/123450079/catatan.md`) dan pembanding non-DL (`catatan/analis.md`) |

**Komponen yang belum lengkap saat kompilasi ini:**
- Evaluasi akhir satu kali pada data uji (`--final`) sengaja belum dijalankan sesuai aturan pembekuan Sprint 2.
- Baris pemakaian AI untuk NIM `123450035` di `AI_LOG.md` perlu dipastikan terisi oleh yang bersangkutan sebelum penutupan Sprint 2.