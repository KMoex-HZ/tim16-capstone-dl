# Catatan model 123450019 (CNN 1D — `cnn`)

## Kesesuaian masukan dan label dengan spesifikasi kasus

Data primer meja (`sesi-20261117-153501` + `sesi-20261117-182740`, sha256 cocok dengan `data/MANIFEST.json`) direkam dengan rencana revisi yang berbeda dari keterangan kasus tim 16:

| Aspek | Keterangan kasus | Data yang terekam | Bukti |
|---|---|---|---|
| Kipas | 0, 255 | 0, 128, 255 (3 taraf) | `rencana.yaml`, kolom `kipas` di `label.csv` |
| Buzzer | faktor ke-4 (0/1) | tidak menjadi faktor (tidak ada kolom `buzzer`; nilai aktuator selalu 0) | `label.csv`, `aktuator.csv` |
| Jumlah kondisi | 240 (16 × 15) | 180 (12 × 15) | `log.txt` "kondisi 180/180" |
| Kanal `daya.csv` | `kanal = total` (INA219 0x44) | hanya `kanal = kipas` (INA219 0x40); modul total belum terpasang | kolom `kanal` |

Akibatnya masukan "arus total" dan label buzzer tidak tersedia pada data meja. Jalur ini mengikuti protokol tim:

- **Masukan**: `bus_mV` (tegangan rel 5 V bersama) sebagai proksi beban total, bukan `arus_mA` kanal kipas. Rata-rata per kondisi (1 detik pertama dibuang) menunjukkan `bus_mV` berubah untuk ketiga alat, sedangkan `arus_mA` kipas hanya mengikuti kipas:

  | Alat menyala | Δ `bus_mV` | Δ `arus_mA` kanal kipas |
  |---|---|---|
  | Kipas 0 → 128 → 255 | turun ± 130 → ± 270 mV | naik 0 → ± 110 → ± 240 mA |
  | Pompa 0 → 255 | turun ± 150 mV | ± 0 |
  | Lampu 0 → 255 | naik ± 150 mV (menurut perintah mentah) | ± 0 |

  Catatan (Sprint 2): arah Δ lampu di atas mengikuti perintah mentah, yang terbalik terhadap keadaan fisik. Dalam keadaan fisik, lampu menyala menurunkan `bus_mV` ± 143 mV (kipas 255: kode 8 = 4693 mV, kode 9 = 4550 mV; rata-rata data latih), searah dengan pompa (kode 10 = 4545 mV, ± 148 mV). Karena itu amplitudo rata-rata tidak membedakan pompa dari lampu.

- **Label**: 3 taraf kipas (softmax) + pompa + lampu (sigmoid, BCE), dikodekan `kipas*4 + pompa*2 + lampu` (12 kode). Label lampu dikoreksi ke keadaan fisik oleh `koreksi_label_lampu` (berbasis `lux`).
- **Kualitas data**: kondisi 26–47 pada `sesi-20261117-153501` tidak memiliki sampel daya (Wi-Fi ESP32 putus). Daftar lengkap kondisi yang dikeluarkan (46 dari 180; tersisa 134) ada di `data/CATATAN-SESI.md`.

Status: adaptasi ini diajukan kepada pembimbing (tanggal: 29 Nov 2026). Bila pembimbing meminta spesifikasi asli (arus total + buzzer), diperlukan sesi rekam ulang dengan INA219 total terpasang.

## Alasan optimizer

Menggunakan **AdamW** (`lr=1e-3`, `weight_decay=1e-2`) dipadukan dengan penjadwalan **CosineAnnealingLR**, disamakan dengan jalur Transformer agar tabel komparasi mengukur perbedaan arsitektur, bukan perbedaan optimizer. Skala gradien antar blok konvolusi berbeda jauh karena jumlah kanal naik 1 → 32 → 64 → 128, sehingga pembaruan adaptif per parameter lebih stabil daripada SGD dengan satu laju belajar tunggal. *Decoupled weight decay* berarti peluruhan bobot dipisahkan dari penskalaan gradien adaptif Adam. Catatan: karena optimizer menerima `model.parameters()`, peluruhan bobot juga mengenai γ/β BatchNorm, LayerNorm, dan bias. Pengecualian parameter normalisasi (param group `weight_decay=0`) tidak dikerjakan di Sprint 2.

## Regularisasi

1. **Dropout** (`p=0.25`) pada kepala, setelah `AdaptiveAvgPool1d(1)` dan `LayerNorm(128)`, sebelum lapisan `Linear(128, 5)`.
2. **Weight Decay** (`1e-2`) pada optimizer AdamW.
3. **BatchNorm** setelah setiap `Conv1d` (4 blok), yang di samping menstabilkan latihan juga memberi efek regularisasi dari derau statistik per batch.
4. **Global average pooling** sebagai pengganti `Flatten`. Meratakan (128, 25) menjadi 128 memangkas kepala dari 16.005 parameter menjadi 645, sekaligus membuat keluaran tidak bergantung pada posisi kejadian di dalam jendela.
5. **Gradient Clipping** (`max_norm=1.0`) serta penyimpanan bobot terbaik berdasarkan rata-rata F1 per alat pada data validasi (`val_f1_alat`). Keterbatasan: karena epoch dipilih dan dilaporkan pada validasi yang sama, skor validasi optimistis (besarnya diukur di bagian Sprint 2); pembanding yang adil adalah data uji (`--final`), yang belum dijalankan.

Koreksi docstring `run.py`: kernel 3 pada blok ke-4 bekerja pada sinyal yang sudah diturunkan ×8 (± 25 Hz efektif), sehingga tidak menangkap riak berfrekuensi tinggi; riak cepat hanya dapat ditangkap blok pertama.

## Pencarian hyperparameter (tabel)

| Eksperimen | kernel | lebar | dropout | lr | Hasil Validasi (`--seed 1`) |
|---|---|---|---|---|---|
| Konfigurasi Sprint 1 (protokol `bus_mV`, 12 kode) | 9-7-5-3 | 32 | 0.25 | 1e-3 | `val_f1_alat`: `0.8865` (kipas `0.9918`, pompa `0.8418`, lampu `0.8260`), `val_acc`: `0.770213`, `val_macro_f1`: `0.626979`, `n_val`: 470 |

Parameter model 106.341. Medan reseptif 68 cuplikan (0,34 detik dari jendela 2 detik).

Latih ulang 29 Nov 2026 di laptop CPU (`reports/individu/log_cnn_123450019_seed1.txt`) menghasilkan metrik identik dengan run sebelumnya.

## Bukti artefak

- `data_hash` `253cd7a1402639fef1ec82033dfc8a58` sama dengan sidik dari `data/MANIFEST.json` (`manifest.data_hash` + `split.SEED_SPLIT`, lihat `src/common/evaluate.py`); kedelapan berkas data cocok sha256 (`reports/individu/bukti_data_hash_123450019.txt`).
- Uji protokol: `pytest` 5 passed termasuk `test_data_primer_meja_valid_dan_tidak_bocor` (`reports/log_pytest_primer.txt`).
- Pemeriksaan artefak lokal sesuai kriteria README (skema `metrik/seed/data_hash`, `data_hash` sesuai MANIFEST, isi sama dengan HEAD, ter-commit): 4/4 LULUS (`reports/individu/periksa_artefak_123450019.txt`). Tombol *Periksa artefak* DSWorkbench belum ditemukan; sudah ditanyakan ke asisten.

## Ablation (>= 2)

Dua ablation yang dikerjakan di Sprint 2 adalah pilihan pembimbing no. 1 (koreksi lampu, L0 vs L1) dan no. 2 (amplitudo vs bentuk, R0 vs R1). Hasilnya ada di bagian "Sprint 2: ablation dan konfigurasi akhir" di bawah. Rencana awal (GELU vs ReLU, AdaptiveAvgPool vs AvgPool + MaxPool, pengecualian weight decay pada parameter normalisasi) tidak dikerjakan.

## Hasil 3 seed konfigurasi akhir

Konfigurasi akhir = konfigurasi Sprint 1 tanpa perubahan (L1 + R0), seed 1, 2, 3 (`results/123450019/metrics_seed{1,2,3}.json`). Rerata ± simpangan baku ada di bagian "Sprint 2" di bawah. R1 tidak dipilih karena tidak memberi perbaikan di luar simpangan baku.

Catatan: `--seed 1` yang sama menghasilkan `val_macro_f1` `0.5415` dan `0.6116` pada dua mesin berbeda untuk jalur `trf`, sehingga rata-rata ± simpangan tiga seed wajib dilaporkan sebelum menyimpulkan jalur mana yang unggul. Pada mesin penulis, jalur CNN deterministik (seed 1 dijalankan dua kali, semua metrik identik). Seed 3 di mesin ini (`val_acc` 0,7723, `val_macro_f1` 0,6309) berbeda dari baris tim pada `reports/hasil_komparasi.md` (0,7617 dan 0,7095), yang berasal dari run di perangkat lain. Angka `results/123450019/` di cabang ini berasal dari mesin penulis.

## Sprint 2: ablation dan konfigurasi akhir

**Lingkungan.** Python 3.10.11, torch 2.14.1+cpu, CPU laptop, sekitar 1 menit per run (53,6 s untuk seed 1). Data Sprint 1 apa adanya (validasi ulangan [11, 14], 470 jendela, sekitar 17 kondisi). `--final` tidak dijalankan (`n_test` = 0). Statistik: rerata ± simpangan baku sampel (ddof=1), 3 seed (1, 2, 3). Kepala model: softmax 3 kelas kipas + 2 logit sigmoid (BCE) untuk pompa dan lampu.

**Definisi metrik.** `val_acc` = akurasi 12 kode eksak. `val_macro_f1` = macro-F1 12 kode pada kode yang hadir (10 kode; kode 0 dan 4 tidak punya jendela validasi). F1 pompa dan lampu = F1 kelas "nyala" (biner); F1 kipas = macro-F1 3 taraf; `val_f1_alat` = rata-rata ketiganya. "Tertukar" = jendela dengan tepat satu alat (pompa atau lampu) menyala yang diprediksi sebagai alat lainnya menyala (dari 280 jendela).

**Bias seleksi.** Bobot dipilih pada epoch dengan `val_f1_alat` tertinggi di validasi yang sama, sehingga kolom "terbaik" optimistis. Kolom "akhir" adalah epoch ke-40 tanpa seleksi. Untuk L1, seleksi menaikkan `acc` dari 0,740 menjadi 0,781, F1 pompa dari 0,821 menjadi 0,855, dan F1 lampu dari 0,803 menjadi 0,824. Karena itu perbandingan antarvarian harus dibaca pada kolom "akhir" bila selisihnya kecil.

### Konfigurasi akhir (L1 + R0)

| Metrik | terbaik (rerata ± sb) | epoch akhir (rerata ± sb) |
|---|---|---|
| val_acc | 0,7809 ± 0,0166 | 0,7404 ± 0,0021 |
| val_macro_f1 | 0,6406 ± 0,0203 | 0,6323 ± 0,0040 |
| F1 kipas (macro) | 0,9876 ± 0,0036 | 0,9890 ± 0,0012 |
| F1 pompa (nyala) | 0,8553 ± 0,0154 | 0,8214 ± 0,0014 |
| F1 lampu (nyala) | 0,8237 ± 0,0025 | 0,8029 ± 0,0066 |

Per seed (terbaik), `val_acc`: 0,7702 / 0,8000 / 0,7723; `val_macro_f1`: 0,6270 / 0,6639 / 0,6309.

### Ablation 1: koreksi lampu (L0 perintah mentah vs L1 keadaan fisik), 3 seed

| Varian | F1 lampu nyala fisik (terbaik / akhir) | F1 lampu mati fisik (terbaik / akhir) |
|---|---|---|
| L1 | 0,8237 ± 0,0025 / 0,8029 ± 0,0066 | 0,7781 ± 0,0091 / 0,7163 ± 0,0057 |
| L0 | 0,8382 ± 0,0145 / 0,7980 ± 0,0078 | 0,7555 ± 0,0241 / 0,7115 ± 0,0078 |

Pada kerangka label masing-masing, F1 lampu L1 = 0,8237 (kelas positif = nyala fisik) dan F1 lampu L0 = 0,7555 (kelas positif = perintah nyala = mati fisik). Selisih 0,07 berasal dari asimetri kelas: lampu fisik mati hanya sekitar 36% jendela validasi, bukan dari mutu model.

Kesimpulan: L0 dan L1 setara pada kerangka yang sama, karena koreksi hanya membalik satu bit label, dan selisih F1 pada kerangka label masing-masing berasal dari asimetri kelas.

Bukti koreksi: lux (median 230 saat perintah 0 dan 62,5 saat perintah 255 pada `sesi-20261117-182740`; kondisi dengan lux basi 240,0 dibuang dari deteksi), bukan F1 model.

### Ablation 2: amplitudo vs bentuk (R0 vs R1), 3 seed

| Varian | F1 pompa | F1 lampu | tertukar (dari 280) |
|---|---|---|---|
| R0, terbaik / akhir | 0,8553 ± 0,0154 / 0,8214 ± 0,0014 | 0,8237 ± 0,0025 / 0,8029 ± 0,0066 | 86,7 ± 2,5 / 105,3 ± 2,5 |
| R1, terbaik / akhir | 0,8530 ± 0,0251 / 0,8213 ± 0,0057 | 0,8213 ± 0,0210 / 0,7981 ± 0,0008 | 88,0 ± 3,6 / 108,7 ± 1,5 |

R1 = dua kanal tambahan: selisih sampel dan sinyal tanpa rerata jendela, dengan skala dari data latih saja. Keduanya transformasi linear dari masukan, sehingga lapisan konvolusi pertama dapat mempelajarinya sendiri. R1 bukan energi pita FFT atau kurtosis seperti pada usulan pembimbing. Macro-F1 R1 (terbaik) 0,6805 ± 0,0562 vs 0,6406 ± 0,0203 pada R0 tidak terpisah antar seed (R1: 0,618 / 0,697 / 0,726).

Kesimpulan: kanal turunan linear tidak menurunkan pertukaran pompa↔lampu; fitur nonlinear (energi pita FFT, kurtosis) belum diuji.

### Batas

- Validasi hanya sekitar 17 kondisi (ulangan 11 dan 14); satu kondisi bernilai sekitar 28 jendela atau 6% validasi. Kode 0 dan 4 tidak punya jendela validasi.
- Pada `pred_val.npy` seed 3 (L1, checkpoint terbaik, mesin penulis): satu kondisi kode 5 (kipas 128 + lampu saja, 28 jendela) seluruhnya dibaca kode 6 (kipas 128 + pompa saja), dan kode 9 (kipas 255 + lampu saja, 56 jendela, 2 kondisi) seluruhnya dibaca kode 10 (kipas 255 + pompa saja); kode 10 benar 56 dari 56. Ketiga kondisi ini menyumbang 84 dari 89 jendela "tertukar" pada seed tersebut. Pada `pred_val.npy` seed 3 hasil integrasi tim (perangkat lain), kode 9 benar 13/56 dan kode 10 benar 24/56, jadi hasil seed yang sama berbeda antar mesin.
- Karena pertukaran pompa↔lampu terkonsentrasi pada tiga kondisi yang sama di semua seed, simpangan baku antar seed pada "tertukar" meremehkan ketidakpastian sebenarnya. Selisih R0 vs R1 pada metrik ini (sekitar 1 sampai 3 jendela) jauh di bawah satu kondisi (28 jendela) dan tidak dapat ditafsirkan.
- Selisih rata-rata `bus_mV` pompa saja vs lampu saja (data latih): ± 22 mV pada kipas 0, ± 18 mV pada kipas 128, dan ± 5 mV pada kipas 255, dengan simpangan baku dalam jendela 17–56 mV. Satu kanal tegangan rel sulit membedakan keduanya, terutama pada kipas 255.
- 46 dari 180 kondisi dikeluarkan (Wi-Fi putus atau status aktuator tidak sesuai perintah), sehingga kelas "mati" kurang terwakili di validasi (lampu mati 36% di validasi vs 45% di data latih).
- Pemilihan varian dan pelaporan dilakukan pada validasi yang sama, jadi seluruh angka validasi optimistis. Data uji belum disentuh (`--final` tidak dijalankan).