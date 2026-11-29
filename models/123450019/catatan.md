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
  | Lampu 0 → 255 | naik ± 150 mV | ± 0 |

- **Label**: 3 taraf kipas (softmax) + pompa + lampu (sigmoid), dikodekan `kipas*4 + pompa*2 + lampu` (12 kode).
- **Kualitas data**: kondisi 26–47 pada `sesi-20261117-153501` tidak memiliki sampel daya (Wi-Fi ESP32 putus); kondisi dengan sampel tidak lengkap dicatat di `data/CATATAN-SESI.md`.

Status: adaptasi ini diajukan kepada pembimbing (tanggal: 29 Nov 2026). Bila pembimbing meminta spesifikasi asli (arus total + buzzer), diperlukan sesi rekam ulang dengan INA219 total terpasang.

## Alasan optimizer

Menggunakan **AdamW** (`lr=1e-3`, `weight_decay=1e-2`) dipadukan dengan penjadwalan **CosineAnnealingLR**, disamakan dengan jalur Transformer agar tabel komparasi mengukur perbedaan arsitektur, bukan perbedaan optimizer. Skala gradien antar blok konvolusi berbeda jauh karena jumlah kanal naik 1 → 32 → 64 → 128, sehingga pembaruan adaptif per parameter lebih stabil daripada SGD dengan satu laju belajar tunggal. *Decoupled weight decay* berarti peluruhan bobot dipisahkan dari penskalaan gradien adaptif Adam. Catatan: karena optimizer menerima `model.parameters()`, peluruhan bobot saat ini juga mengenai γ/β BatchNorm, LayerNorm, dan bias; pengecualian parameter normalisasi (param group `weight_decay=0`) direncanakan sebagai bagian penyetelan Sprint 2.

## Regularisasi

1. **Dropout** (`p=0.25`) pada kepala, setelah `AdaptiveAvgPool1d(1)` dan `LayerNorm(128)`, sebelum lapisan `Linear(128, 5)`.
2. **Weight Decay** (`1e-2`) pada optimizer AdamW.
3. **BatchNorm** setelah setiap `Conv1d` (4 blok), yang di samping menstabilkan latihan juga memberi efek regularisasi dari derau statistik per batch.
4. **Global average pooling** sebagai pengganti `Flatten`. Meratakan (128, 25) menjadi 128 memangkas kepala dari 16.005 parameter menjadi 645, sekaligus membuat keluaran tidak bergantung pada posisi kejadian di dalam jendela.
5. **Gradient Clipping** (`max_norm=1.0`) serta penyimpanan bobot terbaik berdasarkan rata-rata F1 per alat pada data validasi (`val_f1_alat`). Keterbatasan: karena epoch dipilih dan dilaporkan pada validasi yang sama, skor validasi cenderung sedikit optimis; pembanding yang adil tetap data uji pada Sprint 2.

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

*(Akan dilengkapi pada Sprint 2: perbandingan aktivasi `GELU` vs `ReLU`, serta `AdaptiveAvgPool` vs gabungan `AvgPool + MaxPool` pada kepala)*

Dasar pemilihan kedua ablation: aktivasi `GELU` dipakai agar selaras dengan jalur Transformer dan belum diuji terhadap `ReLU` yang dipakai di materi kuliah; sementara rata-rata global mempertahankan tingkat rata-rata fitur tetapi meratakan puncak sesaat (misalnya lonjakan saat pompa atau lampu berubah keadaan), sehingga penambahan `MaxPool` global diuji untuk pompa dan lampu, dua alat dengan F1 terendah di Sprint 1.

## Hasil 3 seed konfigurasi akhir

*(Akan dilengkapi pada Sprint 2 untuk `--seed 1`, `--seed 2`, `--seed 3`)*

Catatan untuk Sprint 2: `--seed 1` yang sama menghasilkan `val_macro_f1` `0.5415` dan `0.6116` pada dua mesin berbeda untuk jalur `trf`, sehingga rata-rata ± simpangan tiga seed wajib dilaporkan sebelum menyimpulkan jalur mana yang unggul.
