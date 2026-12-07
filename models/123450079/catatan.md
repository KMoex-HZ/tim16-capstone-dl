# Catatan model 123450079 (Autoencoder, `ae`)

## Kesesuaian masukan dan label
Mengikuti `src/protokol/PROTOKOL.md`: masukan `bus_mV` jendela 2 detik (400 titik), 12 kode (`kipas*4 + pompa*2 + lampu`). Sensor arus total belum terpasang pada sesi 17 Nov (`data/CATATAN-SESI.md`), jadi arus kipas tidak dipakai. Rincian penyimpangan dari kartu kasus ada di catatan jalur CNN (`models/123450019/catatan.md`).

## Alasan optimizer
Adam (`lr=1e-3`, `weight_decay=1e-4`) untuk kedua tahap. Adam menyesuaikan langkah tiap parameter, cocok untuk encoder-decoder yang skala gradiennya berbeda antar lapisan. Nilai `lr` dan `weight_decay` memakai nilai umum, belum disetel (lihat bagian hyperparameter).

## Regularisasi
- `weight_decay=1e-4` pada Adam (L2 biasa, bukan AdamW).
- Bottleneck 32 angka: 400 titik dipampatkan sehingga model tidak bisa menghafal sinyal mentah.
- Epoch terbaik tahap 1 dipilih dari MSE validasi, tahap 2 dari `val_f1_alat`. Keterbatasan: epoch dipilih dan dilaporkan pada validasi yang sama, jadi skor validasi cenderung sedikit optimis.
- Normalisasi z-score dihitung dari data latih saja (dari `src.protokol`). Tidak ada dropout atau BatchNorm.

## Pencarian hyperparameter (tabel)
| Eksperimen | laten | lr | weight_decay | epoch (tahap 1 / 2) | Hasil validasi (`--seed 1`) |
|---|---|---|---|---|---|
| Konfigurasi akhir | 32 | 1e-3 | 1e-4 | 40 / 60 | `val_f1_alat` 0,9094 (kipas 0,9608; pompa 0,8812; lampu 0,8863), `val_acc` 0,8191, `val_macro_f1` 0,6412 |

Hanya satu konfigurasi yang dijalankan. Ukuran laten, `lr`, dan epoch belum dicari, itu rencana berikutnya.

## Ablation (>= 2)
Satu seed (`--seed 1`), data validasi.

| Varian | `val_f1_alat` | kipas | pompa | lampu | Kesimpulan |
|---|---|---|---|---|---|
| Akhir: encoder ikut dilatih, loss klasifikasi + rekonstruksi | 0,9094 | 0,9608 | 0,8812 | 0,8863 | acuan |
| A. Encoder dibekukan (`--varian beku`) | 0,7535 | 0,7861 | 0,7671 | 0,7073 | turun 0,156: encoder yang dibekukan tidak cukup membedakan alat |
| B. Tanpa loss rekonstruksi (`--varian tanpa-rekonstruksi`) | 0,8867 | 0,9428 | 0,8558 | 0,8616 | turun 0,023: rekonstruksi ikut membantu, baru satu seed |
| C. Tanpa koreksi lampu (`--varian tanpa-koreksi-lampu`) | 0,8839 | 0,9836 | 0,8774 | 0,7908 | F1 lampu turun 0,096; kipas dan pompa hampir sama. Label lampu dievaluasi terhadap perintah mentah juga |

## Hasil 3 seed konfigurasi akhir
| seed | `val_f1_alat` | kipas | pompa | lampu | `val_acc` | `val_macro_f1` | MSE rekonstruksi |
|---|---|---|---|---|---|---|---|
| 1 | 0,9094 | 0,9608 | 0,8812 | 0,8863 | 0,8191 | 0,6412 | 0,0164 |
| 2 | 0,9132 | 0,9877 | 0,8673 | 0,8845 | 0,8234 | 0,6440 | 0,0165 |
| 3 | 0,8959 | 0,9515 | 0,8740 | 0,8621 | 0,8064 | 0,5371 | 0,0167 |
| rerata ± sd | 0,9062 ± 0,0091 | 0,9667 ± 0,0188 | 0,8742 ± 0,0070 | 0,8776 ± 0,0135 | 0,8163 ± 0,0089 | 0,6074 ± 0,0610 | 0,0165 ± 0,0002 |

Pembanding non-DL (statistik saja, 3 seed): `val_f1_alat` 0,9288 ± 0,0023. AE belum melampaui pembanding.
Berkas: `results/123450079/metrics_seed{1,2,3}.json`, `f1_alat_seed{1,2,3}.json`, `ablation_*.json`. `data_hash` `253cd7a1402639fef1ec82033dfc8a58`.