# Catatan model 123450071 (Transformer Encoder — `trf`)

## Alasan optimizer
Menggunakan **AdamW** (`lr=1e-3`, `weight_decay=1e-2`) dipadukan dengan **CosineAnnealingLR**, karena arsitektur Transformer memiliki *self-attention* yang sensitif terhadap skala gradien awal sehingga membutuhkan pembaruan adaptif per parameter serta *decoupled weight decay* agar lebih stabil dibanding SGD polos.

## Regularisasi
1. **Dropout (`p=0.2`)** pada token proyeksi *patch* + spektrum dan di dalam setiap `TransformerEncoderLayer`.
2. **Weight Decay (`1e-2`)** pada AdamW.
3. **Gradient Clipping (`max_norm=1.0`)** dan pemilihan bobot terbaik berdasarkan `val_f1_alat` pada validasi untuk mencegah *overfitting* pada sinyal `bus_mV`.

## Pencarian hyperparameter & penyempurnaan (tabel)
| Tahap | `patch_size` | `d_model` | `nhead` | `num_layers` | Parameter | Masukan & Keluaran | Hasil Validasi (`--seed 1`) |
|---|---|---|---|---|---|---|---|
| Sprint 1 (`R0`) | 10 | 64 | 4 | 2 | 70.661 | `bus_mV` `[1, 400]` → 5 logit (`3+1+1`) | `val_f1_alat`: `0.8843`, `val_acc`: `0.7340`, `val_macro_f1`: `0.4894` |
| Sprint 2 (`R1`, akhir) | 10 | 64 | 4 | 2 | 71.877 | `bus_mV` + kanal riak AC `[2, 400]` + 1 token 8 fitur spektrum FFT/kurtosis → 5 logit | `val_f1_alat`: `0.8742`, `val_acc`: `0.7213`, `val_macro_f1`: `0.6580`, tertukar `pompa↔lampu` turun `27 → 7` |

## Ablation (≥ 2, dijalankan `--seed 1`)

### 1. Sebelum vs sesudah koreksi lampu (`L0` vs `L1`, utama)
| Varian | Perlakuan Label Lampu | `F1 lampu` | `val_f1_alat` | `val_acc` | `val_macro_f1` |
|---|---|---|---|---|---|
| `L0` | Perintah mentah (terbalik, tanpa `koreksi_lampu`) saat latih, diuji terhadap fisik | `0.3133` | `0.7245` | `0.1021` | `0.0727` |
| `L1` (`R0`) | Keadaan fisik hasil `koreksi_label_lampu` (basis `lux`) | `0.7842` | `0.8843` | `0.7340` | `0.4894` |

**Kesimpulan:** Menghilangkan `koreksi_lampu` (`L0`) membuat `F1 lampu` anjlok dari `0.7842` ke `0.3133` dan akurasi jatuh ke `10.21%`, membuktikan koreksi berbasis `lux` wajib dipertahankan.

### 2. Pompa vs lampu: amplitudo mentah vs bentuk riak & FFT (`R0` vs `R1`, utama)
| Varian | Fitur Masukan | `F1 kipas` | `F1 pompa` | `F1 lampu` | `val_f1_alat` | `val_macro_f1` | Kasus tunggal `pompa→lampu` | Kasus tunggal `lampu→pompa` | Total tertukar |
|---|---|---|---|---|---|---|---|---|---|
| `R0` | `bus_mV` mentah `[1, 400]` | `0.9755` | `0.8933` | `0.7842` | `0.8843` | `0.4894` | `27 / 28` | `0 / 56` | **`27`** |
| `R1` | `bus_mV` + kanal riak AC (`diff`) + 8 fitur FFT/kurtosis (normalisasi latih saja) | `0.9773` | `0.8217` | `0.8235` | `0.8742` | `0.6580` | `4 / 28` | `3 / 56` | **`7`** |

**Kesimpulan:** Penambahan kanal riak AC dan fitur spektrum FFT tanpa membesarkan model (`71.877` vs `70.661` parameter) memangkas salah tebak `pompa↔lampu` tunggal dari `27` kasus menjadi `7` kasus dan menaikkan `val_macro_f1` dari `0.4894` menjadi `0.6580`.

### 3. Kepala multi-keluaran vs 12 kode gabungan (`K0` vs `K1`)
| Varian | Kepala Model | `val_f1_alat` | `val_acc` | `val_macro_f1` | Kasus tunggal tertukar `pompa↔lampu` |
|---|---|---|---|---|---|
| `K0` (`R0`) | 5 logit: 3 softmax kipas + 2 sigmoid (pompa, lampu) | `0.8843` | `0.7340` | `0.4894` | `27` (`27/28` pompa→lampu) |
| `K1` | Softmax 12 kode gabungan | `0.9079` | `0.8319` | `0.7104` | `28` (**`28/28` seluruh pompa saja → lampu saja**) |

**Kesimpulan:** Kepala softmax 12 kode (`K1`) meningkatkan skor agregat, tetapi mengorbankan kelas minoritas `pompa_saja` (`28/28` salah) sehingga kepala 5 logit pada `R1` tetap dipilih untuk menjaga pemisahan per alat.

## Hasil 3 seed konfigurasi akhir (`R1`, `data_hash`: `253cd7a1402639fef1ec82033dfc8a58`, `n_test = 0`)
| Seed | `val_f1_alat` | `F1 kipas` | `F1 pompa` | `F1 lampu` | `val_acc` | `val_macro_f1` | Tertukar `pompa↔lampu` | Durasi (s) |
|---|---|---|---|---|---|---|---|---|
| 1 | `0.8742` | `0.9773` | `0.8217` | `0.8235` | `0.7213` | `0.6580` | `7` (`4/28` + `3/56`) | `18.7` |
| 2 | `0.8676` | `0.9725` | `0.8217` | `0.8085` | `0.7043` | `0.5289` | `8` (`7/28` + `1/56`) | `18.0` |
| 3 | `0.8663` | `0.9791` | `0.8167` | `0.8030` | `0.7277` | `0.6660` | `7` (`1/28` + `6/56`) | `16.9` |
| **Rerata ± std (`ddof=1`)** | **`0.8694 ± 0.0042`** | **`0.9763 ± 0.0034`** | **`0.8200 ± 0.0029`** | **`0.8117 ± 0.0106`** | **`0.7177 ± 0.0121`** | **`0.6176 ± 0.0770`** | **`7.3 ± 0.6`** | **`17.9 ± 0.9`** |

**Batas temuan:** Penambahan fitur riak & FFT pada `bus_mV` berhasil mengurangi tertukar `pompa↔lampu` tunggal hingga ~73%, namun keterbatasan resolusi rel tegangan 5 V membuat beberapa jendela kombinasi tetap memiliki kemiripan pola sehingga `F1 pompa` dan `F1 lampu` berada di kisaran `0.81–0.82`.