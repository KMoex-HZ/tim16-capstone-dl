# Tim 16 · Rogue Volt — Pengenalan Alat Menyala dari Daya Total Satu Titik (NILM Mini)

Repositori Tim 16 (Capstone Deep Learning, Sains Data ITERA).

Mengenali taraf kecepatan kipas (0/128/255) serta status pompa dan lampu dari sinyal tegangan rel 5 V (`bus_mV`, 200 Hz, jendela 2 detik) sebagai titik tunggal NILM.

## Perintah Reproduksi Eksperimen (Sprint 1)

### 1. Instalasi Dependensi

```bash
pip install -r requirements.txt
```

### 2. Persiapan Data

Ekstrak dua arsip sesi meja (`sesi-20261117-153501` dan `sesi-20261117-182740`) ke dalam folder `data/` sesuai daftar dan SHA-256 pada `data/MANIFEST.json`.

Rincian mutu data tersedia di `data/CATATAN-SESI.md`.

### 3. Pengujian Protokol dan Anti-Kebocoran Data

```bash
pytest -v
python -m src.protokol.data
```

Output verifikasi pemisahan ulangan:
- Data latih: 8 ulangan (1.755 jendela).
- Data validasi: 2 ulangan (470 jendela).
- Data uji: 5 ulangan (1.130 jendela).
- Data hash: `253cd7a1402639fef1ec82033dfc8a58`.

### 4. Menjalankan Baseline dan Model

Seluruh eksperimen menggunakan seed 1.

```bash
python -m src.common.baseline --seed 1

python models/123450019/run.py --seed 1
python models/123450035/run.py --seed 1
python models/123450071/run.py --seed 1
python models/123450079/run.py --seed 1
```

Untuk menjalankan Transformer menggunakan data simulasi:

```bash
python models/123450071/run.py --seed 1 --simulasi
```

### 5. Menjalankan Seluruh Eksperimen dan Komparasi

```bash
python run_all.py
```

Untuk menyusun ulang tabel komparasi tanpa menjalankan eksperimen ulang:

```bash
python run_all.py --hanya-tabel
```

Hasil tabel perbandingan tersimpan di `reports/hasil_komparasi.md`, sedangkan metrik setiap model tersimpan di `results/<nim>/metrics.json`.
## Purwarupa Inferensi (Sprint 2)

Jalur terpilih: **CNN 1-D** diekspor ke ONNX (`artefak/cnn_l1.onnx`). Masukan satu jendela `bus_mV` 2 detik (1 x 400), keluaran 5 logit: 3 taraf kipas (softmax) + pompa + lampu (sigmoid).

| | CNN 1-D | Transformer R1 |
|---|---|---|
| Ukuran ONNX | 421,1 KB | 335,2 KB |
| Latensi 1 jendela, CPU (median) | **0,397 ms** | 1,098 ms (termasuk ekstraksi FFT) |
| F1 per alat, seed 1, epoch akhir | 0,8688 | 0,8634 |
| F1 per alat, 3 seed (catatan masing-masing) | ≈ 0,871 (epoch akhir) | 0,8694 ± 0,0042 |

Alasan pemilihan: akurasi setara (selisih F1 di bawah simpangan baku antar seed), latensi sekitar 2,8 kali lebih rendah, pipeline lebih sederhana (hanya sinyal mentah, tanpa FFT), dan ukuran di bawah 0,5 MB. Ukuran dan latensi diukur di CPU laptop (median 200 kali, satu jendela). Selisih keluaran PyTorch dan ONNX sekitar 1e-5.

Contoh inferensi (5 jendela **validasi**, dipilih acak dengan seed tetap, bukan data uji):

| Jendela | Label (kipas/pompa/lampu) | Prediksi | Benar? |
|---|---|---|---|
| val[126] | 0 / nyala / nyala | 255 / nyala / mati | tidak |
| val[144] | 255 / mati / mati | 255 / mati / mati | ya |
| val[239] | 128 / mati / nyala | 128 / nyala / mati | tidak |
| val[297] | 128 / nyala / mati | 128 / nyala / mati | ya |
| val[396] | 128 / nyala / nyala | 128 / nyala / nyala | ya |

Tiga dari lima benar. Dua yang salah menunjukkan keterbatasan yang sudah tercatat: pompa dan lampu mudah tertukar karena jejak tegangannya mirip.

Menjalankan:

```bash
python -m src.inferensi.ekspor_cnn   # latih ulang, ekspor ONNX, ukur
python -m src.inferensi.inferensi    # inferensi ONNX pada jendela validasi
```
