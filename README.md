# Tim 16 · Rogue Volt — Pengenalan Alat Menyala dari Daya Total Satu Titik (NILM Mini)

Repositori Tim 16 (Capstone Deep Learning, Sains Data ITERA): Pilar Mesin dan Energi.

Mengenali taraf kecepatan kipas (0/128/255) serta status pompa dan lampu dari sinyal tegangan rel 5 V (`bus_mV`, 200 Hz, jendela 2 detik) sebagai titik tunggal NILM.

## Ringkasan

Idenya sederhana: daripada memasang sensor di setiap alat, kami mencoba menebak alat mana yang menyala hanya dari satu sinyal, yaitu tegangan rel 5 V di Meja 5 Volt Ruang Cerdas.

Pertanyaan yang ingin kami jawab:
1. Seberapa baik kipas, pompa, dan lampu bisa dikenali dari satu sinyal tegangan ini?
2. Dari empat jalur deep learning (CNN, RNN, Transformer, Autoencoder), mana yang paling bagus? Apakah lebih bagus dari model non-DL?
3. Model mana yang paling cocok dijadikan purwarupa (kecil, cepat, dan sederhana)?

Jawaban singkatnya: model non-DL (Random Forest) justru paling tinggi, dengan F1 per alat 0,9288. Di antara jalur DL, Autoencoder yang terbaik (0,9062). Untuk purwarupa kami memilih CNN 1D karena paling cepat dan paling sederhana.

## Data

- **Sumber:** rekaman meja tanggal 17 Nov 2026, terdiri dari dua bagian sesi, yaitu `sesi-20261117-153501` dan `sesi-20261117-182740`.
- **Rancangan:** 12 kombinasi alat (kipas 0/128/255 × pompa nyala/mati × lampu nyala/mati), masing-masing diulang 15 kali, jadi ada 180 kondisi. Tiap kondisi direkam selama 30 detik.
- **Label:** diambil dari perintah skrip. Label lampu dibalik sesuai sensor cahaya (`lux`), karena perintah lampu tercatat terbalik.
- **Data yang dibuang:** 46 kondisi, karena alat tidak menyala sesuai perintah, dan 397 jendela, karena ada data yang putus lebih dari 50 ms.
- **Pembagian data:** dipisah per ulangan (bukan per jendela), supaya tidak bocor.
  - Latih: 8 ulangan (1.755 jendela)
  - Validasi: 2 ulangan (470 jendela)
  - Uji: 5 ulangan (1.130 jendela), belum dibuka
- **`data_hash`:** `253cd7a1402639fef1ec82033dfc8a58`, sama untuk semua anggota.

Ada beberapa hal yang berbeda dari rencana awal (`rencana/t16-pengenal-alat-daya.yaml`):
- Sensor arus total (INA219 0x44) belum terpasang saat perekaman, jadi kami memakai tegangan rel (`bus_mV`).
- Buzzer tidak dijalankan, jadi jumlah kondisinya 180, bukan 240.

Detail pemeriksaan data ada di `data/CATATAN-SESI.md`. Aturan evaluasi yang dibekukan ada di `src/protokol/PROTOKOL.md`.

## Hasil Komparasi (3 seed)

Semua model diuji dengan data, pembagian, dan metrik yang sama. Metrik utamanya adalah **F1 per alat**, yaitu rata-rata F1 kipas, pompa, dan lampu. Angka di tabel adalah rerata ± simpangan baku dari seed 1, 2, dan 3 pada data validasi (470 jendela).

| Model | NIM | F1 per alat | F1 kipas | F1 pompa | F1 lampu | val_acc | Waktu/run |
|---|---|---|---|---|---|---|---|
| Random Forest (non-DL) | 123450079 | **0,9288 ± 0,0023** | 0,9945 | 0,9068 | 0,8852 | **0,8645** | 0,6 s |
| Autoencoder | 123450079 | 0,9062 ± 0,0091 | 0,9667 | 0,8742 | 0,8776 | 0,8163 | 91,9 s |
| CNN 1D | 123450019 | 0,8889 ± 0,0043 | 0,9877 | 0,8553 | 0,8237 | 0,7809 | 53,8 s |
| Transformer | 123450071 | 0,8694 ± 0,0042 | 0,9763 | 0,8200 | 0,8117 | 0,7177 | 19,7 s |
| RNN / GRU | 123450035 | 0,8602 ± 0,0240 | 0,9409 | 0,8382 | 0,8016 | 0,7376 | 297,5 s |
| MLP baseline (1 seed) | — | 0,7508 | 0,7414 | 0,7710 | 0,7400 | 0,2234 | 0,1 s |

Yang kami temukan:
- **Kipas** paling mudah dikenali, karena tiap taraf kipas membuat tegangan turun cukup jauh.
- **Pompa dan lampu** paling sering tertukar, karena perubahan tegangan dari keduanya sangat mirip.

Tabel lengkap (dibuat otomatis oleh `run_all.py`) ada di `reports/hasil_komparasi.md`. Pembahasannya ada di `reports/tim.md`.

## Cara Menjalankan Ulang

### 1. Instalasi Dependensi

```bash
git clone https://github.com/KMoex-HZ/tim16-capstone-dl.git
cd tim16-capstone-dl
python -m venv .venv
source .venv/bin/activate        # Windows (Git Bash): source .venv/Scripts/activate
pip install -r requirements.txt
```

### 2. Persiapan Data

Ekstrak dua arsip sesi meja (`sesi-20261117-153501` dan `sesi-20261117-182740`) ke dalam folder `data/` sesuai daftar dan SHA-256 pada `data/MANIFEST.json`. Arsipnya bisa diambil dari Kartu Data meja di Papan Tim Workbench. Data mentah tidak di-commit ke GitHub.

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

Contoh menjalankan satu per satu dengan seed 1:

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

Perintah ini menjalankan semua model dengan 3 seed, lalu membuat tabel komparasi. Perkiraan waktunya sekitar 20–25 menit di CPU laptop.

```bash
python run_all.py --seeds 1 2 3
```

Untuk menyusun ulang tabel komparasi tanpa menjalankan eksperimen ulang:

```bash
python run_all.py --seeds 1 2 3 --hanya-tabel
```

Hasil tabel perbandingan tersimpan di `reports/hasil_komparasi.md`, sedangkan metrik setiap model tersimpan di `results/<nim>/metrics.json`.

Uji dari klon bersih terakhir: 9 Des 2026, laptop Windows (Git Bash/MSYS2), Python 3.10.11. `pytest` 7 lulus dan `run_all.py --seeds 1 2 3` selesai dalam 20 menit 57 detik, tanpa langkah manual selain menyalin data. Semua `data_hash` = `253cd7a1…`. CNN menghasilkan angka yang sama persis, sedangkan RNN, Transformer, dan Autoencoder sedikit berbeda (F1 per alat 0,8461, 0,8790, dan 0,9024), tetapi urutan model tidak berubah.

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

## Batas Berlaku

- Semua angka masih dari **data validasi**. Data uji belum dibuka.
- Data diambil dari satu meja dan satu hari (17 Nov 2026), jadi hasilnya belum tentu sama di alat atau hari lain.
- Model hanya mengenali kipas, pompa, dan lampu. Buzzer tidak termasuk.
- Menjalankan ulang dengan seed yang sama di laptop lain bisa memberi angka yang sedikit berbeda. Yang jadi acuan adalah file di `results/` yang sudah di-commit.

## Anggota

| Nama | NIM | Jalur | Peran |
|---|---|---|---|
| Khairunnisa Maharani | 123450071 | Transformer | Koordinator, Penjaga Data & Protokol |
| Anadia Carana | 123450019 | CNN 1D | Integrator |
| Fabiolla Charissa Putri | 123450035 | RNN / GRU | Reproduksi & Purwarupa |
| Hafsa Fazila Arradhi | 123450079 | Autoencoder | Analis, pembanding non-DL |

Dokumen lain:
- Laporan tim: `reports/tim.md`
- Catatan pemakaian AI: `AI_LOG.md`
- Laporan per anggota: `reports/individu/`
- Kode dan catatan tiap jalur: `models/<nim>/`