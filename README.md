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