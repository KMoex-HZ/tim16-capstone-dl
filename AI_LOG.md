# AI_LOG — Tim 16 — Rogue Volt

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-17 | 123450071 | Gemini | skrip pemotong jendela sinyal 2 detik (`src/protokol/data.py`) & validasi `MANIFEST.json` | menyesuaikan batas indeks kondisi terputus (26–47), membuang 1 detik awal transisi, dan memetakan 8 kelas kombinasi biner (kipas, pompa, lampu) |
| 2026-11-18 | 123450071 | Gemini | kerangka Patch Time-Series Transformer Encoder (`models/123450071/run.py`) | mengatur ukuran *patch* 10 titik (50 ms), dimensi ringan (`d_model=64`, 2 layer) agar tidak *overfit* pada 1.176 jendela latih, serta menyambungkan ke `src.common.evaluate` |
| 2026-11-18 | 123450071 | Gemini | revisi protokol 2 sesi (`bus_mV`, koreksi lampu `lux`, 12 kode) & kepala model multi-keluaran | mengganti input ke 1 kanal `bus_mV` (1.755 jendela latih), membalik label lampu sesuai sensor `lux`, serta mengubah kepala model menjadi 3 softmax kipas + 2 sigmoid pompa/lampu (`val_f1_alat` 0.8902) |
| 2026-11-28 | 123450071 | Gemini | menambahkan dukungan simulasi, cek anti-kebocoran ulangan, dan pengujian otomatis (`src/protokol/data.py`, `tests/test_protokol.py`, `src/protokol/PROTOKOL.md`) | mempertahankan `muat()` default & `data_hash` agar hasil anggota lain tetap cocok, menambah `folder_sesi` serta `periksa_tidak_bocor()`, lalu memverifikasi `pytest -v` (5 passed) |
| 2026-11-29 | 123450071 | Gemini | melengkapi catatan mutu sesi (`data/CATATAN-SESI.md`), mode `--simulasi` Transformer (`models/123450071/run.py`), dan naskah demo | mengisi angka pemeriksaan mutu dari eksekusi skrip di data sesi asli (46 kondisi dibuang, 397 jendela ditolak, median arus kipas & `lux`), serta menambah `--simulasi` dan log ukuran `[1, 400]` / 5 logit tanpa menimpa `metrics.json` asli |
| 2026-11-25 | 123450079 | Claude | pembanding non-DL: fitur statistik + FFT + Random Forest (`src/common/baseline_nondl.py`, #8) | membuang versi pertama (arus + jendela 1 detik) karena tidak sesuai `PROTOKOL.md`, lalu memverifikasi `data_hash` (253cd7a1…) dan `val_f1_alat` 0,8778 sebagai batas bawah di kartu #8 |
| 2026-11-28 | 123450079 | Claude | jalur Autoencoder Conv1D dua tahap dan mode `--simulasi` (`models/123450079/run.py`, #17 #18) | memilih encoder ikut dilatih (fine-tuning) karena akurasi 12 kelas hanya 0,24 saat encoder dibekukan, hasilnya `val_f1_alat` naik dari 0,761 ke 0,909 pada `--seed 1` dan `--simulasi` |
| 2026-11-29 | 123450019 | Claude | Revisi #6: uji `run_all` pada data simulasi, bukti push pertama, cek `src/common` dan starter | Memilih generator simulasi tim, memastikan exit code 0, memindahkan `baseline_nondl` ke `src/pembanding` |
| 2026-11-29 | 123450019 | Claude | Revisi #12: analisis data primer dan spesifikasi kasus, bukti `data_hash`, cek artefak lokal, revisi `catatan.md` | Memverifikasi hash dan metrik, memastikan `bus_mV` dan `arus_mA` sesuai data|
| 2026-11-29 | 123450019 | Claude | Revisi #7: `run_all.py --hanya-tabel`, pemisahan pembanding non-DL, cek commit protokol | Mengonfirmasi email pemilik ke Khairunnisa, memastikan tabel 6/6 LULUS pada main terbaru |
