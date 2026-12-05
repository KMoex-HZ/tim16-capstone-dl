# Protokol evaluasi tim — 16 · Rogue Volt

Diisi Penjaga Data & Evaluasi pada Sprint 0/1, digabung ke `main` lewat *pull request* yang
disetujui pembimbing, lalu **dibekukan**. Perubahan setelah itu hanya lewat *pull request*
baru yang disetujui pembimbing.

| Butir | Isi |
|---|---|
| Kasus (dari kartu Kasus tim) | Pengenalan alat menyala dari daya total satu titik (NILM mini) |
| Sumber dataset | Dua sesi rekaman primer Meja 5 Volt Tim 16 (17 Nov 2026: `data/sesi-20261117-153501` & `data/sesi-20261117-182740`, rincian di `data/MANIFEST.json`) |
| Jenis tugas (`TUGAS`) | `klasifikasi` |
| Target / label | Kombinasi taraf kipas (`0`/`128`/`255`, 3 kelas) serta status fisik pompa dan lampu (dikoreksi dari sensor `lux`), dikodekan 0..11 (`kelas_kipas*4 + pompa*2 + lampu`) |
| Ukuran data latih / validasi / uji | 1.755 jendela (8 ulangan) / 470 jendela (2 ulangan) / 1.130 jendela (5 ulangan) |
| Cara split | `split.indeks` seed 2026 per grup `ulangan` (bukan acak per jendela) + verifikasi `periksa_tidak_bocor()` |
| Metrik utama untuk komparasi | Rata-rata F1 per alat (`val_f1_alat`: macro-F1 kipas, F1 pompa, F1 lampu) serta `val_macro_f1` & `val_acc` penilai starter |
| Praproses yang sama untuk semua model | Buang 1 detik pertama tiap kondisi, potong jendela 2 detik bergeser 1 detik (400 titik @ 200 Hz menurut jam ESP32) pada kanal tunggal `[bus_mV]` (tegangan rel 5 V; `arus_mA` kipas tidak dipakai), tolak jendela bercelah > 50 ms & kondisi tidak sesuai `aktuator.csv`, normalisasi Z-score dari `X_train` saja |
| Anggaran komputasi per run | ≤ 20 menit CPU laptop |
| Evaluasi data uji | sekali, oleh Penjaga Data, pada sprint terakhir (`--final`) |
| `data_hash` saat diperbarui | `253cd7a1402639fef1ec82033dfc8a58` |

## Penyimpangan dari Rencana Awal (Temuan Sesi Meja 17 Nov 2026)
1. **Kanal masukan (`bus_mV` sebagai pengganti `kanal = total`):** Pada saat pengambilan data sesi meja 17 Nov 2026 (`sesi-20261117-153501` & `sesi-20261117-182740`), sensor INA219 arus total (`0x44`) belum terpasang sehingga `daya.csv` hanya merekam kanal `kipas` (`INA219 0x40`). Arus kipas (`arus_mA`) sengaja **tidak dipakai** sebagai masukan karena akan membocorkan status kipas secara langsung; sebagai pengganti titik tunggal NILM digunakan **tegangan rel 5 V (`bus_mV`)** yang turun sebanding dengan beban total pada catu bersama.
2. **Label 12 kelas (`kipas 0/128/255`, `pompa`, `lampu`):** Mengikuti `rencana.yaml` aktual sesi meja (180 kondisi = 12 kombinasi × 15 ulangan) dan hasil pemeriksaan mutu (`data/CATATAN-SESI.md`). Perintah lampu yang tercatat terbalik di `label.csv` dikoreksi ke kondisi fisik menggunakan pembacaan sensor `lux`.

## Pemeriksaan Simulasi dan Anti-Kebocoran
- Disediakan pada `tests/test_protokol.py` (`pytest -v`): menguji `muat(folder_sesi=[...])` pada sesi simulasi sintetik serta memverifikasi dengan `periksa_tidak_bocor()` bahwa tidak ada `ulangan` yang muncul di split latih/validasi dan uji sekaligus.

Disetujui pembimbing pada: *(menunggu tinjauan PR revisi protokol)*
## Riwayat perubahan protokol (klarifikasi kartu #7)

| Tanggal | Commit / PR | Penulis tercatat | Perubahan |
|---|---|---|---|
| 4 Nov 2026 | `1a41907` (PR #5) | AnadiaCarana | `rencana/t16-pengenal-alat-daya.yaml` sesuai keterangan kasus: kipas 0/255, pompa, lampu, buzzer (16 kombinasi × 15) |
| 17 Nov 2026 | — (rencana yang dijalankan meja) | — | `rencana.yaml` di `sesi-20261117-153501` dan `sesi-20261117-182740`: kipas 0/128/255, pompa, lampu, **tanpa buzzer**, 180 kondisi. Versi ini tidak pernah di-commit ke repo |
| 18 Nov 2026 | `d23c2c1`, `49e4910` (PR #10) | KMoex-HZ | `MANIFEST.json`, `PROTOKOL.md`, pemotong jendela `data.py`, `CATATAN-SESI.md` |
| 18 Nov 2026 | `4fb054c` (PR #12) | KMoex-HZ | masukan 1 kanal `bus_mV`, label lampu dibalik sesuai sensor `lux`, 12 kode (kipas 3 kelas + pompa + lampu), kepala multi-keluaran; dibantu Gemini (tercatat di `AI_LOG.md`) |
| 28 Nov 2026 | `28cb856` (PR #18), `5473e80` | KMoex-HZ | uji simulasi, cek anti-kebocoran ulangan, catatan mutu sesi dan pengecualian kondisi, konfirmasi `data_hash` |
| 29 Nov 2026 | PR integrasi #7 | Anadia Carana | pembanding non-DL dipisah ke `results/baseline_nondl`; `run_all.py --hanya-tabel` dengan F1 per alat dan periksa artefak |

**Kontribusi perubahan 18 Nov.** Data meja 17 Nov tidak memuat kanal `total` (INA219 0x44 belum terpasang; `daya.csv` hanya `kanal = kipas`) dan tidak memuat label buzzer, sedangkan kipas direkam 3 taraf. Perubahan `4fb054c` menyesuaikan protokol dengan data yang benar-benar terekam: `bus_mV` (tegangan rel bersama) dipakai sebagai proksi beban total karena berubah untuk ketiga alat, sementara `arus_mA` kanal kipas tidak dipakai (hanya memuat informasi kipas). Label lampu dibalik karena perintah relay lampu terbalik terhadap `lux` BH1750 (diuji `test_deteksi_lampu_terbalik_dan_lux_basi`). Rincian bukti: `models/123450019/catatan.md`.

**Identitas penulis.** Seluruh commit protokol 18–28 Nov tercatat dengan nama `KMoex-HZ` / `Khairunnisa Maharani` dan email pribadi, bukan email mahasiswa, sehingga tidak terpetakan ke anggota terdaftar. Commit tersebut bukan dari akun tak dikenal, melainkan akun Khairunnisa Maharani (123450071), pemilik repo; dikonfirmasi 29 Nov 2026 dan dipetakan lewat `.mailmap`.

**Persetujuan.** Revisi rencana (kipas 3 taraf, tanpa buzzer) dan adaptasi masukan `bus_mV`

---

## Protokol Sprint 2 (Dibekukan — Status L1)

Berdasarkan tinjauan pembimbing Sprint 1 (*Status tim: L1*), protokol Sprint 1 **dibekukan apa adanya** untuk seluruh eksperimen Sprint 2 (ablation, penyetelan, 3 seed, dan purwarupa B-min) tanpa pengambilan data ulang:

| Butir Sprint 2 | Ketentuan Dibekukan | Perubahan dari Sprint 1 |
|---|---|---|
| Dataset | `sesi-20261117-153501` & `sesi-20261117-182740` (`data/MANIFEST.json`) | **Tetap** (tidak ada pengambilan data ulang) |
| Masukan model (`X`) | Tegangan rel `bus_mV` `[1, 400]` @ 200 Hz, jendela 2 s langkah 1 s, 1 s awal dibuang (`arus_mA` kipas **dilarang** dipakai sebagai `X`) | **Tetap** |
| Target & koreksi label | 12 kode (`kipas 0/128/255`, `pompa`, `lampu` fisik); `koreksi_label_lampu` berbasis `lux` **wajib dipertahankan** | **Tetap** |
| Normalisasi | Z-score per kanal dihitung hanya dari `X_train` | **Tetap** |
| Pemisahan (`ulangan`) | Latih `[1, 4, 5, 6, 7, 8, 13, 15]` (1.755 jendela) · Validasi `[11, 14]` (470 jendela) · **Uji `[2, 3, 9, 10, 12]` (1.130 jendela, tetap tertutup sampai `--final`)** | **Tetap** (`periksa_tidak_bocor()` aktif) |
| `data_hash` resmi | `253cd7a1402639fef1ec82033dfc8a58` (seragam untuk seluruh anggota & pembanding) | **Tetap** |
| Cuplikan inferensi | 4 cuplikan dari split **validasi** (`reports/cuplikan_validasi.npz` & `.md`): kipas saja, pompa saja, lampu saja, kombinasi | **Baru** (untuk uji purwarupa `#26` tanpa menyentuh data uji) |

- **Aturan ablation Sprint 2:** Jika ada jalur yang menguji perubahan fitur/panjang jendela dari `bus_mV`, perubahannya wajib dicatat pada protokol/catatan jalur terkait dan tetap memakai pembagian `ulangan` yang sama tanpa menyentuh data uji (`--final` tetap `n_test = 0`).