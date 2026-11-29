# Catatan Gladi dan Persiapan Slot Meja - Tim 16

## 1. Kendala meja.py
- meja.py tidak ada di repositori tim (sudah dicari di repo, tidak ditemukan).
- Sebagai pengganti, alur pemuatan data diuji dengan sesi simulasi sintetik lewat tests/test_protokol.py dan opsi --simulasi pada run.py jalur Transformer (123450071) dan Autoencoder (123450079).

## 2. Hitungan rencana
- Rencana awal (4 faktor): 16 kombinasi x 15 ulangan = 240 kondisi. Durasi 240 x 32 detik = 7.680 detik (2 jam 8 menit).
- Aktual di meja (3 faktor, tanpa buzzer): 12 kombinasi x 15 ulangan = 180 kondisi. Durasi 180 x 32 detik = 5.760 detik (1 jam 36 menit).

## 3. Bukti uji simulasi
- tests/test_protokol.py dijalankan dengan pytest: 5 passed dalam 4,53 detik (log: catatan/bukti_pytest.txt).
- Cakupan: pemuatan sesi simulasi dan anti-kebocoran ulangan, deteksi lampu terbalik, kode label dan F1 per alat, serta validitas data primer meja.

## 4. Kesiapan bahan dan tindak lanjut
- Data meja diambil 17 Nov 2026 dalam dua sesi (sesi-20261117-153501 dan sesi-20261117-182740), hash cocok dengan data/MANIFEST.json.
- Hanya sensor INA219 kanal kipas yang terpasang saat sesi (lihat data/CATATAN-SESI.md).
- Tindak lanjut: mohon konfirmasi pengelola apakah meja.py masih diperlukan oleh tim.
