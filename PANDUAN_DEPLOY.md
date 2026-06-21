# Panduan Lengkap: Deploy Aplikasi K-Means Clustering ke PythonAnywhere

Panduan ini menjelaskan langkah demi langkah untuk men-deploy aplikasi Flask K-Means Clustering ke **PythonAnywhere**, mulai dari persiapan lokal hingga aplikasi live dan bisa diakses publik.

---

## 1. Struktur Proyek

Pastikan struktur folder Anda seperti berikut sebelum di-upload:

```
kmeans-app/
├── app.py                  # Logika utama Flask (routes, preprocessing, KMeans)
├── requirements.txt        # Daftar dependencies Python
├── templates/
│   ├── index.html           # Halaman utama (upload CSV)
│   ├── configure.html       # Halaman pilih kolom & parameter clustering
│   └── result.html          # Halaman hasil clustering
└── static/
    ├── uploads/              # Folder sementara file CSV yang diunggah
    └── results/              # Folder hasil clustering (.csv) untuk diunduh
```

> **Penting:** Folder `static/uploads` dan `static/results` harus tetap ada (boleh kosong) karena aplikasi menulis file ke sana saat runtime.

---

## 2. Cara Kerja Aplikasi (Ringkasan Alur)

1. **Halaman utama (`/`)** — pengguna mengunggah **satu atau beberapa file `.csv` sekaligus** (mis. data tahun 2024 dan 2025 secara bersamaan).
2. **`/preview` (POST)** — server membaca seluruh file yang diunggah, **menggabungkannya dengan `pd.concat` (ditumpuk berdasarkan baris)**, mendeteksi kolom numerik (termasuk kolom yang memuat simbol `-`, `–`, `NA` sebagai data kosong), lalu menampilkan halaman konfigurasi. Jika lebih dari satu file diunggah, halaman ini juga menampilkan rincian jumlah baris per file dan peringatan apabila struktur kolom antar file tidak identik.
3. **Halaman konfigurasi (`configure.html`)** — pengguna memilih kolom numerik mana yang ingin di-cluster, jumlah klaster (k), strategi penanganan missing value, dan opsi log transform.
4. **`/process` (POST)** — server menjalankan:
   - Penanganan missing value (drop / mean / median)
   - (Opsional) Log transformation `np.log1p()` untuk data yang skewed/outlier ekstrem
   - **StandardScaler** untuk standarisasi
   - **KMeans** (scikit-learn) untuk clustering
   - Perhitungan **Silhouette Score** untuk evaluasi kualitas klaster
   - Pembuatan visualisasi (scatter plot, bar chart jumlah anggota, grafik elbow method) yang dirender sebagai gambar base64 langsung ke HTML (tanpa perlu menyimpan file gambar ke disk)
5. **Halaman hasil (`result.html`)** — menampilkan tabel data + kolom `Cluster`, ringkasan statistik per klaster, visualisasi, dan tombol unduh CSV.

---

## 3. Persiapan Akun PythonAnywhere

1. Buka [www.pythonanywhere.com](https://www.pythonanywhere.com) dan buat akun (paket **Free/Beginner** cukup untuk aplikasi ini).
2. Setelah login, Anda akan masuk ke **Dashboard**.

---

## 4. Upload Kode ke PythonAnywhere

Ada dua cara — pilih salah satu:

### Opsi A — Upload via Zip (paling mudah untuk pemula)

1. Di komputer lokal, kompres seluruh folder `kmeans-app` menjadi `kmeans-app.zip`.
2. Di Dashboard PythonAnywhere, buka tab **Files**.
3. Upload file `kmeans-app.zip` ke direktori home Anda (`/home/<username>/`).
4. Buka tab **Consoles** → **Bash**, lalu jalankan:
   ```bash
   cd ~
   unzip kmeans-app.zip -d kmeans-app
   cd kmeans-app
   ls
   ```

### Opsi B — Upload via Git (jika kode sudah ada di GitHub)

```bash
cd ~
git clone https://github.com/username-anda/kmeans-app.git
cd kmeans-app
```

---

## 5. Membuat Virtual Environment & Install Dependencies

Di tab **Bash Console** PythonAnywhere:

```bash
cd ~/kmeans-app
mkvirtualenv --python=/usr/bin/python3.10 kmeans-venv
pip install -r requirements.txt
```

> Catatan: perintah `mkvirtualenv` tersedia otomatis di PythonAnywhere. Setelah dijalankan, virtual environment akan langsung aktif (ditandai `(kmeans-venv)` di awal baris prompt).

Jika ingin mengaktifkan kembali venv di sesi berikutnya:

```bash
workon kmeans-venv
```

---

## 6. Konfigurasi Web App di PythonAnywhere

1. Buka tab **Web** di Dashboard.
2. Klik **Add a new web app**.
3. Pilih domain gratis (`<username>.pythonanywhere.com`).
4. Pada pilihan framework, klik **Manual configuration** (BUKAN "Flask" otomatis, karena kita sudah punya `app.py` sendiri).
5. Pilih versi Python yang sama dengan virtual environment Anda (mis. Python 3.10).

### 6.1 Set Virtualenv

Di halaman konfigurasi Web App, scroll ke bagian **Virtualenv**, isi path:

```
/home/<username>/.virtualenvs/kmeans-venv
```

### 6.2 Set Source Code & Working Directory

Pada bagian **Code**:
- **Source code**: `/home/<username>/kmeans-app`
- **Working directory**: `/home/<username>/kmeans-app`

### 6.3 Edit File WSGI

Klik link file WSGI (biasanya bernama `/var/www/<username>_pythonanywhere_com_wsgi.py`), **hapus semua isi default**, lalu ganti dengan:

```python
import sys
import os

# Ganti '<username>' dengan username PythonAnywhere Anda
project_home = '/home/<username>/kmeans-app'
if project_home not in sys.path:
    sys.path.insert(0, project_home)

from app import app as application
```

Simpan file tersebut.

---

## 7. Reload Aplikasi

Kembali ke tab **Web**, klik tombol hijau besar **Reload <username>.pythonanywhere.com**.

Setelah selesai, buka:

```
https://<username>.pythonanywhere.com
```

Aplikasi Anda sudah live! 🎉

---

## 8. Hal Penting Sebelum Production

| Item | Tindakan |
|---|---|
| **Secret Key** | Di `app.py`, ganti `app.secret_key = "ganti-dengan-secret-key-anda-sendiri"` dengan string acak yang kuat. Contoh generate: `python3 -c "import secrets; print(secrets.token_hex(32))"` |
| **Debug Mode** | Pastikan `debug=True` pada `app.run()` TIDAK pernah aktif di production (baris ini memang hanya jalan saat development lokal, bukan saat dipanggil via WSGI, tetapi tetap periksa) |
| **Batas Upload** | Default 16 MB (`MAX_CONTENT_LENGTH`). Sesuaikan jika perlu di `app.py`. |
| **File sampah** | Aplikasi otomatis menghapus file upload sementara setelah diproses. File hasil clustering (`static/results/`) tidak otomatis terhapus — pertimbangkan cron job pembersihan berkala jika trafik tinggi. |
| **Error Log** | Jika aplikasi error setelah reload, cek **Error log** di tab Web PythonAnywhere — biasanya penyebabnya adalah dependency belum terinstal atau path virtualenv salah. |

---

## 9. Troubleshooting Umum

**❌ "ImportError: No module named flask"**
→ Virtualenv belum diset dengan benar di tab Web, atau `pip install -r requirements.txt` belum dijalankan di venv yang benar.

**❌ Halaman blank / Internal Server Error**
→ Cek **Error log** di tab Web. Biasanya tertulis traceback Python lengkap di sana.

**❌ Grafik tidak muncul**
→ Pastikan `matplotlib.use("Agg")` dipanggil **sebelum** `import matplotlib.pyplot as plt` (sudah diatur di `app.py`). Backend "Agg" wajib di server tanpa GUI.

**❌ Upload CSV gagal / error encoding**
→ Aplikasi sudah mencoba beberapa kombinasi encoding (`utf-8`, `latin1`) dan delimiter (`,` dan `;`) secara otomatis untuk setiap file. Jika dataset Anda memakai format lain, edit fungsi `baca_csv_fleksibel()` di `app.py`.

**❌ Mengunggah beberapa file tapi hasil gabungan janggal / ada kolom NaN tak terduga**
→ Ini biasanya terjadi karena struktur kolom antar file tidak identik (nama kolom beda penulisan, kolom hilang di salah satu file, dsb). Aplikasi akan menampilkan peringatan kuning di halaman konfigurasi jika ini terdeteksi — periksa tabel "Rincian File yang Digabung" untuk melihat jumlah kolom tiap file, lalu samakan nama kolom di file sumber sebelum diunggah ulang.

**❌ "413 Request Entity Too Large"**
→ File CSV melebihi batas 16 MB. Perbesar `MAX_CONTENT_LENGTH` di `app.py` jika diperlukan (perhatikan limit Free Plan PythonAnywhere).

---

## 10. Menjalankan Secara Lokal (Sebelum Deploy)

Untuk testing di komputer sendiri sebelum upload ke PythonAnywhere:

```bash
cd kmeans-app
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python3 app.py
```

Buka browser ke `http://127.0.0.1:5000`.

---

## 11. Ringkasan Teknologi yang Digunakan

| Komponen | Library/Tools |
|---|---|
| Backend Framework | Flask |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-Learn (`KMeans`, `StandardScaler`, `silhouette_score`) |
| Visualisasi | Matplotlib, Seaborn (dirender sebagai gambar base64, tanpa file fisik) |
| Frontend | Bootstrap 5 + Bootstrap Icons (CDN) |
| Deployment | PythonAnywhere (WSGI) |

---

Selamat! Aplikasi Data Science K-Means Clustering Anda siap digunakan dan di-deploy. 🚀
