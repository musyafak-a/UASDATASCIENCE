"""
=========================================================================
 APLIKASI WEB DATA SCIENCE - K-MEANS CLUSTERING
 Framework : Flask
 Tujuan    : Upload dataset CSV (1 atau beberapa file sekaligus) ->
             Gabungkan -> Preprocessing -> Scaling -> K-Means
 Deploy    : PythonAnywhere
 Alur      : 1) Upload satu atau beberapa file CSV (digabung dengan
                pd.concat, ditumpuk berdasarkan baris)
             2) Lihat pratinjau data gabungan & pilih kolom numerik
                + jumlah klaster (k) -> Proses
             3) Tampilkan hasil tabel + visualisasi
=========================================================================
"""

import os
import io
import base64
import uuid

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # WAJIB: backend non-GUI agar aman dijalankan di server (tanpa display)
import matplotlib.pyplot as plt
import seaborn as sns

from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, send_from_directory
)
from werkzeug.utils import secure_filename

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# -------------------------------------------------------------------------
# KONFIGURASI APLIKASI
# -------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = "ganti-dengan-secret-key-anda-sendiri"  # WAJIB diganti saat deploy ke production

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "static", "results")
ALLOWED_EXTENSIONS = {"csv"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # batas upload 16 MB

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULT_FOLDER"] = RESULT_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

sns.set_theme(style="whitegrid")

# Simbol umum yang dipakai dataset instansi (mis. BPS) untuk menandai nilai kosong
SIMBOL_KOSONG = ["-", "–", "—", "NA", "N/A", "n/a", "na", "", " ", "null", "NULL"]


# -------------------------------------------------------------------------
# FUNGSI BANTUAN (HELPERS)
# -------------------------------------------------------------------------
def allowed_file(filename):
    """Memastikan file yang diunggah berekstensi .csv"""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def baca_csv_fleksibel(filepath):
    """Mencoba membaca CSV dengan beberapa kemungkinan encoding & delimiter."""
    percobaan = [
        dict(encoding="utf-8"),
        dict(encoding="latin1"),
        dict(encoding="utf-8", sep=";"),
        dict(encoding="latin1", sep=";"),
    ]
    last_err = None
    for opt in percobaan:
        try:
            df = pd.read_csv(filepath, **opt)
            if df.shape[1] > 1:  # delimiter kemungkinan benar jika kolom > 1
                return df
        except Exception as e:
            last_err = e
    if last_err:
        return pd.read_csv(filepath)
    raise last_err


def gabung_multi_csv(filepaths_dengan_nama):
    """
    Membaca beberapa file CSV lalu menggabungkannya menjadi satu DataFrame
    dengan ditumpuk berdasarkan baris (pd.concat), mirip pola pada notebook
    referensi (mis. menggabungkan data tahun 2024 & 2025).

    Parameter:
      filepaths_dengan_nama: list of tuple (filepath, nama_file_asli)

    Mengembalikan:
      df_gabungan      : DataFrame hasil concat seluruh file
      info_per_file     : list of dict berisi info tiap file (nama, jumlah baris, kolom)
      kolom_tidak_sama  : True jika ada file dengan kolom yang berbeda dari file lain
    """
    daftar_df = []
    info_per_file = []
    semua_kolom_set = []

    for filepath, nama_asli in filepaths_dengan_nama:
        df = baca_csv_fleksibel(filepath)
        df["__sumber_file__"] = nama_asli  # jejak asal baris, berguna untuk audit/debug
        daftar_df.append(df)
        info_per_file.append({
            "nama_file": nama_asli,
            "jumlah_baris": len(df),
            "jumlah_kolom": len(df.columns) - 1,  # tidak hitung kolom penanda sumber
            "kolom": [c for c in df.columns if c != "__sumber_file__"],
        })
        semua_kolom_set.append(set(c for c in df.columns if c != "__sumber_file__"))

    # Deteksi apakah seluruh file memiliki struktur kolom yang identik
    kolom_tidak_sama = len(set(frozenset(s) for s in semua_kolom_set)) > 1

    df_gabungan = pd.concat(daftar_df, ignore_index=True, sort=False)
    return df_gabungan, info_per_file, kolom_tidak_sama


def bersihkan_simbol_kosong(df):
    """
    Mengganti simbol umum penanda data kosong (mis. '-', '–', 'NA') menjadi NaN,
    dan membersihkan pemisah ribuan koma (mis. "1,234" -> "1234") agar dapat
    dikonversi ke tipe numerik.
    """
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.strip()
            )
            df[col] = df[col].replace(SIMBOL_KOSONG, np.nan)
    return df


def deteksi_kolom_numerik(df):
    """
    Mendeteksi kolom mana saja yang SEBENARNYA numerik meski tipe datanya
    masih object (string), dengan mencoba konversi pd.to_numeric.
    Mengembalikan dataframe yang sudah dikonversi & daftar nama kolom numerik.
    """
    df = bersihkan_simbol_kosong(df)
    kandidat_numerik = []

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            kandidat_numerik.append(col)
            continue
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() >= 0.5 * len(df[col]):
            df[col] = converted
            kandidat_numerik.append(col)

    return df, kandidat_numerik


def fig_to_base64(fig):
    """Mengonversi objek figure Matplotlib menjadi string base64 (PNG) agar bisa dirender di HTML."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode("utf-8")
    return f"data:image/png;base64,{img_base64}"


def buat_grafik_evaluasi_k(scaled_data, k_max=10):
    """Membuat grafik Elbow Method (Inertia) & Silhouette Score untuk membantu menentukan k optimal."""
    batas_atas = min(k_max, len(scaled_data) - 1, 10)
    if batas_atas < 3:
        return None

    k_range = range(2, batas_atas + 1)
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
        labels = km.fit_predict(scaled_data)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(scaled_data, labels))

    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.set_xlabel("Jumlah Klaster (k)")
    ax1.set_ylabel("Inertia (SSE)", color="tab:blue")
    ax1.plot(list(k_range), inertias, marker="o", color="tab:blue", linestyle="--")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.set_ylabel("Silhouette Score", color="tab:red")
    ax2.plot(list(k_range), silhouettes, marker="s", color="tab:red", linestyle=":")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    plt.title("Evaluasi Penentuan Jumlah Klaster (k) Optimal")
    fig.tight_layout()
    return fig_to_base64(fig)


def buat_grafik_sebaran(df, numeric_cols, cluster_col="Cluster"):
    """Scatter plot 2 kolom numerik pertama, diwarnai berdasarkan klaster."""
    fig, ax = plt.subplots(figsize=(8, 6))
    palette = sns.color_palette("viridis", n_colors=df[cluster_col].nunique())

    sns.scatterplot(
        data=df, x=numeric_cols[0], y=numeric_cols[1],
        hue=cluster_col, palette=palette, s=80, alpha=0.8, ax=ax,
    )
    ax.set_title(f"Sebaran Data: {numeric_cols[0]} vs {numeric_cols[1]} per Klaster")
    ax.legend(title="Klaster")
    fig.tight_layout()
    return fig_to_base64(fig)


def buat_grafik_jumlah_anggota(df, cluster_col="Cluster"):
    """Bar chart jumlah anggota tiap klaster."""
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[cluster_col].value_counts().sort_index()
    sns.barplot(
        x=counts.index.astype(str), y=counts.values,
        hue=counts.index.astype(str), palette="viridis", legend=False, ax=ax,
    )
    ax.set_xlabel("Klaster")
    ax.set_ylabel("Jumlah Anggota")
    ax.set_title("Jumlah Anggota per Klaster")
    fig.tight_layout()
    return fig_to_base64(fig)


# -------------------------------------------------------------------------
# ROUTES
# -------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    """Halaman utama: form upload CSV."""
    return render_template("index.html")


@app.route("/preview", methods=["POST"])
def preview():
    """
    TAHAP 1: Menerima satu atau beberapa file CSV sekaligus, menggabungkannya
    (ditumpuk berdasarkan baris / pd.concat), mendeteksi kolom numerik,
    lalu menampilkan halaman konfigurasi (pilih kolom + jumlah klaster)
    sebelum clustering benar-benar dijalankan.
    """
    files = request.files.getlist("dataset")
    files = [f for f in files if f and f.filename]  # buang slot kosong

    if not files:
        flash("Silakan pilih minimal satu file CSV terlebih dahulu.", "danger")
        return redirect(url_for("index"))

    for f in files:
        if not allowed_file(f.filename):
            flash(
                f"File '{f.filename}' bukan format .csv. Harap unggah file berformat .csv saja.",
                "danger",
            )
            return redirect(url_for("index"))

    # ---------- SIMPAN SETIAP FILE YANG DIUNGGAH SECARA SEMENTARA ----------
    saved_filepaths = []
    filepaths_dengan_nama = []
    try:
        for f in files:
            nama_asli = secure_filename(f.filename)
            unique_name = f"{uuid.uuid4().hex}_{nama_asli}"
            fp = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
            f.save(fp)
            saved_filepaths.append(fp)
            filepaths_dengan_nama.append((fp, f.filename))

        # ---------- GABUNGKAN SEMUA FILE (CONCAT BERDASARKAN BARIS) ----------
        df_raw, info_per_file, kolom_tidak_sama = gabung_multi_csv(filepaths_dengan_nama)

        if df_raw.drop(columns=["__sumber_file__"], errors="ignore").empty:
            flash("Dataset kosong, tidak dapat diproses.", "danger")
            return redirect(url_for("index"))

        df_converted, kolom_numerik = deteksi_kolom_numerik(df_raw)

        if len(kolom_numerik) < 2:
            flash(
                "Dataset gabungan harus memiliki minimal 2 kolom numerik untuk dapat dilakukan "
                "clustering. Periksa kembali isi file CSV Anda.",
                "danger",
            )
            return redirect(url_for("index"))

        kolom_non_numerik = [c for c in df_raw.columns if c not in kolom_numerik and c != "__sumber_file__"]

        missing_info = {
            col: int(df_converted[col].isna().sum()) for col in kolom_numerik
        }

        kolom_tampil = [c for c in df_raw.columns if c != "__sumber_file__"]
        preview_html = df_raw[kolom_tampil].head(8).to_html(
            classes="table table-striped table-bordered table-sm",
            index=False, border=0,
        )

        # ---------- SIMPAN HASIL GABUNGAN SEBAGAI SATU FILE CSV UTUH ----------
        # Tahap /process selanjutnya cukup membaca SATU file gabungan ini,
        # sehingga logikanya tetap sederhana terlepas dari berapa file diunggah.
        gabungan_filename = f"{uuid.uuid4().hex}_gabungan.csv"
        gabungan_filepath = os.path.join(app.config["UPLOAD_FOLDER"], gabungan_filename)
        df_raw.drop(columns=["__sumber_file__"], errors="ignore").to_csv(gabungan_filepath, index=False)

        return render_template(
            "configure.html",
            preview_html=preview_html,
            kolom_numerik=kolom_numerik,
            kolom_non_numerik=kolom_non_numerik,
            missing_info=missing_info,
            total_baris=len(df_raw),
            total_kolom=len(kolom_tampil),
            uploaded_filename=gabungan_filename,
            original_filename=(files[0].filename if len(files) == 1 else f"{len(files)} file digabung"),
            info_per_file=info_per_file,
            jumlah_file=len(files),
            kolom_tidak_sama=kolom_tidak_sama,
        )

    except Exception as e:
        flash(f"Gagal membaca file CSV: {str(e)}", "danger")
        return redirect(url_for("index"))
    finally:
        # File asli per-upload sudah tidak diperlukan lagi setelah digabung
        for fp in saved_filepaths:
            if os.path.exists(fp):
                os.remove(fp)


@app.route("/process", methods=["POST"])
def process():
    """
    TAHAP 2: Menjalankan preprocessing, scaling, dan KMeans clustering
    berdasarkan kolom yang dipilih pengguna pada halaman konfigurasi.
    """
    uploaded_filename = request.form.get("uploaded_filename")
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], secure_filename(uploaded_filename or ""))

    if not uploaded_filename or not os.path.exists(filepath):
        flash("Sesi unggahan tidak ditemukan atau sudah kedaluwarsa. Silakan unggah ulang file Anda.", "danger")
        return redirect(url_for("index"))

    selected_cols = request.form.getlist("selected_columns")

    try:
        k = int(request.form.get("k", 3))
        if k < 2:
            raise ValueError
    except (ValueError, TypeError):
        flash("Jumlah klaster (k) harus berupa bilangan bulat minimal 2.", "danger")
        return redirect(url_for("index"))

    if len(selected_cols) < 2:
        flash("Pilih minimal 2 kolom numerik untuk dilakukan clustering.", "danger")
        return redirect(url_for("index"))

    missing_strategy = request.form.get("missing_strategy", "drop")
    use_log_transform = request.form.get("log_transform") == "on"

    try:
        df_raw = baca_csv_fleksibel(filepath)
        df_converted, kolom_numerik_all = deteksi_kolom_numerik(df_raw)

        selected_cols = [c for c in selected_cols if c in kolom_numerik_all]
        if len(selected_cols) < 2:
            flash("Kolom yang dipilih tidak valid. Silakan unggah ulang dan pilih kembali.", "danger")
            return redirect(url_for("index"))

        df_clean = df_converted.copy()

        if missing_strategy == "drop":
            df_clean = df_clean.dropna(subset=selected_cols)
        elif missing_strategy == "mean":
            df_clean[selected_cols] = df_clean[selected_cols].fillna(df_clean[selected_cols].mean())
        elif missing_strategy == "median":
            df_clean[selected_cols] = df_clean[selected_cols].fillna(df_clean[selected_cols].median())

        df_clean = df_clean.reset_index(drop=True)

        if len(df_clean) < k:
            flash(
                f"Jumlah baris data ({len(df_clean)}) setelah penanganan missing value lebih kecil "
                f"dari jumlah klaster (k={k}). Kurangi nilai k, pilih strategi missing value lain, "
                f"atau periksa kembali dataset Anda.",
                "danger",
            )
            return redirect(url_for("index"))

        data_for_cluster = df_clean[selected_cols].copy()

        if use_log_transform:
            if (data_for_cluster < 0).any().any():
                flash("Log transform dilewati karena terdapat nilai negatif pada kolom yang dipilih.", "warning")
            else:
                data_for_cluster = np.log1p(data_for_cluster)

        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(data_for_cluster)

        kmeans = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(scaled_data)
        df_clean["Cluster"] = cluster_labels

        sil_score = None
        if len(set(cluster_labels)) > 1:
            sil_score = round(silhouette_score(scaled_data, cluster_labels), 4)

        summary = (
            df_clean.groupby("Cluster")[selected_cols]
            .agg(["count", "mean", "min", "max"])
            .round(2)
        )
        summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
        summary = summary.reset_index()

        grafik_evaluasi_k = buat_grafik_evaluasi_k(scaled_data)
        grafik_sebaran = buat_grafik_sebaran(df_clean, selected_cols)
        grafik_jumlah = buat_grafik_jumlah_anggota(df_clean)

        table_html = df_clean.to_html(
            classes="table table-striped table-bordered table-hover table-sm",
            index=False, border=0,
        )
        summary_html = summary.to_html(
            classes="table table-striped table-bordered table-hover table-sm",
            index=False, border=0,
        )

        result_filename = f"hasil_cluster_{uuid.uuid4().hex}.csv"
        result_path = os.path.join(app.config["RESULT_FOLDER"], result_filename)
        df_clean.to_csv(result_path, index=False)

        return render_template(
            "result.html",
            table_html=table_html,
            summary_html=summary_html,
            k=k,
            n_rows=len(df_clean),
            n_cols=len(selected_cols),
            numeric_cols=selected_cols,
            silhouette=sil_score,
            grafik_evaluasi_k=grafik_evaluasi_k,
            grafik_sebaran=grafik_sebaran,
            grafik_jumlah=grafik_jumlah,
            download_filename=result_filename,
        )

    except Exception as e:
        flash(f"Terjadi kesalahan saat memproses data: {str(e)}", "danger")
        return redirect(url_for("index"))
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


@app.route("/download/<filename>")
def download_result(filename):
    """Mengunduh hasil clustering dalam format CSV."""
    filename = secure_filename(filename)
    return send_from_directory(
        app.config["RESULT_FOLDER"], filename, as_attachment=True,
        download_name="hasil_kmeans_clustering.csv",
    )


@app.errorhandler(413)
def request_entity_too_large(error):
    flash("Ukuran file terlalu besar. Maksimal 16 MB.", "danger")
    return redirect(url_for("index"))


# -------------------------------------------------------------------------
# ENTRY POINT (hanya dipakai untuk development lokal)
# Di PythonAnywhere, aplikasi dijalankan melalui WSGI; bagian ini diabaikan.
# -------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
