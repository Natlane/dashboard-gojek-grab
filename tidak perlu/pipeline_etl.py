import os
import re
import json
import hashlib
import zipfile
from datetime import datetime
import numpy as np
import pandas as pd

OUTPUT_DIR = "output"
RAW_DIR = "raw_extracted"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RAW_DIR, exist_ok=True)

def sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def extract_zip_files():
    zip_targets = [
        ("Data_Gojek.zip", "ulasan_com.gojek.app.csv"),
        ("Data_Grab.zip", "ulasan_com.grabtaxi.passenger.csv"),
    ]
    extracted_paths = {}
    for zname, csv_name in zip_targets:
        target_csv = os.path.join(RAW_DIR, csv_name)
        if not os.path.exists(target_csv):
            if not os.path.exists(zname):
                raise FileNotFoundError(
                    f"File '{zname}' tidak ditemukan di direktori kerja saat ini: {os.getcwd()}"
                )
            with zipfile.ZipFile(zname, "r") as zf:
                zf.extractall(RAW_DIR)
        extracted_paths[csv_name] = target_csv
    return extracted_paths

SLANG_MAP = {
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "ngga": "tidak",
    "nggak": "tidak", "tdk": "tidak", "bkn": "bukan", "blm": "belum",
    "krg": "kurang", "jgn": "jangan", "yg": "yang", "dgn": "dengan",
    "utk": "untuk", "dr": "dari", "klo": "kalau", "kl": "kalau",
    "krn": "karena", "karna": "karena", "bgt": "banget", "bngt": "banget",
    "sm": "sama", "tp": "tapi", "tpi": "tapi", "sdh": "sudah",
    "udh": "sudah", "udah": "sudah", "lg": "lagi", "lgi": "lagi",
    "apk": "aplikasi", "app": "aplikasi", "eror": "error",
    "lemot": "lambat", "lelet": "lambat", "mahal2": "mahal",
    "driver": "driver", "drv": "driver", "cs": "customer service",
    "min": "admin", "ok": "oke", "mantap": "mantap", "bagus": "bagus",
    "kecewa": "kecewa", "parah": "parah",
}
SLANG_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in SLANG_MAP.keys()) + r")\b"
)

def clean_review_text(text) -> str:
    if pd.isna(text) or text is None:
        return ""
    s = str(text).lower().strip()
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""
    s = SLANG_PATTERN.sub(lambda m: SLANG_MAP[m.group(0)], s)
    return s

CATEGORY_RULES = {
    "Kendala Aplikasi (Login/Error/GPS)": [
        "error", "bug", "force close", "keluar sendiri", "login", "masuk",
        "otp", "verifikasi", "lambat", "loading", "hang", "macet", "update",
        "versi", "gps", "peta", "map", "lokasi", "titik", "server", "gangguan",
    ],
    "Tarif & Biaya": [
        "mahal", "tarif", "harga", "ongkir", "biaya", "naik", "kemahalan",
        "potongan", "admin", "argo", "selisih",
    ],
    "Promo & Diskon": [
        "promo", "voucher", "diskon", "kupon", "cashback", "klaim", "hangus",
        "syarat", "kode",
    ],
    "Pembayaran & Saldo": [
        "bayar", "pembayaran", "gopay", "ovo", "saldo", "top up", "topup",
        "transfer", "refund", "kembali", "potong", "tunai", "cash", "qris",
        "paylater", "tagihan",
    ],
    "Pelayanan Driver/Mitra": [
        "driver", "pengemudi", "kurir", "mitra", "ramah", "sopan", "kasar",
        "marah", "minta tambah", "ngetem", "komunikasi", "bintang", "pelayanan",
        "cs", "customer service", "resto", "merchant",
    ],
    "Pembatalan & Keterlambatan": [
        "batal", "cancel", "dicancel", "dibatalkan", "lama", "nunggu",
        "menunggu", "telat", "terlambat", "susah dapat", "sulit dapat",
        "tidak dapat", "mutar", "muter",
    ],
}

def assign_categories(clean_text: str) -> list:
    if not clean_text:
        return []
    matched = []
    for cat, keywords in CATEGORY_RULES.items():
        for kw in keywords:
            if re.search(r"\b" + re.escape(kw) + r"\b", clean_text):
                matched.append(cat)
                break
    return matched if matched else ["Umum / Lainnya"]

def rating_to_indicator(rating: float) -> str:
    if rating in (1, 2):
        return "Negatif"
    if rating == 3:
        return "Netral"
    if rating in (4, 5):
        return "Positif"
    return "Tidak Valid"

def audit_raw_df(df: pd.DataFrame, platform: str, filepath: str) -> dict:
    col_user, col_rev, col_rat, col_date, col_ver = (
        "Nama User", "Ulasan", "Rating", "Tanggal", "Versi App"
    )
    parsed_dates = pd.to_datetime(df[col_date], errors="coerce")
    valid_dates = parsed_dates.dropna()
    ratings = pd.to_numeric(df[col_rat], errors="coerce")
    empty_reviews = df[col_rev].isna() | (df[col_rev].astype(str).str.strip() == "")
    empty_versions = df[col_ver].isna() | (df[col_ver].astype(str).str.strip() == "")
    return {
        "platform": platform,
        "file_name": os.path.basename(filepath),
        "file_size_bytes": os.path.getsize(filepath),
        "sha256": sha256_file(filepath),
        "raw_rows": int(len(df)),
        "raw_columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "date_min": valid_dates.min().strftime("%Y-%m-%d %H:%M:%S") if len(valid_dates) else None,
        "date_max": valid_dates.max().strftime("%Y-%m-%d %H:%M:%S") if len(valid_dates) else None,
        "date_parse_failed": int(parsed_dates.isna().sum()),
        "rating_mean": round(float(ratings.mean()), 4),
        "rating_distribution": {str(k): int(v) for k, v in ratings.value_counts().sort_index().items()},
        "empty_or_null_reviews": int(empty_reviews.sum()),
        "empty_or_null_app_version": int(empty_versions.sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
    }

def standardize_platform(df: pd.DataFrame, platform: str) -> pd.DataFrame:
    if "Nama User" in df.columns:
        return pd.DataFrame({
            "platform": platform,
            "username": df["Nama User"].astype(str),
            "review": df["Ulasan"],
            "rating": pd.to_numeric(df["Rating"], errors="coerce"),
            "review_date": pd.to_datetime(df["Tanggal"], errors="coerce"),
            "app_version": df["Versi App"].where(df["Versi App"].notna(), None),
            "likes": pd.to_numeric(df["Likes"], errors="coerce") if "Likes" in df.columns else np.nan,
        })
    return pd.DataFrame({
        "platform": "Grab",
        "username": df["Nama User"].astype(str),
        "review": df["Ulasan"],
        "rating": pd.to_numeric(df["Rating"], errors="coerce"),
        "review_date": pd.to_datetime(df["Tanggal"], errors="coerce"),
        "app_version": df["Versi App"].where(df["Versi App"].notna(), None),
        "likes": pd.to_numeric(df["Likes"], errors="coerce"),
    })

def run_pyspark_aggregation(clean_df: pd.DataFrame):
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F
        spark = (
            SparkSession.builder.master("local[*]").appName("AnalisisSentimenGojekGrab")
            .config("spark.ui.showConsoleProgress", "false").getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")
        sdf = spark.createDataFrame(
            clean_df[["platform", "rating", "review_month", "sentiment_rating", "has_valid_text"]]
        )
        monthly_spark = (
            sdf.groupBy("platform", "review_month")
            .agg(
                F.count("*").alias("total_reviews"),
                F.round(F.avg("rating"), 4).alias("avg_rating"),
                F.sum(F.when(F.col("has_valid_text") == True, 1).otherwise(0)).alias("valid_text_reviews"),
            ).orderBy("platform", "review_month").toPandas()
        )
        rating_spark = (
            sdf.groupBy("platform", "rating", "sentiment_rating")
            .agg(F.count("*").alias("count")).orderBy("platform", "rating").toPandas()
        )
        spark.stop()
        return monthly_spark, rating_spark, "PySpark (local[*])"
    except Exception as e:
        print(f"[INFO] PySpark fallback ke Pandas karena ({type(e).__name__}).")
        monthly_pd = (
            clean_df.groupby(["platform", "review_month"], as_index=False)
            .agg(total_reviews=("rating", "count"),
                 avg_rating=("rating", lambda x: round(float(x.mean()), 4)),
                 valid_text_reviews=("has_valid_text", "sum"))
            .sort_values(["platform", "review_month"])
        )
        rating_pd = (
            clean_df.groupby(["platform", "rating", "sentiment_rating"], as_index=False)
            .agg(count=("rating", "count")).sort_values(["platform", "rating"])
        )
        return monthly_pd, rating_pd, "Pandas (Fallback Identik)"

def main():
    print("=== TAHAP 1: EKSTRAKSI & AUDIT DATA AWAL ===")
    paths = extract_zip_files()
    raw_gojek = pd.read_csv(paths["ulasan_com.gojek.app.csv"])
    raw_grab = pd.read_csv(paths["ulasan_com.grabtaxi.passenger.csv"])
    audit_gojek = audit_raw_df(raw_gojek, "Gojek", paths["ulasan_com.gojek.app.csv"])
    audit_grab = audit_raw_df(raw_grab, "Grab", paths["ulasan_com.grabtaxi.passenger.csv"])

    reconciliation = [
        {"Indikator": "Jumlah Baris Mentah", "Gojek_Proposal": 225002, "Gojek_Aktual": audit_gojek["raw_rows"],
         "Grab_Proposal": 100000, "Grab_Aktual": audit_grab["raw_rows"],
         "Keterangan_Perubahan": "Menggunakan dataset Gojek 100.000 baris (2024-2025) agar setara dengan Grab."},
        {"Indikator": "Rentang Tanggal Observasi", "Gojek_Proposal": "2021-11-05 s.d. 2024-02-02",
         "Gojek_Aktual": f"{audit_gojek['date_min']} s.d. {audit_gojek['date_max']}",
         "Grab_Proposal": "2024-01-30 s.d. 2025-12-31",
         "Grab_Aktual": f"{audit_grab['date_min']} s.d. {audit_grab['date_max']}",
         "Keterangan_Perubahan": "Rentang waktu kedua platform kini sejajar pada periode 2024-2025."},
        {"Indikator": "Rating Rata-Rata Awal", "Gojek_Proposal": 3.93,
         "Gojek_Aktual": audit_gojek["rating_mean"], "Grab_Proposal": 4.22,
         "Grab_Aktual": audit_grab["rating_mean"],
         "Keterangan_Perubahan": "Dihitung ulang langsung dari CSV mentah aktual."},
        {"Indikator": "Ulasan Kosong / Null", "Gojek_Proposal": 79,
         "Gojek_Aktual": audit_gojek["empty_or_null_reviews"], "Grab_Proposal": 0,
         "Grab_Aktual": audit_grab["empty_or_null_reviews"],
         "Keterangan_Perubahan": "Dipisahkan dari analisis NLP namun dipertahankan untuk statistik rating."},
        {"Indikator": "Versi Aplikasi Kosong / Null", "Gojek_Proposal": 0,
         "Gojek_Aktual": audit_gojek["empty_or_null_app_version"], "Grab_Proposal": 13770,
         "Grab_Aktual": audit_grab["empty_or_null_app_version"],
         "Keterangan_Perubahan": "Disimpan sebagai null tanpa imputasi buatan."},
        {"Indikator": "Duplikasi Baris Identik", "Gojek_Proposal": 0,
         "Gojek_Aktual": audit_gojek["exact_duplicate_rows"], "Grab_Proposal": 0,
         "Grab_Aktual": audit_grab["exact_duplicate_rows"],
         "Keterangan_Perubahan": "Verifikasi integritas baris mentah."},
    ]
    pd.DataFrame(reconciliation).to_csv(
        os.path.join(OUTPUT_DIR, "tabel_perbandingan_proposal_vs_aktual.csv"), index=False
    )

    print("=== TAHAP 2: STANDARDISASI & PEMBERSIHAN ===")
    df_all = pd.concat(
        [standardize_platform(raw_gojek, "Gojek"), standardize_platform(raw_grab, "Grab")],
        ignore_index=True,
    )
    valid_mask = df_all["rating"].isin([1, 2, 3, 4, 5]) & df_all["review_date"].notna()
    invalid_rows_count = int((~valid_mask).sum())
    df_clean = df_all[valid_mask].copy()
    df_clean["rating"] = df_clean["rating"].astype(int)
    df_clean["user_id_anon"] = df_clean["username"].apply(
        lambda u: "USR_" + hashlib.sha1(u.encode("utf-8")).hexdigest()[:10]
    )
    df_clean.drop(columns=["username"], inplace=True)
    df_clean["review_clean"] = df_clean["review"].apply(clean_review_text)
    df_clean["has_valid_text"] = df_clean["review_clean"].str.len() > 0
    df_clean["review_month"] = df_clean["review_date"].dt.to_period("M").astype(str)
    df_clean["sentiment_rating"] = df_clean["rating"].apply(rating_to_indicator)
    df_clean["categories_list"] = df_clean["review_clean"].apply(assign_categories)
    df_clean["categories_str"] = df_clean["categories_list"].apply(lambda x: " | ".join(x))

    print("=== TAHAP 3: AGREGASI TERSTRUKTUR (PYSPARK / PANDAS) ===")
    agg_monthly, agg_rating, engine_used = run_pyspark_aggregation(df_clean)
    valid_text_df = df_clean[df_clean["has_valid_text"]].copy()
    exploded_cat = valid_text_df[["platform", "categories_list"]].explode("categories_list")
    agg_categories = (
        exploded_cat.groupby(["platform", "categories_list"], as_index=False)
        .agg(mention_count=("categories_list", "count"))
        .rename(columns={"categories_list": "category"})
        .sort_values(["platform", "mention_count"], ascending=[True, False])
    )
    strat_samples = []
    for plat in ["Gojek", "Grab"]:
        for sent in ["Negatif", "Netral", "Positif"]:
            pool = valid_text_df[
                (valid_text_df["platform"] == plat)
                & (valid_text_df["sentiment_rating"] == sent)
            ]
            n_take = min(50, len(pool))
            sampled = pool.sample(n=n_take, random_state=42)[
                ["platform", "review_date", "rating", "sentiment_rating",
                 "review", "review_clean", "categories_str"]
            ].copy()
            sampled["manual_sentiment_label"] = ""
            sampled["catatan_anotator"] = ""
            strat_samples.append(sampled)
    sample_300_df = pd.concat(strat_samples, ignore_index=True)

    df_export = df_clean.drop(columns=["categories_list"])
    df_export.to_parquet(os.path.join(OUTPUT_DIR, "clean_reviews.parquet"), index=False)
    df_export.to_csv(os.path.join(OUTPUT_DIR, "clean_reviews.csv"), index=False)
    agg_monthly.to_csv(os.path.join(OUTPUT_DIR, "agg_monthly.csv"), index=False)
    agg_rating.to_csv(os.path.join(OUTPUT_DIR, "agg_rating.csv"), index=False)
    agg_categories.to_csv(os.path.join(OUTPUT_DIR, "agg_categories.csv"), index=False)
    sample_300_df.to_csv(os.path.join(OUTPUT_DIR, "sample_300_anotasi.csv"), index=False)

    summary_meta = {
        "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S WIB"),
        "processing_engine": engine_used,
        "total_raw_rows": int(len(df_all)),
        "invalid_rows_dropped": invalid_rows_count,
        "total_clean_rows": int(len(df_clean)),
        "valid_nlp_text_rows": int(df_clean["has_valid_text"].sum()),
        "empty_text_rows_retained_for_rating": int((~df_clean["has_valid_text"]).sum()),
        "audit_gojek": audit_gojek,
        "audit_grab": audit_grab,
    }
    with open(os.path.join(OUTPUT_DIR, "audit_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_meta, f, indent=2, ensure_ascii=False)

    print("\n=== RINGKASAN HASIL AUDIT AKTUAL ===")
    print(json.dumps(summary_meta, indent=2, ensure_ascii=False))
    print("\n[SUKSES] Seluruh file bersih & agregasi tersimpan di folder 'output/'.")

if __name__ == "__main__":
    main()
