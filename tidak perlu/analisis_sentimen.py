import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

OUTPUT_DIR = "output"

def main():
    clean_path = os.path.join(OUTPUT_DIR, "clean_reviews.parquet")
    if not os.path.exists(clean_path):
        raise FileNotFoundError("Jalankan 'python pipeline_etl.py' terlebih dahulu.")
    df = pd.read_parquet(clean_path)
    nlp_df = df[df["has_valid_text"]].copy()
    nlp_dedup = nlp_df.drop_duplicates(subset=["platform", "review_clean"]).copy()
    X = nlp_dedup["review_clean"]
    y = nlp_dedup["sentiment_rating"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=15000, min_df=5, sublinear_tf=True
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    clf = MultinomialNB(alpha=1.0)
    clf.fit(X_train_vec, y_train)
    y_pred = clf.predict(X_test_vec)
    labels = ["Negatif", "Netral", "Positif"]
    report_dict = classification_report(
        y_test, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=labels).tolist()
    acc = round(float(accuracy_score(y_test, y_pred)), 4)
    eval_result = {
        "model": "TF-IDF (1-2 gram) + Multinomial Naive Bayes",
        "total_valid_text_rows": int(len(nlp_df)),
        "deduplicated_text_rows_used": int(len(nlp_dedup)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "accuracy": acc,
        "labels": labels,
        "confusion_matrix": cm,
        "classification_report": report_dict,
        "catatan_metodologis": (
            "Model dilatih menggunakan label sementara berbasis rating (1-2 Negatif, "
            "3 Netral, 4-5 Positif) setelah penghapusan duplikasi teks untuk mencegah kebocoran data."
        ),
    }
    with open(os.path.join(OUTPUT_DIR, "evaluasi_model.json"), "w", encoding="utf-8") as f:
        json.dump(eval_result, f, indent=2, ensure_ascii=False)
    print("=== HASIL EVALUASI BASELINE TF-IDF + MULTINOMIAL NAIVE BAYES ===")
    print(f"Total Teks Unik Dianalisis : {len(nlp_dedup):,} baris")
    print(f"Akurasi Uji (20% Test Set) : {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, labels=labels, zero_division=0))
    print("Confusion Matrix (Baris=Aktual, Kolom=Prediksi [Negatif, Netral, Positif]):")
    for lbl, row in zip(labels, cm):
        print(f"  {lbl:<8}: {row}")

if __name__ == "__main__":
    main()
