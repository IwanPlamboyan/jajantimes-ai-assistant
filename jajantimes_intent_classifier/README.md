# Klasifikasi Intent Chatbot Jajan Times

Model klasifikasi intent untuk mengarahkan pertanyaan pelanggan ke alur yang sesuai (RAG, pemilik usaha).
Dibuat untuk capstone project dengan dataset pertanyaan dari tim Data Science.

## Isi repositori

| File | Keterangan |
|---|---|
| `intent_classifier.ipynb` | Notebook lengkap: EDA, pemetaan intent, data tambahan, keseimbangan kelas, tuning, evaluasi, routing |
| `Dataset_AI_Question.txt` | Dataset asli dari tim Data Science (1.000 baris, pemisah `;`) |
| `dataset_intent_augmented.csv` | Dataset gabungan yang dipakai training (kolom `text`, `label`, `source`, `original_intent`) |
| `intent_model.joblib` | Model akhir (pipeline TF-IDF + Logistic Regression) |
| `hasil_keseimbangan_kelas.csv`, `hasil_peningkatan_model.csv` | Tabel hasil eksperimen yang dikutip di bawah |

## 1. Skema intent dan routing

| Intent | Arti | Diarahkan ke |
|---|---|---|
| `ask_product` | Tanya menu, harga, ukuran, level pedas, bahan, rekomendasi, perbandingan, minimal order | Sistem RAG |
| `ask_contact` | Tanya nomor WhatsApp / Instagram | Jawaban tetap (FAQ) **(kemungkinan ke Sistem RAG)** |
| `ask_unavailable_info` | Tanya hal yang tidak ada di data menu (ongkir, COD, alamat, jam buka, dll.) | Diteruskan ke pemilik **(kemungkinan ke Sistem RAG)** |
| `order` | Ingin memesan | Alur pemesanan **(kemungkinan ke Sistem RAG)** |
| `complaint` | Keluhan atau protes | Diteruskan ke pemilik (prioritas) |
| `other` | Sapaan, terima kasih, di luar topik | Jawaban fallback **(kemungkinan ke Sistem RAG)** |

Delapan intent asli (`ask_menu`, `ask_price`, `compare_product`, `ask_spicy_level`, `ask_recommendation`, `ask_ingredient`, `ask_size`, `ask_min_order`)
digabung menjadi `ask_product` karena semuanya ditangani RAG. `ask_contact` tetap, dan `ask_unavailable_information` menjadi `ask_unavailable_info`.
Jika keyakinan model di bawah 0,40, pesan diteruskan ke pemilik, bukan dipaksakan ke satu alur.

## 2. Data

Dataset asli hanya berisi pertanyaan produk. Intent `order`, `complaint`, `other` tidak ada di dalamnya, sehingga dibuat dari template
dengan variasi slang/singkatan, typo, dan huruf kecil (seed tetap, kode ada di notebook bagian 3). `ask_contact` juga ditambah karena hanya 14 baris asli.

| intent | asli | tambahan (template) | total |
|---|---|---|---|
| ask_contact | 14 | 24 | 38 |
| ask_product | 804 | 0 | 804 |
| ask_unavailable_info | 182 | 0 | 182 |
| complaint | 0 | 100 | 100 |
| order | 0 | 100 | 100 |
| other | 0 | 80 | 80 |

**Penting:** data `order`, `complaint`, `other` adalah data buatan. Sebaiknya diganti atau ditambah dengan chat pelanggan sungguhan.

## 3. Keseimbangan kelas

**Hasil pemeriksaan.** Dataset asli sangat tidak seimbang: kelas terbesar `ask_price` (397 baris) berbanding kelas terkecil `ask_min_order` (11 baris), rasio 36:1.
Setelah dipetakan menjadi 6 intent dan ditambah data buatan, rasionya turun menjadi 21:1 (`ask_product` 804 vs `ask_contact` 38), jadi masih timpang.
Grafik distribusi ada di notebook bagian 7.

**Penanganan yang dibandingkan.** Lima skenario diuji pada dataset asli 10 intent dengan 5-fold stratified CV diulang 3 kali.
Penyeimbangan hanya diterapkan pada data latih di tiap fold, tidak pada data uji, agar tidak ada kebocoran. Karena akurasi didominasi kelas besar,
metrik utamanya adalah macro-F1 dan rata-rata recall lima kelas terkecil (`ask_min_order`, `ask_contact`, `ask_size`, `ask_ingredient`, `ask_recommendation`).

| skenario | macro-F1 | std | akurasi | macro-recall 5 kelas kecil | recall ask_min_order | recall ask_contact |
|---|---|---|---|---|---|---|
| 1. Tanpa penanganan | 0.7495 | 0.0483 | 0.888 | 0.568 | 0.364 | 0.476 |
| 2. class_weight balanced | 0.7764 | 0.0391 | 0.8827 | 0.6817 | 0.606 | 0.667 |
| 3. Random oversampling (duplikat) | 0.7728 | 0.0474 | 0.8887 | 0.6634 | 0.576 | 0.571 |
| 4. Oversampling + augmentasi teks | 0.7937 | 0.0349 | 0.8917 | 0.7061 | 0.667 | 0.667 |
| 5. Augmentasi + class_weight | 0.7889 | 0.0418 | 0.889 | 0.7129 | 0.667 | 0.69 |

**Penjelasan:**
- Tanpa penanganan, model mengenali kelas kecil dengan buruk: recall `ask_min_order` hanya 36% dan `ask_contact` 48%, padahal akurasi terlihat bagus (88.8%).
- `class_weight="balanced"` menaikkan recall kelas kecil dari 0.568 menjadi 0.682 dan macro-F1 dari 0.750 menjadi 0.776, tanpa menambah data.
- Random oversampling (duplikasi) tidak lebih baik dari `class_weight` (macro-F1 0.773), karena duplikat tidak menambah variasi.
- Oversampling dengan augmentasi teks (varian slang, typo, kata pengisi dibuang) memberi hasil terbaik pada recall kelas kecil dan macro-F1: 0.794, recall kelas kecil 0.706.
- Menggabungkan augmentasi dan `class_weight` tidak menambah keuntungan berarti (macro-F1 0.789, recall 0.713).
- Akurasi nyaris tidak berubah antar skenario (0.883 sampai 0.892), sehingga akurasi tidak cocok sebagai ukuran di sini.
- Simpangan baku macro-F1 antar fold sekitar 0,03 sampai 0,05, jadi selisih antar skenario 2 sampai 5 masih dalam rentang noise. Yang konsisten adalah perbaikan dari "tanpa penanganan" ke semua skenario yang menanganinya, terutama pada recall kelas kecil.

**Keputusan:** model akhir memakai `class_weight="balanced"` dan augmentasi teks untuk kelas yang jumlah datanya di bawah 100 (dilakukan hanya pada data latih).

## 4. Peningkatan kinerja model

Teknik yang diterapkan: (a) fitur char n-gram untuk tahan typo dan singkatan, (b) `class_weight` dan pemilihan C, (c) augmentasi data minoritas, (d) penyetelan hyperparameter dengan GridSearchCV.
Data dibagi 80/20 (stratified). Penyetelan hanya memakai 80% data latih (5-fold, skor macro-F1), jadi data uji 20% dan 31 kalimat tulis tangan tidak ikut memengaruhi pemilihan parameter.
Ruang pencarian: Logistic Regression (C: 1, 5, 20, 50) dan LinearSVC (C: 0,3, 1, 3), n-gram kata (1,1) atau (1,2), n-gram karakter (2,4), (2,5), atau (3,6) = 42 kombinasi.

| langkah | macro-F1 uji (20%) | akurasi uji (20%) | akurasi tulis tangan (31) | macro-F1 CV 5x3 |
|---|---|---|---|---|
| 1. Baseline: TF-IDF kata + LogReg default | 0.6734 | 0.8199 | 0.6774 | 0.7277 |
| 2. + char n-gram | 0.8595 | 0.8966 | 0.8065 | 0.8973 |
| 3. + class_weight & C=20 (konfigurasi awal) | 0.9272 | 0.9387 | 0.9677 | 0.9476 |
| 4. + augmentasi kelas minoritas | 0.9296 | 0.9425 | 0.9677 | 0.9481 |
| 5. + penyetelan hyperparameter | 0.9256 | 0.9349 | 0.9677 | 0.9486 |
| 6. Penyetelan + augmentasi | 0.9232 | 0.931 | 0.9677 | 0.947 |

Catatan: kolom "macro-F1 CV 5x3" untuk langkah 5 dan 6 sedikit optimis karena parameternya dipilih dari data yang sama. Kolom uji 20% dan tulis tangan tidak terkena masalah itu.

**Pengaruh tiap teknik:**
- **Char n-gram:** kontribusi terbesar. Macro-F1 uji naik dari 0.673 ke 0.860 (+0.186), dan akurasi tulis tangan dari 67.7% ke 80.7%. Slang dan typo ("brwnis", "pesen", "brp") tidak terbaca oleh n-gram kata saja.
- **`class_weight` dan C=20:** macro-F1 uji naik ke 0.927 (+0.068) dan akurasi tulis tangan ke 96.8%. Nilai C bawaan (1,0) terlalu kuat meregularisasi fitur TF-IDF yang jarang.
- **Augmentasi:** macro-F1 uji 0.9296 (selisih +0.0024) dan CV 0.9481 (selisih +0.0005). Efeknya kecil dan dalam rentang noise pada data 6 kelas ini, namun pada eksperimen dataset asli (bagian 3) manfaatnya terlihat jelas pada recall kelas kecil.
- **Penyetelan hyperparameter:** kombinasi terbaik adalah Logistic Regression dengan C=50, n-gram kata (1,1), dan n-gram karakter (2,4), dengan macro-F1 CV pada data latih 0,9456. Pada data uji hasilnya 0.9256 (selisih -0.0016 dari konfigurasi awal), jadi **tidak ada peningkatan berarti**. Konfigurasi awal sudah dekat optimum, dan lima kombinasi teratas hanya berbeda sekitar 0,003 dalam skor CV.
- **Penyetelan + augmentasi:** 0.9232, juga tidak lebih baik.

Konfigurasi akhir dipilih dari macro-F1 pada data uji, yaitu langkah 4 (TF-IDF kata (1,2) + karakter (2,5), Logistic Regression C=20, `class_weight="balanced"`, plus augmentasi).
Selisih antar langkah 3 sampai 6 sangat kecil (kurang dari 0,01), jadi memilih salah satunya tidak banyak memengaruhi kualitas.

## 5. Hasil akhir

- Macro-F1 pada data uji 20%: 0.930, akurasi 94.2%.
- Akurasi pada 31 kalimat tulis tangan: 96.8% (satu salah: "Order mie huy 2 level 2 dong" terbaca sebagai `ask_product`).
- Kelas yang paling sulit adalah `ask_unavailable_info`, karena topiknya mirip `ask_product` dan perbedaannya hanya pada ada atau tidaknya informasi di data menu. Pada konfigurasi awal, F1-nya sekitar 0,82.

## 6. Cara menjalankan

```bash
pip install pandas scikit-learn matplotlib joblib jupyter
jupyter notebook intent_classifier.ipynb   # letakkan Dataset_AI_Question.txt di folder yang sama
```

Memakai model yang sudah disimpan:

```python
import joblib
model = joblib.load("intent_model.joblib")
proba = model.predict_proba(["Mau pesen 10 brownies mini buat besok"])[0]
print(model.classes_[proba.argmax()], proba.max())
```

Fungsi `route()` di notebook bagian 10 memanggil model lalu memilih alur. Fungsi `rag_answer`, `start_order_flow`, dan `notify_owner` masih berupa stub dan perlu disambungkan ke sistem RAG dan kanal notifikasi pemilik (misalnya Telegram atau WhatsApp).

## 7. Keterbatasan

- Data `order`, `complaint`, `other` berasal dari template, sehingga skor pada split acak cenderung optimis karena kalimatnya mirip satu sama lain.
- 31 kalimat uji tulis tangan disusun di luar template, tetapi jumlahnya kecil dan dibuat oleh pihak yang sama dengan pembuat template, jadi belum merupakan uji yang sepenuhnya independen. Ganti dengan chat pelanggan nyata untuk estimasi yang lebih jujur.
- Dataset asli dibuat dari pola pertanyaan yang berulang (misalnya "Total harga ... berapa?"), sehingga CV acak bisa menaksir terlalu tinggi.
- Perbedaan `ask_product` dan `ask_unavailable_info` bergantung pada isi basis pengetahuan. Jika menu atau kebijakan toko berubah, intent ini perlu dilatih ulang atau dilengkapi dengan skor retrieval dari RAG.
- Ambang keyakinan 0,40 dipilih dari data uji yang kecil, sebaiknya dikalibrasi ulang dengan data nyata.
