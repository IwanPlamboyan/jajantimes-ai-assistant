# Serving: API Rekomendasi Kasir JajanTimes

API ini menyediakan rekomendasi produk tambahan berdasarkan produk yang sudah dimasukkan ke keranjang kasir. Model rekomendasi menggunakan artefak hasil pelatihan notebook, sedangkan Gemini (opsional) hanya digunakan untuk menyusun kalimat tawaran.

## Struktur Proyek

```text
app.py                      # FastAPI: /, /recommend, /products, /health
index.html                  # Antarmuka kasir berbasis web
test_app.py                 # Tes otomatis API
requirements.txt            # Dependensi Python
rekomendasi_kasir.ipynb     # Eksperimen, pelatihan, dan evaluasi model
hasil_perbandingan.csv      # Ringkasan hasil perbandingan 6 model
artifacts/
├── mlp.pt                  # Bobot model yang saat ini dilayani API
└── meta.json               # Metadata model, termasuk vocabulary produk
```

Folder `artifacts/` harus berasal dari proses pelatihan notebook yang sesuai dengan implementasi `app.py`. Jika menjalankan notebook sendiri, gunakan artefak hasil notebook tersebut dan pastikan struktur serta arsitektur modelnya kompatibel. Jangan mengganti artefak dengan file dari model atau versi notebook yang berbeda tanpa memeriksa kompatibilitasnya.

## Keseimbangan Kelas dan Penanganannya

Karena tugas ini adalah **rekomendasi *next-item* multi-label**, setiap produk (`qty_*`) berperan sebagai satu label biner. Pemeriksaan dilakukan pada `DS_Studi Kasus_JajanTimes_v2 - Combined Dataset.csv` (`1.407` transaksi total: `750` single-produk [`53,3%`], `648` multi-produk `>= 2` produk [`46,1%`], dan `9` transaksi tanpa item `qty > 0` [`0,6%`]).

### Temuan Ketidakseimbangan Data

Distribusi kemunculan produk **sangat tidak seimbang** (*long-tail*):

| Kategori | Produk | Jumlah transaksi (seluruh 1.407) | Jumlah keranjang multi-produk (dari 648) | Proporsi multi-produk |
|---|---|---|---|---|
| Top 1 (mayoritas) | `brownies kecil` | 626 (44,49%) | 399 | 61,57% |
| Top 2 | `pangsit` | 300 (21,32%) | 229 | 35,34% |
| Top 3 | `cheesecake` | 233 (16,56%) | 195 | 30,09% |
| Top 4 | `cireng` | 222 (15,78%) | 154 | 23,77% |
| Minoritas (dipertahankan) | `sago` | 10 (0,71%) | 5 | 0,77% |
| Ultra-langka (dibuang) | `donat` | 5 (0,36%) | 4 | 0,62% |
| Ultra-langka (dibuang) | `bolen`, `brownies mini` | 4–5 (0,28–0,36%) | 3 | 0,46% |
| Ultra-langka (dibuang) | `asinan` | 7 (0,50%) | 2 | 0,31% |
| Ultra-langka (dibuang) | `manisan`, `matchaberi`, `spageti` | 1 (0,07%) | 1 | 0,15% |
| Ultra-langka (dibuang) | `sando`, `snackbox` | 1 (0,07%) | 0 | 0,00% |

- **Sebelum filter (`31` produk):** `sando` dan `snackbox` tidak pernah muncul di keranjang multi-produk; `brownies kecil` mendominasi hingga `61,57%` keranjang multi-produk.
- **Sesudah filter `MIN_ITEM_COUNT = 5` (`22` produk tersisa):** rasio ketimpangan *max/min* masih **`79,8×`** (`brownies kecil`: `399` vs `sago`: `5`), dengan **median tingkat positif hanya `6,17%`**.
- **Kolom konteks (tidak dipakai sebagai fitur model):** `customer_type` cukup seimbang (`Unnamed`: `762`, `Named`: `645`), sedangkan `period` cukup bervariasi (`July`: `457`, `June`: `397`, `November`: `281`, `October`: `272`).

Dampak ketimpangan ini terlihat pada hasil evaluasi notebook: pada analisis error per produk untuk `MLP`, produk minoritas seperti `brownies besar` (`n_instance = 12`) hanya memperoleh `Hit@3 = 0.333` / `NDCG@3 = 0.167` dan `sago` (`n_instance = 10`) `NDCG@3 = 0.304`, jauh di bawah produk populer seperti `cheesecake` (`0.865` / `0.665`). Selain itu, `MLP` dan `Popularitas global` hanya memiliki *coverage* `4` produk.

### Penanganan yang Diterapkan

1. **Pemilihan keranjang relevan untuk *cross-sell*:** hanya transaksi dengan `>= 2` produk berbeda (`648` transaksi) yang dipakai, sehingga `750` transaksi 1-produk dan `9` transaksi kosong tidak membiaskan pelatihan rekomendasi pasangan produk.
2. **Penyaringan kelas ultra-langka (`MIN_ITEM_COUNT = 5`):** `9` produk yang muncul di `< 5` keranjang multi-produk (`asinan`, `bolen`, `brownies mini`, `donat`, `manisan`, `matchaberi`, `sando`, `snackbox`, `spageti`) dikeluarkan dari kosakata agar model tidak menghasilkan estimasi yang tidak stabil dari sampel terlalu kecil. Hasil akhir pemodelan adalah `22` produk pada `639` keranjang multi-produk.
3. **Evaluasi sadar ketimpangan (*beyond accuracy*):** selain `Hit@3`, `Recall@3`, dan `NDCG@3`, evaluasi juga menyertakan *coverage* produk di top-3, analisis error per produk, serta perbandingan terhadap baseline `Popularitas global` agar model yang sekadar menebak produk mayoritas tidak otomatis dianggap terbaik.

### Alasan Tidak Menggunakan Resampling Klasik & Catatan Tindak Lanjut

- **Resampling baris (*oversampling*/*undersampling*/SMOTE) tidak diterapkan** karena pada data keranjang **multi-label**, menduplikasi keranjang untuk memperbanyak produk langka juga ikut menggandakan produk populer di keranjang yang sama sehingga dapat mendistorsi distribusi *co-occurrence* alami.
- **Keterbatasan implementasi saat ini:** pada `rekomendasi_kasir.ipynb`, pembobotan kelas tingkat *loss*/model — seperti `pos_weight` pada `BCEWithLogits` di `MLPModel`, `class_weight="balanced"` pada `LogRegOvR`, dan *stratified multi-label split* — **belum diterapkan**. Karena itu, ketimpangan `79,8×` pada 22 produk tersisa masih perlu diuji penanganannya pada iterasi eksperimen berikutnya (misalnya membandingkan model tanpa vs dengan pembobotan kelas serta metrik *macro* / *long-tail*).

## Evaluasi dan Perbandingan Model

Eksperimen pada `rekomendasi_kasir.ipynb` membandingkan **6 model** menggunakan data transaksi `DS_Studi Kasus_JajanTimes_v2 - Combined Dataset.csv` (`639` keranjang multi-produk dari `1.407` transaksi, `22` produk dalam kosakata setelah filter `MIN_ITEM_COUNT = 5`; rata-rata `2,53` produk per keranjang). Fitur yang digunakan hanya indikator produk di keranjang (*multi-hot*); kolom `period` dan `customer_type` dikecualikan.

Seluruh model dievaluasi dengan protokol yang sama: **repeated 5-fold CV** (`N_SPLITS = 5`, `N_REPEATS = 2`, *nested hyperparameter tuning*) pada dua skenario:

- **`single`**: input 1 produk, target produk lain di keranjang yang sama.
- **`loo` (*leave-one-out*)**: input seluruh keranjang kecuali 1 produk, target produk yang ditinggalkan.

Metrik utama adalah `Hit@3`, `Recall@3`, dan `NDCG@3` (rata-rata per keranjang beserta **bootstrap CI 95%**), dilengkapi *coverage* (jumlah produk berbeda dari 22 produk yang pernah muncul di top-3). Data mentah tersimpan di `hasil_perbandingan.csv`.

### Hasil Skenario `single` (mean [CI 95%])

| Model | Hit@3 | Recall@3 | NDCG@3 | Coverage |
|---|---|---|---|---|
| Popularitas global | 0.677 [0.647, 0.704] | 0.563 [0.538, 0.589] | 0.504 [0.480, 0.528] | 4 |
| **Item co-occurrence** | 0.692 [0.665, 0.719] | **0.581 [0.556, 0.606]** | **0.513 [0.491, 0.536]** | **13** |
| FP-Growth + association rules | 0.690 [0.662, 0.716] | 0.577 [0.551, 0.601] | 0.512 [0.489, 0.534] | 8 |
| LogReg OvR | 0.691 [0.662, 0.716] | 0.575 [0.551, 0.600] | 0.513 [0.491, 0.534] | 10 |
| MLP denoising autoencoder | 0.677 [0.649, 0.704] | 0.563 [0.536, 0.589] | 0.504 [0.481, 0.527] | 4 |
| Ensemble (RRF) | **0.693 [0.664, 0.719]** | 0.580 [0.555, 0.605] | 0.513 [0.490, 0.535] | 8 |

### Hasil Skenario `loo` (mean [CI 95%])

| Model | Hit@3 | Recall@3 | NDCG@3 |
|---|---|---|---|
| Popularitas global | 0.586 [0.560, 0.613] | 0.586 [0.560, 0.613] | 0.485 [0.462, 0.508] |
| **Item co-occurrence** | **0.613 [0.587, 0.639]** | **0.613 [0.587, 0.640]** | 0.500 [0.478, 0.524] |
| FP-Growth + association rules | 0.606 [0.579, 0.630] | 0.606 [0.579, 0.632] | 0.495 [0.473, 0.518] |
| LogReg OvR | 0.611 [0.585, 0.637] | 0.611 [0.587, 0.637] | **0.500 [0.478, 0.523]** |
| MLP denoising autoencoder | 0.587 [0.561, 0.613] | 0.587 [0.560, 0.614] | 0.485 [0.462, 0.508] |
| Ensemble (RRF) | 0.608 [0.583, 0.633] | 0.608 [0.582, 0.635] | 0.496 [0.475, 0.519] |

### Evaluasi Tambahan: Leave-One-Date-Out (`single`)

| Model | Hit@3 | Recall@3 | NDCG@3 |
|---|---|---|---|
| **FP-Growth + association rules** | **0.697** | **0.583** | **0.519** |
| Item co-occurrence | 0.691 | 0.579 | 0.515 |
| LogReg OvR | 0.692 | 0.574 | 0.508 |
| MLP denoising autoencoder | 0.679 | 0.566 | 0.507 |
| Popularitas global | 0.677 | 0.563 | 0.504 |

*(Ensemble (RRF) tidak diikutkan pada analisis `quick_models` leave-one-date-out di notebook.)*

### Uji Selisih Berpasangan terhadap MLP (`NDCG@3`, bootstrap 95%)

Selisih dihitung sebagai `MLP - model pembanding`:

| Skenario | Pembanding | Selisih | CI 95% | Kesimpulan |
|---|---|---|---|---|
| `single` | Popularitas global | 0.0000 | [+0.000, +0.000] | tidak signifikan |
| `single` | Item co-occurrence | -0.0090 | [-0.018, +0.000] | tidak signifikan |
| `single` | FP-Growth + association rules | -0.0079 | [-0.016, +0.000] | tidak signifikan |
| `single` | LogReg OvR | -0.0086 | [-0.017, -0.001] | MLP lebih buruk |
| `single` | Ensemble (RRF) | -0.0092 | [-0.016, -0.003] | MLP lebih buruk |
| `loo` | Popularitas global | 0.0005 | [-0.001, +0.002] | tidak signifikan |
| `loo` | Item co-occurrence | -0.0150 | [-0.025, -0.006] | MLP lebih buruk |
| `loo` | FP-Growth + association rules | -0.0098 | [-0.019, -0.001] | MLP lebih buruk |
| `loo` | LogReg OvR | -0.0151 | [-0.024, -0.006] | MLP lebih buruk |
| `loo` | Ensemble (RRF) | -0.0111 | [-0.019, -0.004] | MLP lebih buruk |

### Pemilihan Model Terbaik dan Alasannya

Berdasarkan hasil evaluasi keseluruhan, model terbaik yang **direkomendasikan** adalah **`Item co-occurrence`** dengan alasan:

1. **Performa tertinggi dan paling konsisten lintas skenario:** unggul atau setara terbaik di `single` (`Hit@3 0.692`, `Recall@3 0.581`, `NDCG@3 0.513`) serta tertinggi untuk `Hit@3`/`Recall@3` di `loo` (`0.613`), dan tetap kuat pada validasi lintas tanggal *leave-one-date-out* (`NDCG@3 0.515`, hanya sedikit di bawah FP-Growth `0.519`).
2. **Keberagaman rekomendasi (*coverage*) paling tinggi:** mampu merekomendasikan **13 dari 22 produk** berbeda pada skenario `single`, jauh melampaui `LogReg OvR` (`10`), `FP-Growth` (`8`), `Ensemble (RRF)` (`8`), serta `MLP`/`Popularitas global` (`4`).
3. **Sederhana, ringan, dan mudah dijelaskan untuk kasir:** tidak membutuhkan pelatihan GPU atau tuning berat, inferensi sangat cepat, dan skornya langsung berasal dari frekuensi pembelian bersama antar produk. Pada dataset kecil (`639` keranjang), model yang lebih kompleks seperti `MLP denoising autoencoder` justru cenderung jatuh ke pola popularitas global (selisih `NDCG@3` terhadap `Popularitas global` sebesar `0.0000` di `single` dan kalah signifikan di `loo` dibanding keempat model non-popularitas lainnya).

> **Catatan implementasi serving saat ini:** Artefak yang saat ini tersimpan di `artifacts/mlp.pt` & `artifacts/meta.json` dan dilayani oleh `app.py` masih menggunakan **`MLP denoising autoencoder`** dari pipeline awal notebook. Migrasi serving ke **`Item co-occurrence`** direkomendasikan sebagai tindak lanjut agar model di produksi selaras dengan hasil evaluasi di atas.

## Persyaratan

- Python dengan versi yang didukung oleh dependensi proyek.
- File `artifacts/mlp.pt` dan `artifacts/meta.json`.
- `GEMINI_API_KEY` hanya jika ingin menggunakan Gemini untuk membuat kalimat tawaran.

## Instalasi dan Menjalankan API

Buat dan aktifkan virtual environment jika diperlukan, lalu jalankan:

```bash
pip install -r requirements.txt
```

Atur API key Gemini secara opsional.

**Linux/macOS:**

```bash
export GEMINI_API_KEY="API_KEY_ANDA"
# Opsional: sesuaikan dengan nama model Gemini yang tersedia
export GEMINI_MODEL="gemini-2.5-flash"
```

**Windows PowerShell:**

```powershell
$env:GEMINI_API_KEY="API_KEY_ANDA"
# Opsional
$env:GEMINI_MODEL="gemini-2.5-flash"
```

Jalankan server dari direktori proyek:

```bash
uvicorn app:app --reload
```

Alamat lokal secara default:

- Antarmuka kasir: http://127.0.0.1:8000/
- Dokumentasi API interaktif: http://127.0.0.1:8000/docs
- Status layanan: http://127.0.0.1:8000/health

Letakkan `index.html` di lokasi yang sesuai dengan cara `app.py` menyajikan halaman utama. Pada implementasi yang menyajikannya dari direktori proyek, letakkan `index.html` di direktori yang sama dengan `app.py`.

## Endpoint API

| Endpoint | Fungsi |
|---|---|
| `GET /` | Menampilkan antarmuka kasir jika dikonfigurasi di aplikasi. |
| `GET /products` | Mengambil daftar produk yang tersedia dalam vocabulary model. |
| `POST /recommend` | Menghasilkan rekomendasi produk tambahan dan kalimat tawaran. |
| `GET /health` | Memeriksa status layanan. |

### `GET /products`

Tidak memerlukan parameter periode.

Contoh:

```bash
curl http://127.0.0.1:8000/products
```

Contoh bentuk respons:

```json
{
  "products": [
    "brownies kecil",
    "mie mentai",
    "miehuy"
  ]
}
```

Daftar di atas hanya ilustrasi. Daftar produk aktual berasal dari artefak model yang dimuat aplikasi.

### `POST /recommend`

Request menggunakan `cart` dan opsi `use_genai`. Parameter `period` dan `customer_type` tidak digunakan oleh kontrak API versi ini.

Contoh:

```bash
curl -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"cart": ["brownies kecil"], "use_genai": false}'
```

Contoh bentuk respons:

```json
{
  "cart": ["brownies kecil"],
  "recommendations": [
    {"rank": 1, "product": "mie mentai", "score": 0.0},
    {"rank": 2, "product": "miehuy", "score": 0.0},
    {"rank": 3, "product": "pangsit", "score": 0.0}
  ],
  "offer": "Kak, mau tambah mie mentai juga? Bisa juga miehuy atau pangsit, cocok dipasangkan dengan brownies kecil.",
  "offer_source": "template",
  "ignored_items": []
}
```

Nama produk dan skor di atas hanya contoh ilustratif, bukan hasil prediksi aktual. Respons sebenarnya bergantung pada artefak model dan isi keranjang.

#### Field request

| Field | Tipe | Keterangan |
|---|---|---|
| `cart` | Array string | Produk yang sudah dimasukkan ke keranjang. |
| `use_genai` | Boolean | Mengizinkan penggunaan Gemini untuk menyusun kalimat tawaran jika konfigurasi tersedia. |

#### Field response

| Field | Keterangan |
|---|---|
| `cart` | Produk keranjang yang diterima API setelah pemrosesan. |
| `recommendations` | Daftar rekomendasi produk tambahan beserta peringkat dan skor. |
| `offer` | Kalimat tawaran untuk membantu kasir menawarkan produk. |
| `offer_source` | Sumber kalimat tawaran, misalnya `template` atau sumber GenAI sesuai implementasi. |
| `ignored_items` | Item masukan yang tidak dikenali model, jika ada. |

### `GET /health`

Contoh:

```bash
curl http://127.0.0.1:8000/health
```

Gunakan endpoint ini untuk memeriksa status layanan. Bentuk respons persisnya mengikuti implementasi `app.py`.

## Perilaku Penting

- **Rekomendasi berdasarkan keranjang.** Model menghasilkan rekomendasi dari produk yang dimasukkan ke keranjang; API versi ini tidak menerima `period` atau `customer_type`.
- **Produk di keranjang tidak direkomendasikan kembali.** Produk yang sudah ada di keranjang seharusnya dikecualikan dari daftar rekomendasi.
- **Normalisasi input.** Nama produk dapat dinormalisasi untuk mencocokkan perbedaan huruf besar/kecil, spasi, atau underscore sesuai implementasi API.
- **Item tidak dikenal.** Item yang tidak dikenali dapat dicantumkan di `ignored_items`. Jika seluruh item tidak valid, API dapat menolak request sesuai validasi di `app.py`.
- **GenAI bersifat opsional.** Jika Gemini tidak diaktifkan, API menggunakan kalimat tawaran template.
- **Fallback GenAI.** Jika konfigurasi Gemini tidak tersedia atau pemanggilan/pemeriksaan hasilnya gagal, aplikasi seharusnya menggunakan template sebagai fallback sesuai implementasi `app.py`.
- **Skor rekomendasi bukan probabilitas terkalibrasi**, kecuali notebook memang secara eksplisit melakukan kalibrasi. Gunakan skor terutama untuk mengurutkan rekomendasi.

## Menjalankan Tes

Pastikan dependensi sudah terpasang dan jalankan dari direktori proyek:

```bash
pytest -q -s test_app.py
```

Tes dapat memerlukan artefak model yang valid, bergantung pada isi `test_app.py`. Periksa hasil tes untuk memastikan API dan artefak yang digunakan kompatibel.

## Catatan

- Contoh nama produk, skor, dan kalimat tawaran pada README ini hanya ilustrasi.
- Jangan menyimpan API key atau kredensial rahasia langsung ke repositori.
- Perbarui dokumentasi ini jika kontrak endpoint atau struktur artefak berubah.
