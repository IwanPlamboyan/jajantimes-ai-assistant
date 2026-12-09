# Serving: API Rekomendasi Kasir JajanTimes

API ini menyediakan rekomendasi produk tambahan berdasarkan produk yang sudah dimasukkan ke keranjang kasir. Model rekomendasi menggunakan artefak hasil pelatihan notebook, sedangkan Gemini (opsional) hanya digunakan untuk menyusun kalimat tawaran.

## Struktur Proyek

```text
app.py                 # FastAPI: /, /recommend, /products, /health
index.html             # Antarmuka kasir berbasis web
test_app.py            # Tes otomatis API
requirements.txt       # Dependensi Python
artifacts/
├── mlp.pt              # Bobot model rekomendasi
└── meta.json           # Metadata model, termasuk vocabulary produk
```

Folder `artifacts/` harus berasal dari proses pelatihan notebook yang sesuai dengan implementasi `app.py`. Jika menjalankan notebook sendiri, gunakan artefak hasil notebook tersebut dan pastikan struktur serta arsitektur modelnya kompatibel. Jangan mengganti artefak dengan file dari model atau versi notebook yang berbeda tanpa memeriksa kompatibilitasnya.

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
