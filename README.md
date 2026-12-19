# JajanTimes - AI Engineer

## Gambaran Proyek

JajanTimes merupakan UMKM yang melayani pelanggan secara langsung (*walk-in*) maupun secara online. Pelanggan juga datang melalui rekomendasi dari orang lain. Dalam operasionalnya, JajanTimes menggunakan beberapa kanal digital, termasuk WhatsApp, Linktree, ShopeeFood, dan GrabFood.

Komponen AI pada proyek ini memiliki dua fokus yang berbeda:

1. **Chatbot layanan pelanggan berbasis Retrieval-Augmented Generation (RAG)** untuk membantu menjawab pertanyaan pelanggan berdasarkan informasi usaha yang tersedia.
2. **Model rekomendasi menu/produk untuk kasir** untuk memberikan saran produk yang mungkin relevan berdasarkan kombinasi produk yang sedang dibeli pelanggan.

Kedua komponen tersebut menyelesaikan masalah yang berbeda dan tidak boleh dianggap sebagai satu model yang sama.

## Latar Belakang Permasalahan UMKM

Berdasarkan informasi awal yang disampaikan mengenai operasional JajanTimes, terdapat beberapa tantangan yang relevan untuk pengembangan solusi digital:

- **Respons pertanyaan online dapat terlambat.** Ketika staf sedang sibuk melayani pelanggan atau pesanan, pertanyaan yang masuk melalui kanal online dapat membutuhkan waktu lebih lama untuk dijawab.
- **Informasi produk perlu mudah diakses.** Pelanggan dapat membutuhkan informasi menu, harga, ketersediaan, cara pemesanan, dan informasi usaha lainnya.
- **Kapasitas staf terbatas.** Pengelolaan beberapa kanal penjualan online belum dapat dilakukan secara optimal karena keterbatasan tenaga.
- **Pencatatan keuangan masih manual.** Pemasukan dan pengeluaran dicatat secara manual. Riwayat percakapan WhatsApp dan mutasi bank tersedia, tetapi belum dimanfaatkan secara operasional untuk analisis.
- **Peluang membantu proses pemilihan produk di kasir.** Model rekomendasi dikembangkan sebagai prototipe untuk memberikan saran produk berdasarkan produk yang telah dipilih pelanggan. Efektivitasnya dalam operasional nyata tetap perlu diuji.

Permasalahan di atas merupakan konteks pengembangan solusi. Tidak semua masalah tersebut diselesaikan oleh model AI dalam repository ini.

## Tujuan Pengembangan

Pengembangan komponen AI ini bertujuan untuk:

- Membantu pelanggan mendapatkan informasi usaha melalui jawaban otomatis yang mengacu pada sumber informasi yang tersedia.
- Membantu kasir memperoleh saran produk tambahan berdasarkan kombinasi produk dalam transaksi.
- Menyediakan prototipe yang dapat dievaluasi sebelum digunakan dalam operasional UMKM.
- Menghindari jawaban atau rekomendasi yang disajikan seolah-olah merupakan fakta apabila tidak didukung oleh data yang tersedia.

## Komponen 1 - Chatbot Layanan Pelanggan Berbasis RAG

### Permasalahan yang ditangani

Pelanggan dapat menanyakan informasi mengenai menu, harga, ketersediaan produk, pemesanan, serta pertanyaan umum tentang usaha. Ketika staf sedang sibuk, menjawab pertanyaan berulang satu per satu dapat menambah beban pelayanan.

### Pendekatan

Chatbot menggunakan pendekatan **Retrieval-Augmented Generation (RAG)**. Sistem mengambil informasi yang relevan dari basis pengetahuan terlebih dahulu, kemudian menggunakan informasi tersebut sebagai konteks untuk menyusun jawaban.

Klasifikasi *intent* dapat digunakan untuk mengenali jenis pertanyaan, misalnya pertanyaan menu, perbandingan produk, pemesanan, keluhan, atau pertanyaan lain yang telah ditentukan dalam dataset.

### Batasan dan prinsip jawaban

- Jawaban harus berdasarkan informasi yang tersedia dalam sumber pengetahuan.
- Chatbot tidak boleh mengarang nama menu, harga, stok, atau kebijakan usaha.
- Informasi yang belum tersedia atau belum dapat dipastikan perlu disampaikan secara transparan dan, bila diperlukan, diarahkan kepada admin.
- Pertanyaan di luar konteks usaha perlu ditangani dengan respons yang sesuai, bukan dijawab seolah-olah chatbot memiliki informasi tersebut.
- Integrasi langsung ke WhatsApp tidak diasumsikan sebagai fitur yang sudah tersedia dalam MVP.

### Informasi yang perlu didokumentasikan saat implementasi final

- Sumber dokumen atau data pengetahuan yang digunakan.
- Model embedding dan model generatif yang benar-benar digunakan.
- Vector database dan database operasional yang digunakan.
- Cara menjalankan API dan antarmuka chatbot.
- Hasil pengujian relevansi jawaban, pertanyaan di luar konteks, dan penanganan informasi yang tidak tersedia.

## Komponen 2 — Model Rekomendasi Menu/Produk untuk Kasir

### Permasalahan yang ditangani

Saat transaksi berlangsung, kasir dapat membutuhkan referensi produk lain yang relevan dengan produk yang sudah dipilih pelanggan. Model rekomendasi dibuat untuk menghasilkan kandidat produk tambahan berdasarkan kombinasi produk dalam keranjang transaksi.

Model ini merupakan alat bantu rekomendasi. Model tidak menggantikan keputusan pelanggan maupun kasir dan tidak menjamin bahwa pelanggan akan membeli produk yang disarankan.

### Pendekatan model

Prototipe rekomendasi mengevaluasi pendekatan berbasis *multi-hot basket* dan membandingkannya dengan baseline, seperti popularitas produk berdasarkan periode dan pendekatan asosiasi produk.

Pada representasi *multi-hot*, setiap produk direpresentasikan sebagai penanda apakah produk tersebut ada atau tidak ada dalam keranjang transaksi. Model menggunakan kombinasi produk yang telah dipilih sebagai konteks untuk menyusun rekomendasi.

Evaluasi yang telah dilakukan mencakup metrik **Hit@3**, **Recall@3**, dan **NDCG@3** dengan skema *leave-one-date-out*. Metrik tersebut digunakan untuk menilai apakah produk yang relevan muncul dalam daftar rekomendasi dan seberapa baik posisi rekomendasi tersebut.

### API model rekomendasi

Implementasi API prototipe menyediakan endpoint berikut:

| Endpoint | Fungsi |
|---|---|
| `GET /health` | Memeriksa status layanan dan informasi ringkas model. |
| `GET /products` | Mengambil daftar produk yang dikenal oleh model. |
| `POST /recommend` | Menghasilkan rekomendasi berdasarkan produk dalam keranjang dan dapat menyertakan kalimat penawaran untuk kasir. |

Periksa implementasi dan dokumentasi API terbaru sebelum menggunakan endpoint tersebut pada deployment lain.

### Data dan batasan

- File eksperimen mencakup dataset penjualan sintetis, antara lain `DS_Studi Kasus_JajanTimes_v2 - Combined Dataset.csv` dan `Dataset_AI_Question.txt`.
- Karena dataset tersebut bersifat sintetis, hasil evaluasi tidak otomatis membuktikan peningkatan penjualan atau kinerja yang sama pada transaksi nyata JajanTimes.
- Hasil rekomendasi dipengaruhi oleh kualitas data dan pola transaksi yang direpresentasikan.
- Pada implementasi serving yang didokumentasikan saat ini, input utama rekomendasi adalah isi keranjang (*basket*). Informasi periode dan tipe pelanggan belum digunakan oleh jalur serving tersebut.
- Rekomendasi perlu dievaluasi kembali dengan data transaksi aktual yang telah divalidasi sebelum dijadikan dasar keputusan operasional.

## Evaluasi dan Pengujian

Pengujian kedua komponen perlu dilakukan secara terpisah karena tujuan dan metriknya berbeda.

### Chatbot RAG

Pengujian sebaiknya mencakup:
- Ketepatan jawaban terhadap sumber informasi usaha.
- Relevansi dokumen yang diambil oleh proses retrieval.
- Penanganan pertanyaan yang informasinya tidak tersedia.
- Penolakan atau pengalihan pertanyaan di luar konteks.
- Penanganan pertanyaan menu, perbandingan produk, pemesanan, dan keluhan sesuai cakupan yang telah ditentukan.

### Model rekomendasi

Pengujian mencakup perbandingan dengan baseline serta metrik ranking seperti Hit@3, Recall@3, dan NDCG@3. Angka evaluasi perlu disertai penjelasan dataset, metode pembagian data, dan kondisi pengujian agar tidak ditafsirkan sebagai jaminan hasil pada transaksi nyata.

## Batasan Ruang Lingkup

Proyek ini merupakan pengembangan prototipe AI untuk mendukung pelayanan pelanggan dan proses rekomendasi di kasir. Pengembangan model saja tidak berarti seluruh alur operasional UMKM telah terintegrasi secara otomatis.

Ketersediaan menu, harga, stok, kebijakan usaha, kanal pemesanan, dan integrasi dengan sistem kasir harus mengikuti data serta fitur yang benar-benar telah dikonfirmasi dan diimplementasikan. Jangan menganggap fitur yang masih berupa rencana sebagai fitur yang sudah tersedia.

## Struktur Repository

Sesuaikan struktur berikut dengan susunan file aktual repository:

```text
repository/
├── README.md
├── jajantimes-chatbot/
├── jajantimes_intent_classifier/
└── sistem-rekomendasi-kasir/
```

Nama direktori di atas hanya contoh dokumentasi. Ubah agar sesuai dengan struktur repository yang benar-benar digunakan.

## Catatan Pengembangan Lanjutan

1. Validasi dan perbarui informasi usaha bersama pihak JajanTimes sebelum menjadikannya sumber jawaban chatbot.
2. Evaluasi chatbot menggunakan pertanyaan yang mewakili kebutuhan pelanggan serta pertanyaan di luar konteks.
3. Validasi model rekomendasi menggunakan data transaksi nyata yang penggunaannya telah disetujui, jika tersedia.
4. Dokumentasikan versi model, dataset, konfigurasi, metrik evaluasi, dan keterbatasan setiap eksperimen.
5. Pisahkan dengan jelas fitur yang telah berjalan, fitur yang sedang dikembangkan, dan fitur yang masih berupa rencana.

---
