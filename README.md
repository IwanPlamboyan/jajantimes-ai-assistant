# JajanTimes AI Assistant

**Asisten Pelayanan Pelanggan Berbasis AI untuk UMKM JajanTimes**

Proyek ini dikembangkan sebagai bagian dari capstone program Dicoding ASAH 2026. Tujuannya adalah menerapkan teknologi kecerdasan buatan (*Artificial Intelligence*) untuk membantu mengatasi tantangan pelayanan pelanggan pada UMKM JajanTimes.

## Struktur Repository dan Branch Learning Path

Repository ini digunakan bersama oleh anggota tim dari tiga *learning path*. Agar pekerjaan setiap bidang terorganisasi, masing-masing learning path memiliki branch tersendiri.

| Branch | Learning Path | Fokus Pekerjaan |
|---|---|---|
| `AE` | AI Engineer | Pengembangan model AI, chatbot berbasis Retrieval-Augmented Generation (RAG), klasifikasi intent, dan evaluasi model. |
| `DS` | Data Science | Pengolahan dan eksplorasi data, analisis, serta pemodelan yang mendukung kebutuhan proyek. |
| `FS` | Fullstack Developer | Pengembangan frontend dan backend aplikasi serta integrasi API dengan model AI. |

### Cara Membuka Branch Learning Path

1. Buka repository JajanTimes AI Assistant di GitHub.
2. Klik menu pemilihan branch, yang biasanya menampilkan nama branch aktif seperti `main`.
3. Pilih branch `AE`, `DS`, atau `FS` sesuai learning path yang ingin dilihat.
4. Baca README dan direktori yang tersedia pada branch tersebut untuk mengetahui implementasi serta progres pekerjaannya.

**Catatan:** Isi setiap branch dapat berbeda sesuai tanggung jawab dan progres masing-masing learning path. Perubahan dan integrasi antartim dilakukan melalui koordinasi tim.

## Latar Belakang

JajanTimes merupakan UMKM yang melayani pelanggan melalui pembelian langsung maupun kanal online. Dalam kegiatan operasionalnya, pelayanan pelanggan dapat menghadapi kendala ketika pertanyaan mengenai menu, harga, ketersediaan produk, atau pemesanan datang bersamaan dengan aktivitas operasional lainnya.

Informasi produk yang tersebar di beberapa kanal juga dapat membuat pelanggan perlu menghubungi pengelola untuk memperoleh jawaban. Kondisi tersebut berpotensi memperlambat respons dan menambah beban kerja pengelola.

Oleh karena itu, diperlukan solusi yang dapat membantu memberikan informasi kepada pelanggan secara lebih terstruktur, konsisten, dan efisien, tanpa menghilangkan peran pengelola dalam menangani pertanyaan yang membutuhkan konfirmasi atau keputusan langsung.

## Permasalahan yang Ingin Diselesaikan

Beberapa permasalahan yang menjadi dasar pengembangan proyek ini adalah:

1. **Respons pelayanan pelanggan membutuhkan waktu.** Pertanyaan pelanggan dapat datang ketika pengelola sedang sibuk melayani pesanan atau menjalankan kegiatan operasional.
2. **Informasi produk perlu disampaikan secara konsisten.** Pelanggan dapat menanyakan menu, harga, deskripsi, atau informasi produk lainnya.
3. **Pertanyaan pelanggan memiliki jenis yang beragam.** Pertanyaan tentang produk, pemesanan, keluhan, dan topik lain membutuhkan penanganan yang berbeda.
4. **Pertanyaan tertentu membutuhkan penanganan manusia.** Informasi yang belum tersedia atau keluhan khusus perlu diarahkan kepada pengelola, bukan dijawab dengan asumsi oleh sistem.
5. **Chatbot perlu dibatasi pada konteks usaha.** Sistem harus mampu mengenali pertanyaan di luar cakupan informasi JajanTimes dan memberikan respons yang sesuai.

## Solusi yang Diusulkan

Proyek ini mengusulkan pengembangan asisten pelayanan pelanggan berbasis AI yang dapat membantu menjawab pertanyaan pelanggan berdasarkan informasi usaha yang tersedia.

Solusi yang direncanakan mencakup beberapa kemampuan berikut:

- **Chatbot berbasis RAG.** Mengambil informasi yang relevan dari sumber pengetahuan JajanTimes sebelum menyusun jawaban.
- **Klasifikasi intent.** Mengenali jenis pertanyaan pelanggan, misalnya pertanyaan tentang menu, perbandingan produk, pemesanan, atau keluhan.
- **Jawaban berdasarkan sumber informasi.** Mengupayakan agar jawaban chatbot sesuai dengan data yang tersedia dan menghindari pembuatan informasi yang tidak terverifikasi.
- **Eskalasi ke pengelola.** Mengarahkan pertanyaan yang tidak dapat dijawab dengan yakin atau memerlukan tindakan manusia kepada pengelola.
- **Penanganan pertanyaan di luar konteks.** Memberikan penolakan atau arahan yang sopan ketika pertanyaan tidak berkaitan dengan layanan JajanTimes.
- **Integrasi melalui API.** Menyediakan antarmuka layanan agar kemampuan AI dapat diintegrasikan dengan aplikasi yang dikembangkan bersama tim.

Rincian fitur akhir mengikuti hasil validasi kebutuhan UMKM dan kesepakatan integrasi antarlearning path.

## Tujuan Pengembangan Model AI

Pengembangan AI dalam proyek ini bertujuan untuk:

1. Membantu pelanggan memperoleh informasi terkait produk dan layanan JajanTimes.
2. Mengembangkan chatbot yang menggunakan sumber pengetahuan usaha sebagai dasar penyusunan jawaban.
3. Mengelompokkan pertanyaan pelanggan berdasarkan intent agar dapat ditangani dengan tepat.
4. Mengurangi risiko jawaban yang tidak sesuai dengan informasi yang tersedia.
5. Menangani pertanyaan di luar konteks dan pertanyaan yang membutuhkan konfirmasi pengelola secara tepat.
6. Mengevaluasi model atau konfigurasi yang digunakan berdasarkan metrik dan skenario pengujian yang relevan.
7. Menyediakan API yang dapat diintegrasikan dengan aplikasi oleh tim Fullstack Developer.

## Ruang Lingkup Proyek

Pengembangan dilakukan secara kolaboratif oleh tiga learning path dengan ruang lingkup umum berikut.

### AI Engineer (AE)

Fokus pada pengembangan komponen AI, antara lain:

- Pengembangan chatbot berbasis RAG.
- Penyusunan dan pengelolaan sumber pengetahuan yang digunakan chatbot.
- Klasifikasi intent pertanyaan pelanggan.
- Perancangan prompt dan mekanisme pembatasan jawaban.
- Pengujian pertanyaan di luar konteks dan skenario eskalasi.
- Evaluasi model atau konfigurasi serta dokumentasi hasilnya.
- Penyediaan endpoint API dan dokumentasi kontrak API untuk integrasi.

### Data Science (DS)

Fokus pada pekerjaan data yang mendukung kebutuhan proyek, antara lain:

- Memahami dan menyiapkan data yang relevan.
- Melakukan eksplorasi serta analisis data.
- Mengembangkan pemodelan atau analisis sesuai kebutuhan yang telah disepakati tim.
- Mengevaluasi hasil dan mendokumentasikan temuan.

### Fullstack Developer (FS)

Fokus pada pengembangan aplikasi dan integrasi, antara lain:

- Mengembangkan antarmuka aplikasi sesuai kebutuhan pengguna.
- Mengembangkan backend aplikasi.
- Mengintegrasikan aplikasi dengan API AI.
- Menangani alur komunikasi antara antarmuka, backend, dan layanan AI.
- Melakukan pengujian serta memperbaiki masalah integrasi.

Rincian implementasi setiap bidang dapat berkembang berdasarkan validasi kebutuhan UMKM, hasil diskusi tim, dan target MVP.

## Pengujian dan Evaluasi

Pengujian dilakukan untuk memastikan bahwa sistem dapat bekerja sesuai ruang lingkup yang telah disepakati. Evaluasi komponen AI dapat mencakup:

- Pengujian klasifikasi intent menggunakan data uji yang sesuai.
- Pengujian relevansi jawaban chatbot terhadap informasi sumber.
- Pengujian pertanyaan yang informasinya tidak tersedia.
- Pengujian pertanyaan di luar konteks usaha.
- Pengujian alur eskalasi untuk pertanyaan atau keluhan yang membutuhkan pengelola.
- Perbandingan minimal dua model atau konfigurasi dengan metrik yang sama apabila relevan dengan komponen yang dievaluasi.
- Pengujian integrasi API bersama tim Fullstack Developer.

Hasil pengujian, metrik, keterbatasan, dan alasan pemilihan model atau konfigurasi didokumentasikan berdasarkan hasil eksperimen yang benar-benar dijalankan.

## Teknologi

Teknologi yang digunakan mengikuti implementasi aktual pada masing-masing branch. Komponen yang direncanakan dalam pengembangan AI mencakup teknologi untuk pemrosesan bahasa alami, retrieval informasi, model generatif, layanan API, serta pengujian dan evaluasi.

Untuk memastikan dokumentasi tetap akurat, detail versi pustaka, layanan eksternal, konfigurasi, dan cara menjalankan aplikasi sebaiknya dicantumkan pada README teknis di branch terkait setelah implementasinya ditetapkan.

## Status Proyek

Proyek dikembangkan secara kolaboratif sebagai bagian dari capstone Dicoding ASAH 2026. Fitur, integrasi, dan hasil evaluasi dapat berubah seiring proses validasi kebutuhan UMKM, pengembangan, pengujian, dan penyempurnaan MVP.

## Penutup

JajanTimes AI Assistant diharapkan dapat menjadi solusi pendukung pelayanan pelanggan bagi UMKM JajanTimes melalui pemanfaatan AI yang terarah dan bertanggung jawab. Sistem dirancang untuk membantu menjawab pertanyaan berdasarkan informasi yang tersedia, mengenali batas kemampuannya, serta mengarahkan kasus tertentu kepada pengelola.

Keberhasilan proyek tidak hanya ditentukan oleh kemampuan model AI, tetapi juga oleh kualitas data, pengujian, integrasi aplikasi, dan kolaborasi antara AI Engineer, Data Science, serta Fullstack Developer.

---

**Program:** Dicoding ASAH 2026  
**Proyek:** JajanTimes AI Assistant  
**Jenis proyek:** Capstone project  
**Fokus:** Asisten pelayanan pelanggan berbasis AI untuk UMKM
