FireHull-ML
Kelompok 6

FireHull-ML adalah aplikasi analisis dan klasifikasi biner Fire dan Non-fire di Borneo menggunakan SVM dan LVQ2.1. SVM memakai SVC dari scikit-learn. LVQ2.1 dibuat manual dengan NumPy tanpa model LVQ siap pakai. Dataset berasal dari NASA FIRMS VIIRS. Convex Hull digunakan sebagai visualisasi historis, bukan sebagai fitur ML.

Cara menjalankan

Ekstrak ZIP dan buka folder FireHull_ML. Gunakan Python 3.11 atau 3.12. Pada Windows, klik run.bat. Untuk menjalankan dari terminal, gunakan perintah berikut dari folder FireHull_ML:

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

Buka http://localhost:8501. Pilih konfigurasi di sidebar dan klik Latih dan bandingkan model. Setiap perubahan parameter training memerlukan training ulang. Peta planar dapat digunakan offline setelah dependensi terpasang. OpenTopoMap membutuhkan internet. Tema dapat diubah melalui pengaturan Streamlit.

Konfigurasi default

Periode mengikuti data bawaan: 29 Oktober 2025 sampai 29 Oktober 2026. Filter daratan utama Borneo aktif. Target sampel 5.000 Fire dan 5.000 Non-fire, buffer 5 km, seed 42, stratified split 70:30. Empat fitur model adalah latitude, longitude, season_sin, dan season_cos. StandardScaler dipasang hanya pada training. SVM menggunakan RBF, C=1, gamma=scale. LVQ2.1 menggunakan Euclidean, 5 prototipe per kelas, 30 epoch, learning rate 0,05 dan relative window 0,2. Minkowski memakai p=3 jika dipilih; p dapat diubah dari 1 sampai 5.

Metode LVQ2.1

Prototipe awal diambil secara acak dari data training masing-masing kelas. Tidak ada pretraining atau varian LVQ lain. Untuk setiap sampel, hitung jarak terhadap seluruh prototipe. Winner adalah indeks dengan jarak terkecil (D1) dan runner-up adalah indeks dengan jarak kedua terkecil (D2). Pilihan jarak berlaku untuk training, prediksi dan skor ROC-AUC.

Euclidean: sqrt(sum((x-w)^2))
Manhattan: sum(abs(x-w))
Minkowski: sum(abs(x-w)^p)^(1/p), p >= 1

Relative window: R = abs(D1-D2)/(D1+D2). Jika D1+D2 = 0, update dilewati. Jika dua prototipe berbeda kelas, satu kelas sama dengan label data, dan R < window, keduanya diperbarui. Toleransi numerik 1e-12 digunakan pada batas window untuk menghindari update akibat kesalahan pembulatan. Prototipe benar: w + alpha*(x-w). Prototipe salah: w - alpha*(x-w). Learning rate turun linear sampai 5% nilai awal. Prediksi memakai prototipe terdekat, tanpa update. Skor LVQ2.1 adalah jarak minimum ke kelas 0 dikurangi jarak minimum ke kelas 1, bukan probabilitas. Manhattan dan Minkowski merupakan adaptasi metrik LVQ2.1 dengan aturan update yang sama. p=1 identik dengan Manhattan, p=2 dengan Euclidean.

Menu aplikasi

Peta historis: deteksi historis, QuickHull, luas, perimeter dan CSV data.
Sampel & fitur: distribusi kelas, split, fitur dan CSV sampel.
Evaluasi model: accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC, waktu training dan prediksi.
Analisis LVQ2.1: riwayat training, jumlah pasangan yang diperbarui atau dilewati, contoh aktual D1/D2, relative window, bobot sebelum dan sesudah, serta prototipe awal dan akhir.
Peta klasifikasi: klasifikasi grid dan koordinat tunggal.
Metodologi: rumus dan batas interpretasi.

Struktur aplikasi

app.py: antarmuka dan integrasi.
data.py: pembacaan dataset, preprocessing, filter, KDTree, sampling, fitur musiman.
models.py: tiga metrik jarak, LVQ2.1 manual, SVM, split, standardisasi, evaluasi.
visual.py: peta dan grafik.
geometri.py: perhitungan geometri historis.
test.py: pengujian backend dan grafik.
FireHull_ML_3Cell.ipynb: eksperimen Jupyter tanpa GUI, menggunakan modul yang sama. Jalankan dari folder FireHull_ML.
hasil_uji_default.csv: pengukuran konfigurasi default.
hasil_uji_manhattan.csv dan hasil_uji_minkowski.csv: pengukuran metrik Manhattan dan Minkowski.
data/: ZIP NASA FIRMS asli, GeoJSON batas daratan dan lisensi.
requirements.txt, run.bat, run.sh: dependensi dan launcher.
.streamlit/config.toml: konfigurasi tampilan.

Hasil evaluasi

Dataset mentah 321.611 rekaman; setelah filter default 317.645. Sampel akhir 10.000; training 7.000 dan testing 3.000. Accuracy pada konfigurasi yang sama selain metrik jarak: SVM 94,10%; LVQ2.1 Euclidean 90,20%; Manhattan 74,63%; Minkowski p=3 84,60%. Ini hasil pengukuran, bukan target atau angka yang diprogram ke GUI. Hasil dapat berbeda jika parameter atau lingkungan komputasi berubah. Waktu prediksi mengukur seluruh test set. Untuk mengulang pengujian jalankan python test.py. Pengujian backend mencakup rumus jarak, pembaruan prototipe, evaluasi, peta dan hull. Tampilan tile bergantung pada koneksi dan ketersediaan layanan OpenTopoMap.

Batas penelitian

Fire adalah deteksi anomali termal, bukan selalu kejadian kebakaran unik. Non-fire adalah pseudo-absence acak, bukan label bebas kebakaran yang terverifikasi. Buffer menggunakan KDTree terhadap seluruh deteksi dalam periode terpilih dan pendekatan jarak planar dalam km, bukan jarak fitur LVQ. Pembagian acak dapat menghasilkan evaluasi optimistis karena kedekatan spasial/temporal dan cara pembentukan label. Model belum menguji generalisasi ke periode atau wilayah baru; tuning seharusnya menggunakan validasi training, bukan test set. Model tidak memakai cuaca, vegetasi, FRP atau topografi sebagai fitur. Grid prediksi adalah klasifikasi pola lokasi dan musim, bukan ramalan kebakaran atau probabilitas risiko nyata. Hull bukan luas terbakar. Rentang pengamatan mengikuti data yang tersedia.

Kelompok 6

S1 Kecerdasan Artifisial, Universitas Negeri Surabaya.

Abiyyu Syauqi Admaja
Integrasi sistem, evaluasi model & LVQ2.1 Euclidean
Koordinasi tim dan perancangan alur aplikasi, integrasi preprocessing dengan SVM dan LVQ2.1, stratified split 70:30 dan standardisasi, kontribusi implementasi serta validasi LVQ2.1 dengan jarak Euclidean, pengujian winner dan runner-up serta relative window, evaluasi metrik dan waktu komputasi, pengujian sistem, analisis perbandingan model dan dokumentasi.

Fahmi Bima Yudhistira
Data preprocessing & feature engineering
Pembacaan dan penggabungan NASA FIRMS, cleaning, deduplikasi, filter spasial dan temporal, sampling Fire, pembentukan Non-fire dengan KDTree dan buffer, serta pembentukan fitur spasial dan musiman.

Ilmanza Nafis Adidarma
Support Vector Machine
Implementasi SVM dengan SVC, konfigurasi kernel RBF, Linear, Polynomial dan Sigmoid, pengaturan C dan gamma, serta training dan prediksi SVM.

Brilian Nur Muhammad
Learning Vector Quantization 2.1
Implementasi manual LVQ2.1, inisialisasi prototipe, winner dan runner-up, relative window, pembaruan bobot dan learning rate, perhitungan jarak Manhattan dan Minkowski, serta pengujian prediksi LVQ2.1.

Evans Lordy Arrow Sarumaha
GUI & geospatial visualization
Pengembangan antarmuka Streamlit, panel konfigurasi, visualisasi hotspot dan Convex Hull historis, grafik evaluasi, peta klasifikasi dan ekspor hasil.

Sumber

NASA FIRMS VIIRS: https://firms.modaps.eosdis.nasa.gov/
Batas daratan GSHHS: lisensi tersedia di data/.
OpenTopoMap: OpenStreetMap contributors, SRTM, OpenTopoMap (CC BY-SA 3.0).


Deploy Streamlit Community Cloud

Unggah isi folder ini ke root repository GitHub. Hubungkan repository di https://share.streamlit.io/, pilih branch main, main file app.py, dan Python 3.12. Pilih visibilitas public jika aplikasi ingin dibagikan secara umum. Periksa izin publikasi tim dan data sebelum mengunggah.
