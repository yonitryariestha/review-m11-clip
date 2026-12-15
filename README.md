# Mencari foto kegiatan kampus dengan deskripsi teks

## 1. Permasalahan

Misalnya, panitia membutuhkan foto penyerahan sertifikat untuk laporan kegiatan. Folder dokumentasi berisi ratusan berkas bernama seperti `IMG_0124.jpg`. Tanggal foto membantu mempersempit pencarian, tetapi panitia masih perlu membuka banyak gambar untuk menemukan momen yang tepat. Saya ingin menguji apakah kalimat seperti “dua orang memegang sertifikat di atas panggung” bisa langsung menghasilkan beberapa kandidat foto.

**Jenis data** · Gambar dan teks

## 2. Referensi

**Ulasan M11 · Learning Transferable Visual Models From Natural Language Supervision**  
Alec Radford dkk. · ICML 2021 · [Artikel](https://proceedings.mlr.press/v139/radford21a.html) · [Kode CLIP](https://github.com/openai/CLIP) · [Notebook Colab](https://colab.research.google.com/github/openai/CLIP/blob/main/notebooks/Interacting_with_CLIP.ipynb)

## 3. Metode

CLIP menggunakan pendekatan **deep learning** untuk mencocokkan gambar dan teks. Radford dkk. melatih CLIP dengan 400 juta pasangan gambar dan teks. Dalam satu kelompok data latihan, model belajar memberi skor lebih tinggi pada pasangan yang sesuai dibandingkan pasangan lain. Ada dua bagian yang bekerja bersama. Satu mengubah gambar menjadi deretan angka yang mewakili isi visualnya, satu lagi melakukan hal serupa untuk teks. Kedua hasil itu dapat dibandingkan dalam ruang yang sama.

## 4. Alur Proses

Untuk pencarian foto, saya menggunakan alur dari [notebook resmi](https://github.com/openai/CLIP/blob/main/notebooks/Interacting_with_CLIP.ipynb). Contoh di notebook memakai model **ViT-B/32** yang sudah dilatih.

1. **Siapkan data.** Gambar dikonversi ke RGB, disesuaikan ukurannya, dipotong di tengah, lalu dinormalisasi. Deskripsi dipecah menjadi token.
2. **Hitung kemiripan.** Model menghasilkan vektor untuk setiap gambar dan deskripsi. Setelah panjang vektornya dinormalisasi, hasil perkalian titik memberi nilai kemiripan kosinus.
3. **Urutkan hasil.** Untuk satu deskripsi, baca satu baris matriks kemiripan dan urutkan foto dari skor tertinggi. Skor 0,30, misalnya, tidak berarti peluang foto benar sebesar 30%.
4. **Evaluasi.** Saya menghitung berapa kali foto target berada di urutan pertama dan berapa kali foto itu masuk tiga besar.

## 5. Kelebihan

Vektor foto dapat dihitung sekali dan disimpan. Saat panitia mengganti kata pencarian, cukup hitung vektor teks yang baru. Cara ini menarik untuk arsip yang jarang berubah tetapi sering dicari dengan istilah berbeda.

## 6. Keterbatasan

Kendala yang saya lihat ada pada detail kecil. Foto orang memegang map dan foto orang memegang sertifikat bisa terlihat hampir sama. Potongan gambar di tengah juga bisa menghilangkan benda di tepi foto. Selain itu, daftar yang diurutkan selalu punya peringkat pertama, bahkan ketika foto yang dicari tidak ada.

## 7. Insight

Karena itu, saya akan menampilkan tiga kandidat kepada panitia dan menyediakan pilihan “tidak ada yang cocok”. Bagi saya, ukuran keberhasilannya adalah berapa sering orang bisa menemukan foto yang tepat tanpa perlu membuka seluruh folder.

### Rencana uji lanjutan pada arsip kampus

Untuk uji kecil, saya akan memilih 30 foto yang boleh digunakan dan membuat 10 deskripsi. Sebelum melihat skor, dua orang menandai foto mana saja yang cocok dengan tiap deskripsi. Satu deskripsi boleh punya beberapa foto yang relevan.

| Yang diuji | Cara memeriksanya |
| --- | --- |
| Hasil teratas | Hitung berapa dari 10 pencarian yang foto pertamanya sesuai. |
| Tiga kandidat | Hitung berapa pencarian yang memuat setidaknya satu foto relevan di tiga hasil pertama. |
| Pengaruh bahasa | Bandingkan deskripsi Indonesia dan Inggris yang artinya setara, dengan kumpulan foto yang sama. |
| Foto yang tidak tersedia | Tambahkan dua pencarian terpisah untuk kegiatan yang tidak ada dalam arsip. Catat kandidat keliru yang tetap muncul. |

## 8. Uji Coba di Google Colab

Saya menjalankan bagian pencocokan gambar dan teks pada GPU T4 dengan PyTorch 2.14.1 dan CLIP ViT-B/32. Delapan foto bawaan *scikit-image* diambil dari contoh notebook. Tiap deskripsi memiliki satu foto target di antara delapan kandidat. Sebagai uji tambahan, saya menulis padanan deskripsi dalam bahasa Indonesia. Model dan kumpulan fotonya tetap sama.

| Bahasa deskripsi | Target di urutan pertama | Target di tiga besar |
| --- | ---: | ---: |
| Inggris | 8 dari 8 | 8 dari 8 |
| Indonesia | 7 dari 8 | 8 dari 8 |

Hal yang menarik terlihat pada kueri “roket di landasan peluncuran”. Foto kuda muncul di urutan pertama dengan skor 0,207, sedangkan foto roket berada di urutan ketiga. Untuk deskripsi Inggris, foto roket menempati urutan pertama dengan skor 0,303. Dalam contoh kecil ini, menampilkan tiga kandidat membuat foto yang dicari tetap terlihat.

![Keluaran Colab per gambar, skor kandidat teratas, dan peringkat target](https://github.com/user-attachments/assets/1cc703bd-132b-4b22-a62f-6e6fa5417c9f)

Delapan pasangan ini hanya contoh. Hasilnya belum cukup untuk menilai kemampuan CLIP pada bahasa Indonesia secara umum atau memperkirakan kinerjanya di arsip kampus. Pilihan kata dan awalan kalimat juga dapat memengaruhi urutan.

<details>
<summary>Catatan teknis dan cara mengulang uji</summary>

Notebook sempat berhenti dengan `FileNotFoundError` karena direktori gambar contoh `scikit-image` versi 0.25.2 belum ada. Di bagian *Setting up input images and texts*, pertahankan kamus `descriptions` dari notebook. Ganti sel yang membaca direktori dengan pemuat bawaan berikut. Untuk pasangan stereo sepeda motor, saya memakai gambar kanan.

~~~python
from skimage import data
original_images, images, texts = [], [], []
plt.figure(figsize=(16, 5))
for name, description in descriptions.items():
    pixels = data.stereo_motorcycle()[1] if name == 'motorcycle_right' else getattr(data, name)()
    image = Image.fromarray(pixels).convert('RGB')
    original_images.append(image)
    images.append(preprocess(image))
    texts.append(description)
    plt.subplot(2, 4, len(images))
    plt.imshow(image)
    plt.title(name)
    plt.axis('off')
plt.tight_layout()
~~~

Jalankan bagian *Building features* dan *Calculating cosine similarity* dari notebook asli. Setelah itu, tambahkan sel ini untuk membandingkan peringkat. Awalan pada contoh Inggris adalah “This is” dan padanannya pada contoh Indonesia adalah “Ini adalah”.

~~~python
# Uji pencarian foto dengan deskripsi Inggris dan Indonesia pada kandidat yang sama
labels = list(descriptions)
queries_id = ['sehalaman teks tentang segmentasi', 'foto wajah kucing belang',
              'potret astronaut dengan bendera Amerika', 'roket di landasan peluncuran',
              'sepeda motor merah di garasi', 'orang melihat kamera di atas tripod',
              'siluet kuda hitam putih', 'secangkir kopi di atas tatakan']
with torch.no_grad():
    q_id = model.encode_text(clip.tokenize(['Ini adalah ' + q for q in queries_id]).cuda()).float()
    q_id = q_id / q_id.norm(dim=-1, keepdim=True)
    sim_id = (q_id @ image_features.T).cpu().numpy()
print('CLIP ViT-B/32   |   8 foto scikit-image   |   cosine similarity')
print(f"{'Target':18} {'Top 1 EN':19} {'Skor EN':9} {'Top 1 ID':19} {'Skor ID':9} Peringkat target ID")
for i, label in enumerate(labels):
    en, idn = similarity[i], sim_id[i]
    pos = list((-idn).argsort()).index(i) + 1
    print(f'{label:18} {labels[en.argmax()]:19} {en.max():.3f}     {labels[idn.argmax()]:19} {idn.max():.3f}     {pos}')
for lang, mat in [('EN', similarity), ('ID', sim_id)]:
    ranks = [list((-row).argsort()).index(i) + 1 for i,row in enumerate(mat)]
    print(lang, ' | Top-1:', sum(r <= 1 for r in ranks), '/ 8    | Top-3:', sum(r <= 3 for r in ranks), '/ 8')
~~~

</details>

## 9. Sumber

- Radford, A., dkk. (2021). [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html). *Proceedings of the 38th International Conference on Machine Learning*, 139, 8748–8763.
- OpenAI. [Repositori CLIP](https://github.com/openai/CLIP) dan [Interacting with CLIP](https://github.com/openai/CLIP/blob/main/notebooks/Interacting_with_CLIP.ipynb).
