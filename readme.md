file: preprocess.py
Deskripsi: Melakukan pembersihan teks (case-folding, tokenisasi, stopword removal, stemming)
Usage examples:
    python preprocessing.py

file: boolean_ir.py
Deskripsi: Implementasi Boolean Retrieval sederhana.
Contoh:
    "ktp AND hilang"
    "akta OR kk"
    "kk AND NOT pindah"
Usage examples:
    masuk ke folder src
    python boolean_ir.py

file: vector_ir.py
Deskripsi: Implementasi Vector Space Model (TF-IDF + Cosine Similarity)
Usage examples:
    masuk ke folder src
    python vsm_ir.py


file: search_engine.py
CLI orchestrator untuk Boolean / VSM retrieval dengan beberapa skema bobot.
Usage examples:
    python src/search_engine.py --model boolean --k 5 --query "akta OR kia"
    python src/search_engine.py --model vsm --k 5 --query "ktp hilang"
    python src/search_engine.py --model boolean --k 10 --query "akta"

file: eval.py 
deskripsi: Evaluasi performa sistem IR
Menampilkan Precision, MAP, dan nDCG untuk beberapa skema pembobotan (TF-IDF, Sublinear, BM25)
Usage examples:
    python src/eval.py

------------------------------------------------------------------------------------------------------------

App/chatbot.py
Mini RAG (Retrieval-Augmented Generation) berbasis VSM dan generator template.
Usage example:
    python App/chatbot.py --query "bagaimana cara membuat e ktp"


# TF-IDF
python src/search_engine.py --model vsm --weight tfidf --k 5 --query "ktp hilang"

# TF-IDF Sublinear
python src/search_engine.py --model vsm --weight tfidf_sublinear --k 5 --query "ktp hilang"

# BM25 (bonus)
python src/search_engine.py --model vsm --weight bm25 --k 5 --query "ktp hilang"

================================================================================================

cara run di google colab
pastikan sudah upload file ipynb di google colab

1. Klik ikon folder (File Explorer) di panel kiri Colab
2. Navigasi ke folder 'data/raw'
3. Unggah semua file dokumen (.txt) asli ke dalam folder 'data/raw'
4. Setelah selesai mengunggah, jalankan sel kode di bawah


