import os
import re
from typing import List
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

factory = StemmerFactory()
stemmer = factory.create_stemmer()

STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan",
    "atau", "sebagai", "itu", "ini", "adalah", "karena", "oleh",
    "akan", "dapat", "dalam", "sudah", "tidak", "bisa", "jika",
    "harus", "dalam", "agar", "sebuah"
}

def clean(text: str) -> str:
    text = text.lower()                       
    text = re.sub(r"\d+", " ", text)          
    text = re.sub(r"[^a-z\s]", " ", text)     
    text = re.sub(r"\s+", " ", text).strip()  
    return text

def tokenize(text: str) -> List[str]:
    return text.split()

def remove_stopwords(tokens: List[str]) -> List[str]:
    return [t for t in tokens if t not in STOPWORDS]


def stem(tokens: List[str]) -> List[str]:
    return [stemmer.stem(t) for t in tokens]


def preprocess_text(text: str) -> str:
    cleaned = clean(text)
    tokens = tokenize(cleaned)
    filtered = remove_stopwords(tokens)
    stemmed = stem(filtered)
    return " ".join(stemmed)


def preprocess_folder(input_dir="data/raw", output_dir="data/processed"):
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(input_dir):
        if fname.endswith(".txt"):
            path_in = os.path.join(input_dir, fname)
            path_out = os.path.join(output_dir, fname)
            with open(path_in, "r", encoding="utf-8", errors="ignore") as f:
                raw_text = f.read()
            processed_text = preprocess_text(raw_text)
            with open(path_out, "w", encoding="utf-8") as f:
                f.write(processed_text)
            print(f"{fname} selesai diproses → {path_out}")

if __name__ == "__main__":
    print("=== Preprocessing Seluruh Dokumen ===")
    input_dir = "../data/raw"
    output_dir = "../data/processed"

    preprocess_folder(input_dir, output_dir)
    print("Semua dokumen selesai diproses.")
