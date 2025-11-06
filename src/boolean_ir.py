import os
import numpy as np
from typing import List, Dict, Set
from collections import defaultdict

def load_processed_docs(folder_path: str) -> Dict[str, str]:
    docs = {}
    for fname in sorted(os.listdir(folder_path)):
        if fname.endswith(".txt"):
            path = os.path.join(folder_path, fname)
            with open(path, "r", encoding="utf-8") as f:
                docs[fname] = f.read()
    return docs

def build_vocabulary(docs: Dict[str, str]) -> List[str]:
    vocab = set()
    for text in docs.values():
        vocab.update(text.split())
    return sorted(vocab)

SYNONYM_MAP = {
    "pindah": ["domisili", "mutasi"],
    "akta": ["akte"],
    "ktp": ["kartu", "identitas"]
}

def normalize_terms(tokens):
    normalized = set(tokens)
    for key, values in SYNONYM_MAP.items():
        for val in values:
            if val in tokens:
                normalized.add(key)
    return normalized

def build_inverted_index(docs: Dict[str, str]) -> Dict[str, List[str]]:
    inverted = defaultdict(list)
    for doc_id, text in docs.items():
        terms = normalize_terms(text.split())

        for term in terms:
            inverted[term].append(doc_id)
    return dict(inverted)

def build_incidence_matrix(vocab: List[str], docs: Dict[str, str]) -> np.ndarray:
    matrix = np.zeros((len(docs), len(vocab)), dtype=int)
    for i, text in enumerate(docs.values()):
        tokens = set(text.split())
        for j, term in enumerate(vocab):
            if term in tokens:
                matrix[i, j] = 1
    return matrix

def boolean_search(query: str, inverted_index: Dict[str, List[str]], all_docs: Set[str]) -> Set[str]:

    tokens = query.lower().split()
    result = set()

    def get_postings(term):
        return set(inverted_index.get(term, []))

    i = 0
    while i < len(tokens):
        token = tokens[i]

        if token == "not":
            term = tokens[i + 1]
            postings = all_docs - get_postings(term)
            result = postings if not result else result & postings
            i += 2
        elif token == "and":
            term = tokens[i + 1]
            result = result & get_postings(term)
            i += 2
        elif token == "or":
            term = tokens[i + 1]
            result = result | get_postings(term)
            i += 2
        else:
            # Token pertama (term awal)
            result = get_postings(token)
            i += 1

    return result

def evaluate_query(results: Set[str], gold: Set[str]) -> Dict[str, float]:
    tp = len(results & gold)
    fp = len(results - gold)
    fn = len(gold - results)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {"precision": precision, "recall": recall}


if __name__ == "__main__":
    folder = "../data/processed"
    docs = load_processed_docs(folder)
    vocab = build_vocabulary(docs)
    inverted = build_inverted_index(docs)
    matrix = build_incidence_matrix(vocab, docs)

    print(f"📄 Jumlah dokumen: {len(docs)}")
    print(f"🔤 Jumlah term unik: {len(vocab)}\n")

    all_docs = set(docs.keys())

    queries = [
        "ktp AND hilang",
        "akta OR kelahiran",
        "pindah AND NOT rusak"
    ]

    gold_sets = [
        {"Layanan Pembuatan e-ktp.txt"},
    {"Layanan Pembuatan Akte Kelahiran.txt"},
    {"Layanan Pindah Domisili.txt"}
    ]

    for q, gold in zip(queries, gold_sets):
        results = boolean_search(q, inverted, all_docs)
        evals = evaluate_query(results, gold)
        print(f"🔎 Query: {q}")
        print(f"📚 Hasil dokumen: {results}")
        print(f"🎯 Precision: {evals['precision']:.2f}, Recall: {evals['recall']:.2f}\n")
 
