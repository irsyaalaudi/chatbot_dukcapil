import os
import math
import numpy as np
from typing import Dict, List
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity

def load_processed_docs(folder_path: str) -> Dict[str, str]:
    docs = {}
    for fname in sorted(os.listdir(folder_path)):
        if fname.endswith(".txt"):
            path = os.path.join(folder_path, fname)
            with open(path, "r", encoding="utf-8") as f:
                docs[fname] = f.read()
    return docs

def compute_tf(docs: Dict[str, str]) -> Dict[str, Dict[str, float]]:
    tf = {}
    for doc_id, text in docs.items():
        tokens = text.split()
        counts = Counter(tokens)
        total = len(tokens)
        tf[doc_id] = {term: counts[term] / total for term in counts}
    return tf


def compute_df(tf: Dict[str, Dict[str, float]]) -> Dict[str, int]:
    df = Counter()
    for doc_terms in tf.values():
        for term in doc_terms.keys():
            df[term] += 1
    return df

def compute_idf(df: Dict[str, int], n_docs: int) -> Dict[str, float]:
    return {term: math.log((n_docs / (df[term] + 1)), 10) for term in df}


def build_tfidf_matrix(tf, idf, vocab):
    vocab_index = {term: i for i, term in enumerate(vocab)}
    n_docs = len(tf)
    matrix = np.zeros((n_docs, len(vocab)))

    for i, (doc_id, terms) in enumerate(tf.items()):
        for term, tf_val in terms.items():
            j = vocab_index[term]
            matrix[i, j] = tf_val * idf.get(term, 0.0)
    return matrix, vocab_index

def vectorize_query(query: str, vocab_index: Dict[str, int], idf: Dict[str, float]) -> np.ndarray:
    q_tokens = query.lower().split()
    q_counts = Counter(q_tokens)
    total = len(q_tokens)
    q_vec = np.zeros(len(vocab_index))

    for term, count in q_counts.items():
        if term in vocab_index:
            tf_val = count / total
            q_vec[vocab_index[term]] = tf_val * idf.get(term, 0.0)
    return q_vec.reshape(1, -1)


def rank_documents(query_vec, doc_matrix, doc_names, top_k=5):
    sims = cosine_similarity(query_vec, doc_matrix)[0]
    ranked_idx = np.argsort(sims)[::-1][:top_k]

    results = []
    for i in ranked_idx:
        snippet = doc_names[i][:50] + "..."
        results.append((doc_names[i], sims[i], snippet))
    return results

def precision_at_k(results, gold, k):
    topk = [r[0] for r in results[:k]]
    rel = sum(1 for d in topk if d in gold)
    return rel / k


def map_at_k(results, gold, k):
    ap_sum, rel_found = 0, 0
    for i, (doc, _, _) in enumerate(results[:k], start=1):
        if doc in gold:
            rel_found += 1
            ap_sum += rel_found / i
    return ap_sum / len(gold) if len(gold) > 0 else 0

if __name__ == "__main__":
    folder = "../data/processed"
    docs = load_processed_docs(folder)
    tf = compute_tf(docs)
    df = compute_df(tf)
    idf = compute_idf(df, len(docs))
    vocab = sorted(idf.keys())
    tfidf_matrix, vocab_index = build_tfidf_matrix(tf, idf, vocab)
    doc_names = list(docs.keys())

    # Query uji
    queries = [
        "ktp hilang",
        "akte cerai",
        "pindah kota"
    ]

    gold_sets = [
        {"Layanan Pembuatan e-ktp.txt"},
        {"Layanan Pembuatan Akte perceraian.txt"},
        {"Layanan pembuatan SKP.txt"}
    ]

    for query, gold in zip(queries, gold_sets):
        print(f"\nQuery: {query}")
        q_vec = vectorize_query(query, vocab_index, idf)
        ranked = rank_documents(q_vec, tfidf_matrix, doc_names, top_k=5)

        print("Top-5 hasil:")
        for doc, score, snippet in ranked:
            print(f"{doc:45} | cosine={score:.3f} | {snippet}")

        p5 = precision_at_k(ranked, gold, 5)
        map5 = map_at_k(ranked, gold, 5)
        print(f"Precision@5: {p5:.2f} | MAP@5: {map5:.2f}")
