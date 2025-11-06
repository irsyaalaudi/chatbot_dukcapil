#!/usr/bin/env python3
import sys, os
sys.path.append(os.path.dirname(__file__))
import math
import argparse
from collections import Counter
import numpy as np
from typing import Dict, List, Tuple, Set
from boolean_ir import load_processed_docs, build_inverted_index, boolean_search

def load_docs(folder: str = "data/processed") -> Dict[str, str]:
    folder_path = os.path.abspath(folder)
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder {folder_path} tidak ditemukan.")
    return load_processed_docs(folder_path)

def compute_tf_counts(docs: Dict[str, str]) -> Dict[str, Counter]: # Menghitung seberapa sering term muncul di tiap dokumen
    return {doc_id: Counter(text.split()) for doc_id, text in docs.items()}

def compute_df(tf_counts: Dict[str, Counter]) -> Dict[str, int]:# menghitung berapa dokumen yang mengandung setiap term.
    df = Counter()
    for counts in tf_counts.values():
        for term in counts.keys():
            df[term] += 1
    return dict(df)

def compute_idf(df: Dict[str, int], n_docs: int) -> Dict[str, float]: # Memberikan bobot lebih tinggi pada kata yang jarang muncul
    return {term: math.log(n_docs / (1 + freq)) for term, freq in df.items()}

def build_bm25_index(tf_counts: Dict[str, Counter], df: Dict[str, int], docs: Dict[str, str], k1=1.5, b=0.75):
    n_docs = len(docs)
    avgdl = sum(len(d.split()) for d in docs.values()) / n_docs
    idf = {t: math.log(1 + (n_docs - f + 0.5) / (f + 0.5)) for t, f in df.items()}
    return {"tf_counts": tf_counts, "idf": idf, "avgdl": avgdl, "k1": k1, "b": b}

def bm25_score(query_terms: List[str], doc_id: str, bm25_index, docs: Dict[str, str]) -> float: # Fungsi di atas menghitung skor BM25 untuk setiap dokumen terhadap query
    tf_counts = bm25_index["tf_counts"]
    idf = bm25_index["idf"]
    k1, b, avgdl = bm25_index["k1"], bm25_index["b"], bm25_index["avgdl"]
    doc_len = len(docs[doc_id].split())
    score = 0.0
    for term in query_terms:
        if term not in tf_counts[doc_id]:
            continue
        f = tf_counts[doc_id][term]
        numerator = idf.get(term, 0.0) * f * (k1 + 1)
        denom = f + k1 * (1 - b + b * (doc_len / avgdl))
        score += numerator / denom
    return score

def build_tfidf_matrix(tf_counts: Dict[str, Counter], idf: Dict[str, float], vocab: List[str],
                       scheme: str = "tfidf") -> Tuple[np.ndarray, Dict[str, int], List[str]]:
    vocab_index = {t: i for i, t in enumerate(vocab)}
    doc_names = list(tf_counts.keys())
    matrix = np.zeros((len(doc_names), len(vocab)), dtype=float)

    for i, doc in enumerate(doc_names):
        total_terms = sum(tf_counts[doc].values()) or 1
        for term, count in tf_counts[doc].items():
            if term not in vocab_index:
                continue
            j = vocab_index[term]
            if scheme == "tfidf":
                val = (count / total_terms) * idf.get(term, 0.0)
            elif scheme == "tfidf_sublinear":
                val = (1 + math.log(count)) * idf.get(term, 0.0)
            matrix[i, j] = val
    return matrix, vocab_index, doc_names

def cosine_scores(query_vec, doc_matrix):
    doc_norms = np.linalg.norm(doc_matrix, axis=1)
    q_norm = np.linalg.norm(query_vec)
    if q_norm == 0:
        return np.zeros(doc_matrix.shape[0])
    sims = (doc_matrix @ query_vec) / (doc_norms * q_norm + 1e-12)
    sims[np.isnan(sims)] = 0.0
    return sims

def vector_rank(query: str, matrix, vocab_index, doc_names, idf, scheme="tfidf", top_k=5):
    q_tokens = query.lower().split()
    q_counts = Counter(q_tokens)
    q_vec = np.zeros(len(vocab_index))
    total = sum(q_counts.values()) or 1
    for term, cnt in q_counts.items():
        if term in vocab_index:
            if scheme == "tfidf":
                q_vec[vocab_index[term]] = (cnt / total) * idf.get(term, 0.0)
            elif scheme == "tfidf_sublinear":
                q_vec[vocab_index[term]] = (1 + math.log(cnt)) * idf.get(term, 0.0)
    sims = cosine_scores(q_vec, matrix)
    idx_sorted = np.argsort(sims)[::-1][:top_k]
    return [(doc_names[i], float(sims[i])) for i in idx_sorted]

def top_terms_for_doc(doc_index: int, matrix, vocab):
    row = matrix[doc_index]
    term_idxs = np.argsort(row)[::-1][:5]
    return [(vocab[i], float(row[i])) for i in term_idxs if row[i] > 0]

def precision_at_k(results: List[str], gold: Set[str], k: int):
    return sum(1 for d in results[:k] if d in gold) / k

def map_at_k(results: List[str], gold: Set[str], k: int):
    ap_sum = rel_count = 0
    for i, doc in enumerate(results[:k], 1):
        if doc in gold:
            rel_count += 1
            ap_sum += rel_count / i
    return ap_sum / len(gold) if len(gold) else 0

def ndcg_at_k(results: List[str], gold: Set[str], k: int):
    dcg = sum((1 / math.log2(i + 2)) if d in gold else 0 for i, d in enumerate(results[:k]))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / idcg if idcg else 0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["boolean", "vsm"], required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--weight", choices=["tfidf", "tfidf_sublinear", "bm25"], default="tfidf")
    parser.add_argument("--folder", type=str, default="data/processed")
    args = parser.parse_args()

    docs = load_docs(args.folder)
    print("=" * 80)
    print(f"Model: {args.model.upper()} ({args.weight})")
    print(f"Query: {args.query}")
    print("=" * 80)

    gold_sets = {
        "ktp hilang": {"Layanan Pembuatan e-ktp.txt"},
        "akta kelahiran": {"Layanan Pembuatan Akte Kelahiran.txt"},
        "pindah domisili": {"Layanan Pembuatan SKP.txt"},
    }
    gold = gold_sets.get(args.query.lower(), set())

    if args.model == "boolean":
        inverted = build_inverted_index(docs)
        results = list(boolean_search(args.query, inverted, set(docs.keys())))
        print(f"\nBoolean Results ({len(results)}):")
        for doc in results[:args.k]:
            tokens = set(docs[doc].split())
            matched = [t for t in args.query.lower().split() if t in tokens]
            print(f"{doc:50} | match_score=1.000 | matched_terms={matched}")

        if gold:
            prec = precision_at_k(results, gold, args.k)
            m = map_at_k(results, gold, args.k)
            n = ndcg_at_k(results, gold, args.k)
            print(f"\nPrecision@{args.k}: {prec:.2f} | MAP@{args.k}: {m:.2f} | nDCG@{args.k}: {n:.2f}")

    else:
        tf_counts = compute_tf_counts(docs)
        df = compute_df(tf_counts)
        idf = compute_idf(df, len(docs))
        vocab = sorted(df.keys())
        doc_names = list(tf_counts.keys())

        if args.weight == "bm25":
            bm25_index = build_bm25_index(tf_counts, df, docs)
            q_tokens = args.query.lower().split()
            ranked = sorted([(doc, bm25_score(q_tokens, doc, bm25_index, docs)) for doc in doc_names],
                            key=lambda x: x[1], reverse=True)[:args.k]
        else:
            matrix, vocab_index, doc_names = build_tfidf_matrix(tf_counts, idf, vocab, args.weight)
            ranked = vector_rank(args.query, matrix, vocab_index, doc_names, idf, args.weight, args.k)

        print(f"\nTop-{args.k} Results:")
        for doc, score in ranked:
            idx = doc_names.index(doc)
            top_terms = top_terms_for_doc(idx, matrix, vocab)
            print(f"{doc:50} | score={score:.4f} | top_terms={top_terms}")

        if gold:
            results_list = [doc for doc, _ in ranked]
            prec = precision_at_k(results_list, gold, args.k)
            m = map_at_k(results_list, gold, args.k)
            n = ndcg_at_k(results_list, gold, args.k)
            print(f"\nPrecision@{args.k}: {prec:.2f} | MAP@{args.k}: {m:.2f} | nDCG@{args.k}: {n:.2f}")

    print("=" * 80)

if __name__ == "__main__":
    main()
