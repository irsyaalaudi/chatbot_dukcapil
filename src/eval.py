#!/usr/bin/env python3
import math
from collections import Counter
import numpy as np
from search_engine import (
    load_docs, compute_tf_counts, compute_df, compute_idf,
    build_tfidf_matrix, vector_rank, build_bm25_index, bm25_score,
    precision_at_k, map_at_k, ndcg_at_k
)

folder = "data/processed"
docs = load_docs(folder)
tf_counts = compute_tf_counts(docs)
df = compute_df(tf_counts)
idf = compute_idf(df, len(docs))
vocab = sorted(df.keys())
doc_names = list(tf_counts.keys())

gold_sets = {
    "ktp hilang": {"Layanan Pembuatan e-ktp.txt"},
    "akte kelahiran": {"Layanan Pembuatan Akte Kelahiran.txt"},
    "pindah domisili": {"Layanan Pembuatan SKP.txt"},
}

queries = list(gold_sets.keys())
weights = ["tfidf", "tfidf_sublinear", "bm25"]

results = []

for query in queries:
    gold = gold_sets[query]
    print("="*70)
    print(f"Query: {query}")
    print("="*70)

    for w in weights:
        if w == "bm25":
            bm25_index = build_bm25_index(tf_counts, df, docs)
            q_tokens = query.lower().split()
            scores = [(doc, bm25_score(q_tokens, doc, bm25_index, docs)) for doc in doc_names]
            ranked = sorted(scores, key=lambda x: x[1], reverse=True)
        else:
            matrix, vocab_index, doc_names = build_tfidf_matrix(tf_counts, idf, vocab, w)
            ranked = vector_rank(query, matrix, vocab_index, doc_names, idf, w, top_k=10)

        ranked_docs = [doc for doc, _ in ranked]
        p3 = precision_at_k(ranked_docs, gold, 3)
        p5 = precision_at_k(ranked_docs, gold, 5)
        m3 = map_at_k(ranked_docs, gold, 3)
        n3 = ndcg_at_k(ranked_docs, gold, 3)

        results.append((query, w, p3, p5, m3, n3))
        print(f"  {w.upper():15} | P@3={p3:.3f} | P@5={p5:.3f} | MAP@3={m3:.3f} | nDCG@3={n3:.3f}")

print("\n\nREKAP HASIL EVALUASI")
print("="*70)
print(f"{'Query':25} | {'Weight':15} | {'P@3':>5} | {'P@5':>5} | {'MAP@3':>7} | {'nDCG@3':>8}")
print("-"*70)
for q, w, p3, p5, m3, n3 in results:
    print(f"{q:25} | {w:15} | {p3:5.2f} | {p5:5.2f} | {m3:7.3f} | {n3:8.3f}")
print("="*70)

try:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8,5))
    labels = [f"{q}-{w}" for q,w,_,_,_,_ in results]
    ndcgs = [n for *_, n in results]
    plt.barh(labels, ndcgs)
    plt.title("nDCG@3 Comparison per Query & Weight")
    plt.xlabel("nDCG@3 Score")
    plt.tight_layout()
    plt.show()
except ImportError:
    print("\nmatplotlib belum terinstal — lewati grafik (pip install matplotlib untuk melihat grafik).")
