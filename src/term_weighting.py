# src/term_weighting.py
"""
Perbandingan skema pembobotan: TF-IDF (linear) vs TF-IDF sublinear vs BM25
untuk Soal 05.1
"""

import os
import math
import numpy as np
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Set

def load_processed_docs(folder_path: str) -> Dict[str, str]:
    docs = {}
    for fname in sorted(os.listdir(folder_path)):
        if fname.endswith(".txt"):
            path = os.path.join(folder_path, fname)
            with open(path, "r", encoding="utf-8") as f:
                docs[fname] = f.read()
    return docs

def build_term_stats(docs: Dict[str, str]):
    docs_tokens = {}
    tf = {}
    df = Counter()
    total_len = 0
    for doc_id, text in docs.items():
        tokens = text.split()
        docs_tokens[doc_id] = tokens
        counts = Counter(tokens)
        tf[doc_id] = counts
        total_len += len(tokens)
        for t in counts.keys():
            df[t] += 1
    n_docs = len(docs)
    avgdl = total_len / n_docs if n_docs > 0 else 0
    return docs_tokens, tf, df, avgdl

def compute_idf(df: Dict[str, int], n_docs: int, smooth: bool = True):
    # use log((N - df + 0.5)/(df + 0.5)) for BM25 style, but for TF-IDF we can use log(N/(df+1))
    if smooth:
        return {t: math.log((n_docs) / (df[t] + 1) + 1) for t in df}  # log( N/(df+1) + 1 )
    else:
        return {t: math.log(n_docs / (df[t])) if df[t] != 0 else 0.0 for t in df}

def tfidf_score_query(query: str,
                      docs: Dict[str, str],
                      tf: Dict[str, Counter],
                      idf: Dict[str, float],
                      vocab_index: Dict[str, int] = None,
                      sublinear: bool = False) -> List[Tuple[str, float]]:

    q_tokens = query.lower().split()
    q_counts = Counter(q_tokens)
    scores = defaultdict(float)
    for term, qcount in q_counts.items():
        if term not in idf:
            continue
        q_tf = (1 + math.log(qcount)) if (sublinear and qcount > 0) else (qcount)
        q_w = q_tf * idf.get(term, 0.0)
        # accumulate contribution from each document
        for doc_id, doc_counts in tf.items():
            d_tf = doc_counts.get(term, 0)
            if d_tf == 0:
                continue
            d_tf_val = (1 + math.log(d_tf)) if (sublinear and d_tf > 0) else (d_tf)
            d_w = d_tf_val * idf.get(term, 0.0)
            scores[doc_id] += q_w * d_w

    doc_norm = {}
    for doc_id, doc_counts in tf.items():
        s = 0.0
        for term, cnt in doc_counts.items():
            val = (1 + math.log(cnt)) if (sublinear and cnt>0) else cnt
            w = val * idf.get(term, 0.0)
            s += w*w
        doc_norm[doc_id] = math.sqrt(s) if s>0 else 1.0

    qnorm = 0.0
    for term, qcount in q_counts.items():
        if term not in idf:
            continue
        q_tf = (1 + math.log(qcount)) if (sublinear and qcount>0) else qcount
        qnorm += (q_tf * idf.get(term,0.0))**2
    qnorm = math.sqrt(qnorm) if qnorm>0 else 1.0
 
    final = []
    for doc_id, raw in scores.items():
        final.append((doc_id, raw / (doc_norm.get(doc_id,1.0) * qnorm)))
    final.sort(key=lambda x: x[1], reverse=True)
    return final


def bm25_scores(query: str,
                docs_tokens: Dict[str, List[str]],
                tf: Dict[str, Counter],
                df: Dict[str, int],
                n_docs: int,
                avgdl: float,
                k1: float = 1.5,
                b: float = 0.75) -> List[Tuple[str, float]]:

    scores = defaultdict(float)
    q_terms = query.lower().split()
    q_freq = Counter(q_terms)
    for term in q_freq:
        if term not in df:
            continue
        idf_term = math.log( (n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1 )
        for doc_id, doc_tokens in docs_tokens.items():
            f_td = tf[doc_id].get(term, 0)
            if f_td == 0:
                continue
            dl = len(doc_tokens)
            denom = f_td + k1 * (1 - b + b * (dl / avgdl))
            score = idf_term * ( (f_td * (k1 + 1)) / denom )
            scores[doc_id] += score

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked

def precision_at_k(ranked: List[Tuple[str,float]], gold: Set[str], k:int) -> float:
    topk = [d for d,_ in ranked[:k]]
    if k == 0: return 0.0
    rel = sum(1 for d in topk if d in gold)
    return rel / k

def map_at_k(ranked: List[Tuple[str,float]], gold: Set[str], k:int) -> float:
    ap_sum = 0.0
    rel_found = 0
    for i, (doc, _) in enumerate(ranked[:k], start=1):
        if doc in gold:
            rel_found += 1
            ap_sum += rel_found / i
    return ap_sum / len(gold) if len(gold) > 0 else 0.0

def dcg_at_k(ranked: List[Tuple[str,float]], gold:Set[str], k:int) -> float:
    dcg = 0.0
    for i, (doc, _) in enumerate(ranked[:k], start=1):
        rel = 1 if doc in gold else 0
        dcg += (2**rel - 1) / math.log2(i+1)
    return dcg

def ndcg_at_k(ranked: List[Tuple[str,float]], gold:Set[str], k:int) -> float:
    dcg = dcg_at_k(ranked, gold, k)

    ideal_rels = [1]*min(len(gold),k)
    idcg = 0.0
    for i, rel in enumerate(ideal_rels, start=1):
        idcg += (2**rel - 1) / math.log2(i+1)
    return dcg / idcg if idcg > 0 else 0.0

if __name__ == "__main__":
    folder = "../data/processed"
    docs = load_processed_docs(folder)
    docs_tokens, tf, df, avgdl = build_term_stats(docs)
    n_docs = len(docs)
    idf = compute_idf(df, n_docs, smooth=True)
    queries = [
        "ktp hilang",
        "akte kelahiran",
        "kk"
    ]
    gold_sets = [
        {"Layanan Pembuatan e-ktp.txt"},
        {"Layanan Pembuatan Akte Kelahiran.txt"},
        {"Layanan Pembuatan KK.txt"}
    ]
    ks = [3,5] 
    print("=== Perbandingan Skema Pembobotan: TF-IDF linear | TF-IDF sublinear | BM25 ===")
    for q, gold in zip(queries, gold_sets):
        print(f"\n--- Query: {q} ---")

        ranked_linear = tfidf_score_query(q, docs, tf, idf, sublinear=False)

        ranked_sub = tfidf_score_query(q, docs, tf, idf, sublinear=True)

        ranked_bm25 = bm25_scores(q, docs_tokens, tf, df, n_docs, avgdl)

        for k in ks:
            print(f"@{k} Metrics:")
            print(" TF-IDF linear  : P@{0:.0f}={1:.3f}, MAP@{0:.0f}={2:.3f}, nDCG@{0:.0f}={3:.3f}".format(
                k,
                precision_at_k(ranked_linear, gold, k),
                map_at_k(ranked_linear, gold, k),
                ndcg_at_k(ranked_linear, gold, k)
            ))
            print(" TF-IDF sublin. : P@{0:.0f}={1:.3f}, MAP@{0:.0f}={2:.3f}, nDCG@{0:.0f}={3:.3f}".format(
                k,
                precision_at_k(ranked_sub, gold, k),
                map_at_k(ranked_sub, gold, k),
                ndcg_at_k(ranked_sub, gold, k)
            ))
            print(" BM25           : P@{0:.0f}={1:.3f}, MAP@{0:.0f}={2:.3f}, nDCG@{0:.0f}={3:.3f}".format(
                k,
                precision_at_k(ranked_bm25, gold, k),
                map_at_k(ranked_bm25, gold, k),
                ndcg_at_k(ranked_bm25, gold, k)
            ))

        print("\n Top-3 TF-IDF linear:")
        for doc, sc in ranked_linear[:3]:
            print(f"  {doc} | {sc:.4f}")
        print(" Top-3 TF-IDF sublinear:")
        for doc, sc in ranked_sub[:3]:
            print(f"  {doc} | {sc:.4f}")
        print(" Top-3 BM25:")
        for doc, sc in ranked_bm25[:3]:
            print(f"  {doc} | {sc:.4f}")
