#!/usr/bin/env python3
import os
import sys
import math
import argparse
from collections import Counter
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
sys.path.append(SRC_DIR)

from boolean_ir import load_processed_docs
from search_engine import compute_tf_counts, compute_df, compute_idf, build_tfidf_matrix, vector_rank

def retrieve_top_k(query, docs, k=3):
    tf_counts = compute_tf_counts(docs)
    df = compute_df(tf_counts)
    idf = compute_idf(df, len(docs))
    vocab = sorted(df.keys())
    matrix, vocab_index, doc_names = build_tfidf_matrix(tf_counts, idf, vocab, scheme="tfidf")
    ranked = vector_rank(query, matrix, vocab_index, doc_names, idf, top_k=k)
    return ranked

def generate_answer(query, ranked_results, docs):
    if not ranked_results:
        return "Maaf, informasi tidak ditemukan dalam basis data."

    raw_folder = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw")
    combined_contexts = []

    for doc, score in ranked_results:
        raw_path = os.path.join(raw_folder, doc)
        if os.path.exists(raw_path):
            with open(raw_path, "r", encoding="utf-8") as f:
                text = f.read()
        else:
            text = docs.get(doc, "")

        sentences = text.split(".")
        if sentences:
            combined_contexts.append(". ".join(sentences[:2]).strip())

    combined_contexts = [s for s in combined_contexts if s]
    joined_context = " ".join(combined_contexts)
    top_docs = ", ".join([d for d, _ in ranked_results])

    answer = (
        f"Berdasarkan dokumen {top_docs}, berikut informasi terkait '{query}':\n"
        f"{joined_context}\n"
        f"(Sumber: data layanan Dukcapil)"
    )
    return answer

def main():
    parser = argparse.ArgumentParser(description="Mini RAG Chatbot (Template-based)")
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--folder", type=str, default=os.path.join(BASE_DIR, "data", "processed"))
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    # pastikan folder data ada
    if not os.path.exists(args.folder):
        print(f"Folder data tidak ditemukan: {args.folder}")
        return

    docs = load_processed_docs(args.folder)
    if not docs:
        print(f"Folder {args.folder} kosong atau belum ada hasil preprocessing.")
        return

    print("=" * 80)
    print(f"Chatbot RAG Mini (Template-based)")
    print(f"Query: {args.query}")
    print("=" * 80)

    ranked = retrieve_top_k(args.query, docs, k=args.k)
    print("\nTop-k Dokumen:")
    for doc, score in ranked:
        print(f" - {doc:50} | score={score:.4f}")

    answer = generate_answer(args.query, ranked, docs)

    print("\nJawaban Chatbot:")
    print(answer)
    print("=" * 80)


if __name__ == "__main__":
    main()
