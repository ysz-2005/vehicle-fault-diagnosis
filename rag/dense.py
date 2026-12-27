# -*- coding: utf-8 -*-
"""M8：轻量稠密检索器（Dense / Random Projection）+ RRF 融合。

设计说明（务必如实标注，避免被误认为学习式 embedding）：
  - 本机无 sklearn / scipy / faiss，也不联网下载向量模型，因此用 **稀疏随机投影**
    （Johnson-Lindenstrauss / SimHash 思路）把 TF-IDF 词向量压到 128 维稠密向量。
  - 它捕捉的是「词面共现的软匹配」，能缓解口语症状与书面病例之间的用词差异，
    但 **不引入任何外部语义知识**，与 sentence-BERT / BGE 这类学习式向量有本质区别。
  - 与 M1 BM25 用 RRF（Reciprocal Rank Fusion）融合，单变量可开关。

产物缓存为 dense_index.npz，网页后端加载约 0.3 s，不依赖 GPU。
"""
import json
import math
import os
import pickle
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from build_index import tokenize
from retriever import extract_codes  # noqa: F401  (保持与 M1 同一套故障码特征)

CACHE = os.path.join(BASE, "dense_index.npz")
DIM = 128
SPARSITY = 4          # 每个词投影到 4 个维度
SEED = 42


class DenseRPRetriever:
    """TF-IDF → 稀疏随机投影 → L2 归一化 → cosine 近邻。"""

    def __init__(self, docs_path=None, index_path=None, cache_path=CACHE,
                 dim=DIM, seed=SEED):
        docs_path = docs_path or os.path.join(BASE, "corpus_docs.jsonl")
        index_path = index_path or os.path.join(BASE, "index.pkl")
        self.dim = dim
        self.docs = [json.loads(l) for l in open(docs_path, encoding="utf-8")]
        with open(index_path, "rb") as f:
            idx = pickle.load(f)
        self.postings = idx["postings"]
        self.dl = idx["dl"]
        self.N = idx["n_docs"]
        self.doc_ids = [d["id"] for d in self.docs]

        if cache_path and os.path.exists(cache_path):
            z = np.load(cache_path)
            if z["V"].shape == (self.N, dim):
                self.V = z["V"]
                self.proj_idx = z["proj_idx"]
                self.proj_val = z["proj_val"]
                self.vocab = {w: i for i, w in enumerate(json.loads(str(z["vocab"])))}
                return

        rng = np.random.default_rng(seed)
        vocab = sorted(self.postings.keys())
        w2i = {w: i for i, w in enumerate(vocab)}
        # 稀疏随机投影矩阵：每个词随机选 SPARSITY 个维度，赋 ±1/sqrt(SPARSITY)
        pidx = rng.integers(0, dim, size=(len(vocab), SPARSITY)).astype(np.int32)
        pval = rng.choice([-1.0, 1.0], size=(len(vocab), SPARSITY)).astype(np.float32)
        pval /= math.sqrt(SPARSITY)

        # idf（与 M1 同口径）
        idf = {}
        for w, pl in self.postings.items():
            df = len(pl)
            idf[w] = math.log(1 + (self.N - df + 0.5) / (df + 0.5))

        V = np.zeros((self.N, dim), dtype=np.float32)
        # 按词遍历倒排表：一次向量化写入该词命中的所有文档
        for w, pl in self.postings.items():
            if idf[w] <= 0:
                continue
            j = w2i[w]
            cols = pidx[j]
            vals = pval[j] * idf[w]
            for doc_i, tf in pl:
                weight = 1.0 + math.log(tf)
                # 文档长度归一化，避免长问诊文档天然占优
                weight /= math.sqrt(max(1, self.dl[doc_i]))
                np.add.at(V[doc_i], cols, vals * weight)
        # L2 归一化 → 内积即 cosine
        norms = np.linalg.norm(V, axis=1, keepdims=True)
        np.divide(V, np.maximum(norms, 1e-9), out=V)
        self.V = V
        self.proj_idx, self.proj_val, self.vocab = pidx, pval, w2i
        if cache_path:
            np.savez_compressed(cache_path, V=V, proj_idx=pidx, proj_val=pval,
                                vocab=np.array(json.dumps(vocab)))
            print(f"[dense] cached -> {cache_path}  V={V.shape}", flush=True)

    def vector(self, query):
        toks = tokenize(query)
        tf = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        q = np.zeros(self.dim, dtype=np.float32)
        n = 0
        for t, c in tf.items():
            j = self.vocab.get(t)
            if j is None:
                continue
            w = (1.0 + math.log(c))
            np.add.at(q, self.proj_idx[j], self.proj_val[j] * w)
            n += 1
        if n == 0:
            return q
        q /= max(np.linalg.norm(q), 1e-9)
        return q

    def search(self, query, top_k=24):
        q = self.vector(query)
        if not q.any():
            return []
        sims = self.V @ q
        # argpartition 比全排序快，N=22041
        k = min(top_k, self.N)
        part = np.argpartition(-sims, k - 1)[:k]
        part = part[np.argsort(-sims[part])]
        return [(int(i), float(sims[i])) for i in part]


def rrf_fuse(sparse_hits, dense_hits, retriever, top_k=24, k=60, w_dense=1.0):
    """RRF 融合两路召回，返回 retriever.Hit 列表（score 为 RRF 融合分）。"""
    from retriever import Hit
    fused = {}
    for rank, h in enumerate(sparse_hits):
        fused[h.doc["id"]] = fused.get(h.doc["id"], 0.0) + 1.0 / (k + rank + 1)
    for rank, (doc_i, sim) in enumerate(dense_hits):
        did = retriever.doc(doc_i)["id"]
        fused[did] = fused.get(did, 0.0) + w_dense / (k + rank + 1)
    ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
    by_id = retriever.by_id
    return [Hit(by_id[did], s, retriever.doc(by_id[did])) for did, s in ranked if did in by_id]


if __name__ == "__main__":
    d = DenseRPRetriever()
    for q in ["冷启动时发动机抖动明显，一会儿又好了，怎么回事？",
              "车里有股汽油味很重，可能是什么原因？",
              "P0420 和 P0135 分别是什么意思？"]:
        print("\nQ:", q)
        for i, s in d.search(q, 5):
            doc = d.docs[i]
            print(f"  {s:.4f}  {doc['kind']:9s} {doc['id']:22s} {doc['title'][:30]}")
