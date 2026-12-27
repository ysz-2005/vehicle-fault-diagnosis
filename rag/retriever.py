# -*- coding: utf-8 -*-
"""BM25 稀疏检索器（M1）——baseline 的 Retrieval 层。

纯 Python 实现，无第三方检索库依赖；jieba 中文分词 + 故障码整词强特征。
"""
import json
import math
import os
import pickle
import re
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from build_index import tokenize

CODE_RE = re.compile(r"[PUBC]\d{4}", re.I)


class Hit:
    __slots__ = ("doc_idx", "score", "doc")

    def __init__(self, doc_idx, score, doc):
        self.doc_idx = doc_idx
        self.score = score
        self.doc = doc

    def as_dict(self):
        return {"id": self.doc["id"], "kind": self.doc["kind"],
                "score": round(self.score, 4), "title": self.doc["title"]}


class BM25Retriever:
    def __init__(self, docs_path=None, index_path=None):
        docs_path = docs_path or os.path.join(BASE, "corpus_docs.jsonl")
        index_path = index_path or os.path.join(BASE, "index.pkl")
        self.docs = [json.loads(l) for l in open(docs_path, encoding="utf-8")]
        self.by_id = {d["id"]: i for i, d in enumerate(self.docs)}
        with open(index_path, "rb") as f:
            self.idx = pickle.load(f)
        self.postings = self.idx["postings"]
        self.dl = self.idx["dl"]
        self.avgdl = self.idx["avgdl"]
        self.N = self.idx["n_docs"]
        self.k1 = self.idx["k1"]
        self.b = self.idx["b"]
        self._idf = {}
        for t, pl in self.postings.items():
            df = len(pl)
            self._idf[t] = math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def idf(self, t):
        if t not in self._idf:
            return 0.0
        return self._idf[t]

    def score(self, query_tokens):
        scores = {}
        for t in set(query_tokens):
            pl = self.postings.get(t)
            if not pl:
                continue
            idf = self.idf(t)
            if idf <= 0:
                continue
            for i, tf in pl:
                d = self.dl[i]
                norm = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * d / self.avgdl))
                scores[i] = scores.get(i, 0.0) + idf * norm
        return scores

    def search(self, query, top_k=2):
        """纯 BM25，无改写、无重排 —— B0 的定义。"""
        toks = tokenize(query)
        scores = self.score(toks)
        best = sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]
        return [Hit(i, s, self.docs[i]) for i, s in best]

    def search_many(self, queries, top_k=2, fuse="max"):
        """多子查询融合（供 M2 使用）。"""
        merged = {}
        for q in queries:
            for i, s in self.score(tokenize(q)).items():
                merged[i] = max(merged.get(i, 0.0), s) if fuse == "max" else merged.get(i, 0.0) + s
        best = sorted(merged.items(), key=lambda kv: -kv[1])[:top_k]
        return [Hit(i, s, self.docs[i]) for i, s in best]

    def doc(self, i):
        return self.docs[i]


def extract_codes(text):
    return [m.group(0).upper() for m in CODE_RE.finditer(text)]


if __name__ == "__main__":
    r = BM25Retriever()
    for q in ["P0420 和 P0135 分别是什么意思？两者有什么区别？",
              "P0010 是什么意思？",
              "冷启动时发动机抖动明显，一会儿又好了，怎么回事？"]:
        hits = r.search(q, 3)
        print("Q:", q)
        for h in hits:
            print(f"   {h.score:7.3f}  {h.doc['kind']:9s} {h.doc['id']:22s} {h.doc['title'][:34]}")
