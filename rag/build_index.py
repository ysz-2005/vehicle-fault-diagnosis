# -*- coding: utf-8 -*-
"""构建 RAG 检索语料与 BM25 索引。

语料来源（全部为项目内真实产物）：
  1) 121 张故障码知识卡：文本格式与 eval_rag.ev_code 完全一致，保证训练/推理同源
  2) 24065 条真实问诊记录：corpus_web/sft_rag.jsonl 的 contexts 字段

产物：corpus_docs.jsonl（文档明细）+ index.pkl（倒排索引）
"""
import json
import os
import pickle
import re
import sys

import jieba

BASE = os.path.dirname(os.path.abspath(__file__))
AQ = os.path.dirname(BASE)
# 部署包内 kb_dtc*.py 与 build_index.py 同级；开发环境在 auto_qa/ 下。
sys.path.insert(0, AQ)
sys.path.insert(0, BASE)
from kb_dtc import DTC
from kb_dtc_extra import DTC_EXTRA

CODE_RE = re.compile(r"[PUBC]\d{4}", re.I)
OUT_DOCS = os.path.join(BASE, "corpus_docs.jsonl")
OUT_IDX = os.path.join(BASE, "index.pkl")


def ev_code(d, idx=1):
    """与 eval_rag.ev_code 完全相同的知识卡渲染。"""
    return (f"参考资料{idx}【故障码 {d['code']}】{d['name']}（{d['sys']}系统，"
            f"严重程度：{d['severity']}）。"
            f"常见成因：{'；'.join(d['causes'])}。"
            f"排查要点：{'；'.join(d['checks'])}。"
            f"维修建议：{'；'.join(d['fix'])}。"
            f"注意：{d['note']}。")


def build_docs():
    docs = []
    ALL = {d["code"]: d for d in DTC}
    for d in DTC_EXTRA:
        ALL.setdefault(d["code"], d)
    for code in sorted(ALL):
        d = ALL[code]
        txt = ev_code(d)
        # 索引文本只用知识卡正文：related 里全是邻近码，若一并索引会把
        # 「P0420」这类强特征传播到十几张无关卡上，令精确码检索失效。
        docs.append({
            "id": f"code::{code}",
            "kind": "code_card",
            "code": code,
            "title": f"{code} {d['name']}",
            "text": txt,
            "index_text": txt,
        })

    src = os.path.join(AQ, "corpus_web", "sft_rag.jsonl")
    seen = set()
    with open(src, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            for c in row.get("contexts", []):
                cid = c.get("id", "")
                if cid in seen:
                    continue
                seen.add(cid)
                txt = (c.get("text") or "").strip()
                if len(txt) < 8:
                    continue
                qid = cid.split("::")[1] if "::" in cid else cid
                docs.append({
                    "id": cid,
                    "kind": "dialogue",
                    "qid": qid,
                    "title": c.get("title", ""),
                    "text": txt,
                    "index_text": txt + " " + c.get("title", ""),
                })
    return docs


def tokenize(text):
    """中文分词 + 故障码作为不可切分强特征 token。"""
    t = text.lower()
    codes = [m.group(0).upper() for m in CODE_RE.finditer(text)]
    toks = []
    for w in jieba.lcut(t):
        w = w.strip()
        if not w or w in ("的", "了", "是", "和", "与", "及", "在", "有", "吗", "？", "?", "，", ",", "。", "、"):
            continue
        if len(w) >= 1:
            toks.append(w)
    # 故障码同时以大写原样加入（与文档侧一致）
    toks.extend(codes)
    return toks


def build_index(docs, k1=1.5, b=0.75):
    postings = {}
    dl = []
    for i, d in enumerate(docs):
        toks = tokenize(d["index_text"])
        dl.append(len(toks))
        tf = {}
        for w in toks:
            tf[w] = tf.get(w, 0) + 1
        for w, n in tf.items():
            postings.setdefault(w, []).append((i, n))
    avgdl = sum(dl) / max(1, len(dl))
    return {"k1": k1, "b": b, "postings": postings, "dl": dl,
            "avgdl": avgdl, "n_docs": len(docs)}


def main():
    docs = build_docs()
    with open(OUT_DOCS, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    idx = build_index(docs)
    with open(OUT_IDX, "wb") as f:
        pickle.dump(idx, f, protocol=4)
    kinds = {}
    for d in docs:
        kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
    print(f"docs={len(docs)} kinds={kinds} vocab={len(idx['postings'])} "
          f"avgdl={idx['avgdl']:.1f} index={OUT_IDX}")
    # 抽样自检
    for w in ["P0420", "P0135", "三元催化器", "失火"]:
        n = len(idx["postings"].get(w.lower(), idx["postings"].get(w, [])))
        print(f"  term '{w}': {n} docs")


if __name__ == "__main__":
    main()
