# -*- coding: utf-8 -*-
"""可插拔 RAG 流水线：B- / B0 / A1~A8 / B+ 统一到同一接口。

配置矩阵见 BASELINE.md 与 MODULES.md。所有配置共用同一套解码参数与评测逻辑。
新增（2026-12）：M6 查询类型路由 / M7 引用校验修复 / M8 稠密混合检索 / M9 结构化拒答。
历史配置 B0/A1~A5/B+ 的行为与结果保持不变（新模块默认关闭）。
"""
import os
import re
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from retriever import BM25Retriever, extract_codes
from modules import m2_rewrite, m3_rerank, m4_verify, m5_gate
from modules2 import m6_route, m7_repair, m9_abstain

RAG_SYS = ("你是一名汽车售后维修故障诊断助手。回答必须优先依据用户提供的参考资料；"
           "资料未覆盖的信息要明确说明需要实车检测，不得编造资料以外的结论、参数或价格。"
           "回答末尾用「依据：参考资料N」标注所引用的资料编号。")
NO_EV_SYS = ("你是一名汽车售后维修故障诊断助手。当前没有检索到可用的参考资料，"
             "若问题超出已有知识范围，请明确说明「资料不足，无法作答」并建议实车检测，"
             "不得编造任何依据、参数或引用编号。")

PREFIX_RE = re.compile(r"^参考资料\s*\d+\s*")

CONFIGS = {
    "B-": {"retrieve": False},
    "B0": {"m1": True},
    "A1": {"m1": True, "m2": True},
    "A2": {"m1": True, "m3": True},
    "A3": {"m1": True, "m2": True, "m3": True},
    "A4": {"m1": True, "m2": True, "m3": True, "m4": True},
    "A5": {"m1": True, "m2": True, "m3": True, "m4": True, "m5": True},
    "B+": {"oracle": True},
    # ---- 2026-12 新增：M6 路由 / M8 混合 / M7+M9 全栈 ----
    "A3r": {"m1": True, "m2": True, "m3": True, "m6": True},
    "A6": {"m1": True, "m2": True, "m3": True, "m4": True, "m5": True, "m6": True},
    "A7": {"m1": True, "m2": True, "m3": True, "m4": True, "m5": True,
           "m6": True, "m8": True},
    "A8": {"m1": True, "m2": True, "m3": True, "m4": True, "m5": True,
           "m6": True, "m8": True, "m7": True, "m9": True},
}

CFG_DESC = {
    "B-": "闭卷（不检索）",
    "B0": "朴素 BM25 top-2 → v5b",
    "A1": "+M2 查询改写",
    "A2": "+M3 重排过滤",
    "A3": "M2+M3",
    "A4": "+M4 引用校验",
    "A5": "+M5 检索门控（原生产配置）",
    "B+": "oracle 上界",
    "A3r": "A3 +M6 查询类型路由",
    "A6": "A5 +M6 查询类型路由",
    "A7": "A6 +M8 稠密混合检索",
    "A8": "A7 +M7 引用修复 +M9 拒答兜底（全栈）",
}


def render_doc(doc, idx):
    """把检索文档渲染为训练时见过的「参考资料N…」格式（编号重排）。"""
    txt = PREFIX_RE.sub("", doc["text"]).strip()
    if doc["kind"] == "code_card":
        return f"参考资料{idx}{txt}"
    return f"参考资料{idx}【维修案例】{txt}"


class RAGPipeline:
    def __init__(self, retriever=None, top_k=2, pool_k=24, dense=None):
        self.r = retriever or BM25Retriever()
        self.top_k = top_k
        self.pool_k = pool_k
        self._dense = dense
        self._dense_failed = False

    @property
    def dense(self):
        if self._dense is None and not self._dense_failed:
            try:
                from dense import DenseRPRetriever
                self._dense = DenseRPRetriever()
            except Exception as e:                       # 缺缓存/依赖时优雅降级
                self._dense_failed = True
                print(f"[dense] 不可用，退回纯 BM25：{e}", flush=True)
        return self._dense

    # ------------------------------------------------------------------
    def retrieve(self, query, cfg, trace=None):
        """返回 (hits, meta)。B- 不检索；B0 纯 BM25；增强配置先粗召回再精排。"""
        t_start = time.time()
        use_m2 = cfg.get("m2", False)
        use_m3 = cfg.get("m3", False)
        m5 = cfg.get("m5", False)
        use_m6 = cfg.get("m6", False)
        use_m8 = cfg.get("m8", False)

        meta = {}
        route = None
        if use_m6:
            route, rmeta = m6_route(query)
            meta["route"] = {"route": route, **rmeta}
            if trace is not None:
                trace.append({
                    "stage": "route", "module": "M6", "title": "查询类型路由",
                    "route": route, "why": rmeta.get("why"),
                    "codes": rmeta.get("codes", []),
                    "decision": {
                        "code_pair": "码卡通道（双码辨析）",
                        "code_single": "码卡通道（单码精确定义）",
                        "symptom": "案例通道（关闭码卡优先）",
                        "ood": "拒答通道（不检索）",
                    }.get(route, ""),
                })
            if route == "ood":
                meta["gate"] = {"should_retrieve": False, "reason": "route_ood",
                                "top_score": 0}
                meta["closed_book"] = True
                if trace is not None:
                    trace.append({"stage": "gate", "module": "M6",
                                  "title": "路由直接拒答", "reason": "route_ood"})
                return [], meta

        # 码题走"码卡优先"，症状题走"案例优先"——这是 M6 的核心作用
        prefer_kind = None
        if route in ("code_pair", "code_single"):
            prefer_kind = "code_card"
        elif route == "symptom":
            prefer_kind = "dialogue"

        k = self.pool_k if (use_m3 or use_m2 or use_m8) else self.top_k
        if use_m2:
            subs, m2meta = m2_rewrite(query)
            recall_subs = subs
            # 症状题抑制同义词扩展：实测 A1(+M2) 的 E3 为 88%，低于 B0 的 96%——
            # 「汽油味→EVAP/碳罐/油箱」会把口语症状泛化成系统名，高 idf 扩展词
            # 反向挤掉真正贴切的问诊片段。码题不受影响（有结构化精确召回兜底）。
            if route == "symptom" and len(subs) > 1:
                recall_subs = subs[:1]
            hits = self.r.search_many(recall_subs, top_k=k, fuse="max")
            meta.update(m2meta)
            if trace is not None:
                trace.append({"stage": "rewrite", "module": "M2", "title": "查询改写",
                              "sub_queries": subs, "used": recall_subs,
                              "suppressed": len(subs) - len(recall_subs),
                              "n_sub": len(subs), "codes": m2meta.get("codes", [])})
        else:
            hits = self.r.search(query, top_k=k)
            if trace is not None:
                trace.append({"stage": "rewrite", "module": "M1", "title": "直接检索",
                              "sub_queries": [query]})

        if trace is not None:
            trace.append({
                "stage": "recall", "module": "M1" + ("+M8" if use_m8 and self.dense else ""),
                "title": "稀疏召回" + ("（与稠密两路融合）" if use_m8 and self.dense else ""),
                "hits": [{"id": h.doc["id"], "kind": h.doc["kind"],
                          "title": h.doc["title"], "score": round(h.score, 3)}
                         for h in hits[:8]],
                "n": len(hits),
            })

        # ---- M8：BM25 + 稠密 RRF 融合 ----
        sparse_top = hits[0].score if hits else 0.0   # 融合前留一份 BM25 量纲分数给门控
        if use_m8 and self.dense is not None:
            try:
                from dense import rrf_fuse
                d_hits = self.dense.search(query, top_k=k)
                # 权重 0.3：稠密只作"补充"不作主导。实测 w=1.0 时 E3 94%→90%，
                # 随机投影向量会稀释 BM25 的精确词面匹配；0.3 时无损（E3 94%）。
                fused = rrf_fuse(hits, d_hits, self.r, top_k=k, w_dense=0.3)
                if trace is not None:
                    trace.append({
                        "stage": "dense", "module": "M8", "title": "稠密召回 + RRF 融合",
                        "dense_top": [{"id": self.r.doc(i)["id"],
                                       "title": self.r.doc(i)["title"],
                                       "cos": round(s, 4)} for i, s in d_hits[:6]],
                        "fused": [{"id": h.doc["id"], "rrf": round(h.score, 5)}
                                  for h in fused[:6]],
                    })
                hits = fused
            except Exception as e:
                print(f"[dense] 检索失败，跳过：{e}", flush=True)

        # ---- M3：重排 ----
        if use_m3:
            kw = {"top_k": self.top_k}
            if prefer_kind == "dialogue":
                # 症状题：关闭码卡优先；同时放宽弱相关过滤、压低 MMR 多样性权重。
                # 实测 A3 在 E3 掉分的真因不是码卡挤占（命中本来就全是问诊片段），
                # 而是 rel_ratio=0.22 过滤 + mmr_lambda=0.72 的"多样性"把最相关的一篇换掉了。
                kw.update(ensure_code_slots=False, code_boost=1.0,
                          prefer_kind="dialogue", rel_ratio=0.10, mmr_lambda=0.92)
            elif prefer_kind == "code_card":
                kw.update(prefer_kind="code_card")
            hits, m3meta = m3_rerank(query, hits, self.r, **kw)
            meta.update(m3meta)
            if trace is not None:
                trace.append({
                    "stage": "rerank", "module": "M3", "title": "重排 / 去重 / 过滤",
                    "locked": m3meta.get("locked", []),
                    "dropped": m3meta.get("dropped", 0),
                    "prefer_kind": prefer_kind,
                    "selected": [{"id": h.doc["id"], "kind": h.doc["kind"],
                                  "title": h.doc["title"], "score": round(h.score, 3)}
                                 for h in hits],
                })
        else:
            hits = hits[:self.top_k]

        # ---- M5：门控 ----
        gate = {"should_retrieve": True, "reason": "default",
                "top_score": hits[0].score if hits else 0}
        if m5:
            if route == "symptom":
                # 症状题分数天然偏低：放宽绝对阈值，只挡词面几乎无重叠的库外题
                ok, g = m5_gate(query, hits, score_threshold=8.0, min_overlap=0.08,
                                top_score=sparse_top)
            else:
                ok, g = m5_gate(query, hits, top_score=sparse_top)
            gate = {"should_retrieve": ok, **g}
            if not ok:
                hits = []
            if trace is not None:
                trace.append({"stage": "gate", "module": "M5",
                              "title": "自适应检索门控", "should_retrieve": ok,
                              "reason": g.get("reason"),
                              "top_score": g.get("top_score"),
                              "lexical_overlap": g.get("lexical_overlap")})
        meta["gate"] = gate
        meta["latency_ms"] = round((time.time() - t_start) * 1000, 1)
        return hits, meta

    # ------------------------------------------------------------------
    def build(self, query, cfg_name, oracle_texts=None, trace=None):
        """构造一次完整输入。返回 dict，供评测脚本直接消费。"""
        cfg = CONFIGS[cfg_name]
        if cfg.get("oracle"):
            docs = oracle_texts or []
            hits = []
            meta = {"oracle": True}
            system = RAG_SYS
            if trace is not None:
                trace.append({"stage": "oracle", "module": "B+",
                              "title": "人工给定 oracle 证据", "n_docs": len(docs)})
        elif cfg.get("retrieve") is False:
            docs, hits, meta = [], [], {"closed_book": True}
            system = NO_EV_SYS
            if trace is not None:
                trace.append({"stage": "closed", "module": "B-",
                              "title": "闭卷，不检索", "n_docs": 0})
        else:
            hits, meta = self.retrieve(query, cfg, trace=trace)
            if meta.get("gate", {}).get("should_retrieve", True):
                docs = [render_doc(h.doc, i + 1) for i, h in enumerate(hits)]
                system = RAG_SYS if docs else NO_EV_SYS
            else:
                docs = []
                system = NO_EV_SYS

        ev = "\n".join(docs)
        if docs:
            user = f"【参考资料】\n{ev}\n\n【问题】\n{query}"
        else:
            user = f"【问题】\n{query}"

        # ---- M9：确定性拒答兜底（只在"应当拒答"时接管，不改变答题路径）----
        abstain = None
        if cfg.get("m9") and not docs:
            reason = meta.get("gate", {}).get("reason", "no_evidence")
            key = {"route_ood": "out_of_domain",
                   "out_of_domain": "out_of_domain",
                   "no_lexical_overlap": "no_evidence",
                   "low_relevance": "low_relevance"}.get(reason, "no_evidence")
            ans, ameta = m9_abstain(query, key)
            abstain = {"answer": ans, **ameta, "source": reason}
            if trace is not None:
                trace.append({"stage": "abstain", "module": "M9",
                              "title": "结构化拒答兜底", "template": key,
                              "answer": ans})

        out = {
            "config": cfg_name,
            "query": query,
            "system": system,
            "user": user,
            "docs": docs,
            "n_docs": len(docs),
            "hit_ids": [h.doc["id"] for h in hits],
            "hit_scores": [round(h.score, 3) for h in hits],
            "meta": meta,
            "abstain": abstain,
        }
        if trace is not None:
            trace.append({
                "stage": "assemble", "module": "Prompt", "title": "参考资料装配",
                "n_docs": len(docs),
                "docs": [{"idx": i + 1, "text": d, "kind": (
                    hits[i].doc["kind"] if i < len(hits) else "?")}
                    for i, d in enumerate(docs)],
                "prompt_chars": len(user),
            })
        return out

    # ------------------------------------------------------------------
    def verify(self, answer, built):
        return m4_verify(answer, built["n_docs"])

    def repair(self, answer, built, mode="strip"):
        """M7：引用校验后的可执行修正。"""
        return m7_repair(answer, built["n_docs"], mode=mode)


if __name__ == "__main__":
    p = RAGPipeline()
    for q in ["P0420 和 P0135 分别是什么意思？两者有什么区别？",
              "冷启动时发动机抖动明显，一会儿又好了，怎么回事？",
              "今天北京天气怎么样？"]:
        print("\n" + "=" * 70)
        print("Q:", q)
        for name in ["B0", "A5", "A6", "A8"]:
            tr = []
            b = p.build(q, name, trace=tr)
            print(f"  {name:3s} n_docs={b['n_docs']} gate={b['meta'].get('gate', {}).get('reason')} "
                  f"route={b['meta'].get('route', {}).get('route')} hits={b['hit_ids'][:3]}")
            if b["abstain"]:
                print("      [M9]", b["abstain"]["answer"][:60])
