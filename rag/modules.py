# -*- coding: utf-8 -*-
"""增量模块 M2~M5（RAG Survey: Query Transformation / Rerank / Augmentation / Adaptive）。

全部为通用规则，不引用评测集标签；每个模块可独立开关，供单变量消融。
"""
import re
import sys
import os

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from retriever import extract_codes, tokenize, Hit

# ---------- M2：查询改写 / 故障码识别 ----------
SYNONYM = {
    "抖动": "失火 缺火 点火线圈",
    "顿挫": "变速箱 换挡 传动比",
    "没劲": "动力不足 加速无力",
    "费油": "油耗高 燃油修正 混合气",
    "汽油味": "EVAP 蒸发排放 碳罐 油箱",
    "异响": "异响 磨损 间隙",
    "水温低": "节温器 冷却液 水温",
    "故障灯": "故障码 发动机 排放",
    "打不着": "蓄电池 启动 电压",
    "亮了": "故障码 报警",
}


def m2_rewrite(query):
    """返回子查询列表。多码问题拆成逐码子查询（避免两份证据被同一长文档吃掉）。"""
    codes = extract_codes(query)
    subs = []
    if len(codes) >= 2:
        for c in dict.fromkeys(codes):
            subs.append(f"{c} 故障码 含义 成因 排查")
        subs.append(query)
    elif len(codes) == 1:
        subs.append(f"{codes[0]} 故障码 含义 成因 排查")
        subs.append(query)
    else:
        subs.append(query)
        exp = []
        for k, v in SYNONYM.items():
            if k in query:
                exp.append(v)
        if exp:
            subs.append(query + " " + " ".join(exp[:2]))
    return subs, {"codes": codes, "n_sub": len(subs)}


# ---------- M3：证据重排 + 干扰过滤 ----------
def _tokens(doc):
    # docs 是共享字典，缓存分词结果，避免 MMR 里重复 jieba 调用
    if "_tok" not in doc:
        doc["_tok"] = set(tokenize(doc["index_text"]))
    return doc["_tok"]


def m3_rerank(query, hits, retriever, top_k=2, code_boost=2.2,
              ensure_code_slots=True, rel_ratio=0.22, mmr_lambda=0.72,
              prefer_kind=None, off_kind_penalty=0.65):
    """重排：精确码字段加权 → 显式码必现 → 同来源去重 → 弱相关过滤 → MMR。

    prefer_kind / off_kind_penalty 供 M6 查询类型路由使用：无码症状题走案例通道时
    压制码卡，避免"码卡优先"把无码题也导向码卡（A3/A5 在 E3 回退的根因）。
    默认 None —— 历史配置（B0/A1~A5/B+）行为完全不变。
    """
    codes = list(dict.fromkeys(extract_codes(query)))
    code_set = set(codes)
    boosted = []
    for h in hits:
        s = h.score
        # 结构化字段匹配（BM25F 思想）：查询里显式出现的码，其码卡提权
        if code_set and h.doc["kind"] == "code_card" and h.doc.get("code") in code_set:
            s *= code_boost
        # 路由偏好：症状题优先案例，码题优先码卡
        if prefer_kind and h.doc["kind"] != prefer_kind:
            s *= off_kind_penalty
        boosted.append((h, s))
    boosted.sort(key=lambda x: -x[1])
    top_s = max((s for _, s in boosted), default=1.0)

    # 「显式码必现」：query 里写明的故障码，结构化兜底取回其知识卡。
    # 稀疏检索常因长问诊文档占满候选池而漏掉码卡，ID 精确召回是标准兜底。
    locked, locked_ids = [], set()
    if ensure_code_slots:
        for c in codes:
            idx = retriever.by_id.get(f"code::{c}")
            if idx is None:
                continue
            same = [x for x in boosted if x[0].doc["id"] == f"code::{c}"]
            s = same[0][1] if same else top_s
            locked.append((Hit(idx, s, retriever.doc(idx)), s))
            locked_ids.add(f"code::{c}")
    locked.sort(key=lambda x: -x[1])

    # 同来源去重（同一问诊 QID 只留最高分），且不与锁定码卡重复
    rest, seen_src = [], set()
    for h, s in boosted:
        if h.doc["id"] in locked_ids:
            continue
        src = h.doc.get("qid") or h.doc["id"]
        if src in seen_src:
            continue
        seen_src.add(src)
        rest.append((h, s))

    if not locked and not rest:
        return [], {"dropped": 0, "boosted_codes": codes}

    kept = [(h, s) for h, s in rest if s >= top_s * rel_ratio]
    chosen = list(locked[:top_k])
    pool = [(h, s) for h, s in kept if h.doc["id"] not in {x[0].doc["id"] for x in chosen}]
    while pool and len(chosen) < top_k:
        best, best_val = None, -1e9
        for h, s in pool:
            t = _tokens(h.doc)
            rel = s / max(top_s, 1e-9)
            sim = max((len(t & _tokens(c[0].doc)) / max(1, len(t | _tokens(c[0].doc)))
                       for c in chosen), default=0.0)
            val = mmr_lambda * rel - (1 - mmr_lambda) * sim
            if val > best_val:
                best, best_val = (h, s), val
        chosen.append(best)
        pool = [x for x in pool if x[0] is not best[0]]

    out = [h for h, _ in chosen]
    return out, {"dropped": len(hits) - len(out), "boosted_codes": codes,
                 "locked": list(locked_ids), "selected": [h.doc["id"] for h in out]}


# ---------- M4：引用有效性校验（生成后） ----------
CITE_RE = re.compile(r"参考资料\s*(\d+)")


def m4_verify(answer, n_docs):
    """校验答案里的「参考资料N」是否指向真实给出的资料。"""
    nums = [int(x) for x in CITE_RE.findall(answer or "")]
    bad = [n for n in nums if n < 1 or n > n_docs]
    return {
        "cited": sorted(set(nums)),
        "n_docs": n_docs,
        "invalid": bad,
        "valid_rate": round(1 - len(bad) / max(1, len(nums)), 4) if nums else None,
        "has_citation": bool(nums),
        "fake_cite_dlg": bool(re.search(r"dlg::|问诊记录\s*Q\d+", answer or "")),
    }


# ---------- M5：自适应检索门控 ----------
OOK_RE = re.compile(r"(天气|股票|菜谱|电影|旅游|诗词|翻译|写一段|讲个笑话|数学题)")


def m5_gate(query, hits, score_threshold=13.0, min_overlap=0.10, top_score=None):
    """判断是否值得检索；库外问题直接走拒答，避免硬塞无关证据。

    top_score：显式传入的相关性分数。M8 稠密融合后 hit.score 变成 RRF 分
    （量纲 0~0.03），不能与 BM25 阈值 13.0 直接比较，必须由调用方传入
    融合前的 BM25 top1 分数。
    """
    codes = extract_codes(query)
    top = hits[0].score if hits else 0.0
    if top_score is not None:
        top = top_score
    ood = bool(OOK_RE.search(query))
    qt = set(tokenize(query))
    overlap = max((len(qt & _tokens(h.doc)) / max(1, len(qt)) for h in hits[:5]),
                  default=0.0) if qt else 0.0
    base = {"top_score": round(top, 3), "lexical_overlap": round(overlap, 3)}
    if ood:
        return False, {**base, "reason": "out_of_domain"}
    if codes:
        return True, {**base, "reason": "explicit_code"}
    # 通用规则：检索结果与问题词面几乎不重合，说明知识库未覆盖该主题
    if overlap < min_overlap:
        return False, {**base, "reason": "no_lexical_overlap"}
    if top < score_threshold:
        return False, {**base, "reason": "low_relevance"}
    return True, {**base, "reason": "relevant"}
