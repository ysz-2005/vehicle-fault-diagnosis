# -*- coding: utf-8 -*-
"""纯问答界面后端：实时检索 + 真实生成（本地）/ 结论式抽取（降级）。

两种回答口径，页面上分别标注，绝不混用：
  1) 本地有 GPU + 4bit 权重 + RAFT adapter 时，用 Qwen2.5-0.5B-Instruct
     （output_rag2）按训练/评测同一套 prompt 生成答案 → answer_source="model"；
  2) 云端无模型时降级为「结论式抽取」：从检索到的技师判断句直接组织成
     回答问题的结论，不再堆砌原始对话 → answer_source="extractive"；
  3) 库外问题走 M9 确定性拒答 → answer_source="m9-template"。

本地：python server.py --port 5058
云端：由平台注入 PORT，监听 0.0.0.0（无模型时自动降级）
"""
import argparse
import os
import re
import sys
import threading
import time

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

BASE = os.path.dirname(os.path.abspath(__file__))
# 部署包内检索栈在 ./rag；本地开发时回落到 ../auto_qa/rag_stack
RAG = os.path.join(BASE, "rag")
if not os.path.isdir(RAG):
    RAG = os.path.join(os.path.dirname(BASE), "auto_qa", "rag_stack")
sys.path.insert(0, RAG)

from pipeline import CFG_DESC, RAGPipeline, RAG_SYS, NO_EV_SYS   # noqa: E402
from modules import m4_verify                    # noqa: E402
from modules2 import m7_repair                   # noqa: E402
from generator import Generator                 # noqa: E402
from retriever import extract_codes             # noqa: E402

app = Flask(__name__, static_folder=None)
CORS(app)

ALLOWED = ["B0", "A3", "A5", "A6", "A7", "A8"]
STATE = {"ready": False, "error": None, "docs": 0, "boot_s": None}
PIPE = None
GEN = Generator()
_LOCK = threading.Lock()


def get_pipe():
    global PIPE
    if PIPE is None:
        with _LOCK:
            if PIPE is None:
                t0 = time.time()
                PIPE = RAGPipeline()
                STATE["docs"] = len(PIPE.r.docs)
                STATE["boot_s"] = round(time.time() - t0, 2)
    return PIPE


def warm():
    try:
        get_pipe()
        STATE["ready"] = True
        print(f"[serve] index ready: {STATE['docs']} docs in {STATE['boot_s']}s", flush=True)
    except Exception as e:                                    # pragma: no cover
        STATE["error"] = f"{type(e).__name__}: {e}"
        print(f"[serve] warm-up failed: {STATE['error']}", flush=True)


def wait_ready(timeout=90.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if STATE["ready"]:
            return True
        if STATE["error"]:
            return False
        time.sleep(0.2)
    return STATE["ready"]


# ---------------------------------------------------------------- 结论式抽取
CODE_HEAD = re.compile(r"【故障码\s*([PUBC]\d{4})】(.+?)（(.+?)系统，严重程度：(.+?)）")
FIELD_KEYS = ["常见成因", "排查要点", "维修建议", "注意"]
SENT_SPLIT = re.compile(r"[。；;！!\n？?]+")
# 口语连词开头：抽出来当结论时读起来像半句话，去掉
CONNECT = re.compile(r"^(另外|还有|而且|其实|所以|但是|不过|然后|再有|此外|同时|当然|反正)"
                     r"[，,、\s]*")
# 技师的追问句（「空调制冷现在正常吗」）不是维修步骤，不能进排查顺序
QUESTION_TAIL = re.compile(r"(吗|呢|么|没有|是不是|好不好|行不行|对不对)$")
# 技师反问车主的信息采集句，也要排除（「现在什么故障」「哪年的车」）
TECH_Q = re.compile(r"(什么故障|什么车型|什么车|哪年|多少公里|什么现象)")
# 任何以疑问词开头的句子都是追问，不是判断（「为什么更换喷油嘴」「那为什么更换摆臂」）
ASK_HEAD = re.compile(r"^(为什么|为啥|为啥子|咋|怎么|怎样|哪|什么|是不是|有没有|"
                      r"多少|几|能不能|可不可以|那为什么|那怎么|那为|请问|谁是)")
SPEAKER = re.compile(r"^(车主|技师)[：:]\s*")

# ---- 问答界面专用：答案导向召回与结构化组织 ------------------------------
# A8 的 MMR 多样性重排是为「检索层指标」优化的（双码命中、防干扰），会把
# 口语症状题里真正含技师诊断的长句挤掉，只剩车主问句 —— 模型拿到问句自然
# 答不出来。问答界面单独做一次「以能否回答问题为准」的召回，口径独立，
# 不参与 rag_stack 里任何消融评测数字。
ANSWER_HINT = re.compile(
    r"(检查|先查|排查|建议|需要|应该|可能|一般是|估计|考虑|导致|引起|原因|办法|处理|"
    r"测量|试一下|不要|最好|首先|如果|压力|泄漏|压缩机|滤芯|管道|更换|清洗|调整|"
    r"制冷剂|氟利昂|雪种|冷凝器|蒸发箱|影响|取决于|不排除|会有|就是)")
GREETING = re.compile(r"^(你好|您好|谢谢|感谢您|嗯|哦|好的|请问|麻烦|不客气)[，,。！!\s：:]*")
CHECK = re.compile(r"(检查|先查|排查|测量|试一下|看看|测一下|查一下|读码)")
FIX = re.compile(r"(更换|换掉|换件|清洗|调整|补充|加注|清理|维修|保养)")
CAUSE = re.compile(r"(可能是|一般是|估计|原因是|导致|引起|造成|如果|不排除|取决于|影响|"
                   r"有可能是|基本就是|应该是|多数是|由于|因为)")
DOC_PREFIX = re.compile(r"^参考资料\s*\d+")
NOISE = re.compile(r"(发图片|\[图片\]|先忙|忙一会儿|第一时间回复|稍等|一会儿发|"
                   r"拍张|加个微信|留个电话|好评|稍后|发个图)")
# 安慰性空话：看似有「应该/问题」等词，实则没有任何诊断信息，绝不能当证据。
# 例：「哦，这个意思嘛，应该没有什么问题的」「没什么大问题」「应该没事」。
NO_ISSUE = re.compile(r"(没有(什么|啥|太大|什么大)?问题|没啥问题|应该没事|"
                      r"应该没啥|问题不大|不是什么问题|不碍事|没关系|这个意思嘛|"
                      r"不用担心|放心吧|问题不大|没事的)")


def _fields(text):
    pos = []
    for k in FIELD_KEYS:
        i = text.find(k + "：")
        if i >= 0:
            pos.append((i, k))
    pos.sort()
    out = {}
    for idx, (i, k) in enumerate(pos):
        start = i + len(k) + 1
        end = pos[idx + 1][0] if idx + 1 < len(pos) else len(text)
        out[k] = text[start:end].strip(" 。")
    return out


def _strip_prefix(t):
    return re.sub(r"^参考资料\s*\d+", "", t).strip()


_QID = {}


def qid_turns(qid, limit=8):
    """同一条问诊记录的相邻轮次（用于找技师的判断句，不再整段贴给用户）。"""
    if not _QID:
        for d in get_pipe().r.docs:
            if d.get("kind") == "dialogue":
                _QID.setdefault(d["qid"], []).append(d)
        for v in _QID.values():
            v.sort(key=lambda x: int(x["id"].rsplit("::", 1)[-1]))
    return (_QID.get(qid) or [])[:limit]


def _sentences(text):
    txt = SPEAKER.sub("", re.sub(r"\s+", " ", text).strip())
    return [s.strip() for s in SENT_SPLIT.split(txt) if len(s.strip()) > 6]


def _overlap(a, b):
    try:
        from retriever import tokenize
        sa, sb = set(tokenize(a)), set(tokenize(b))
        return len(sa & sb) / max(1, min(len(sa), len(sb)))
    except Exception:
        return 1.0


def _rel(query, s):
    """与问题的词面相关度（以问题词数归一，长句不吃亏）。"""
    try:
        from retriever import tokenize
        a, b = set(tokenize(query)), set(tokenize(s))
        return len(a & b) / max(1, len(a))
    except Exception:
        return 0.0


def _clean(s):
    return SPEAKER.sub("", re.sub(r"\s+", " ", s)).strip(" 。，,")


def tech_evidence(doc, query, limit=150):
    """把一条命中片段扩成「该问诊里技师的实质判断句」，保持训练时的短句格式。

    不把整条多轮对话塞进 prompt —— 0.5B 模型见到长上下文会退化成抄原文。
    """
    if doc.get("kind") != "dialogue":
        return _clean(doc["text"])[:limit]
    turns = qid_turns(doc["qid"]) if doc.get("qid") else []
    cand = []
    for t in turns:
        raw = t["text"].strip()
        if not re.match(r"^\s*技师[:：]", raw):
            continue
        # 一条技师发言里常混着「结论 + 追问 + 寒暄」，必须按句挑选，
        # 否则整段被当成证据，追问句会混进排查顺序。
        for s in _sentences(raw):
            s = CONNECT.sub("", s).strip(" ，,、")
            s = re.sub(r"(你好|您好|谢谢|在吗)$", "", s).strip(" ，,、")
            if len(s) < 7 or (len(s) < 16 and s.endswith("的")):
                continue          # 残句「不影响夏天制冷的」；长句以「的」收尾不能一刀切
            if (QUESTION_TAIL.search(s) or ASK_HEAD.search(s) or TECH_Q.search(s)
                    or re.match(r"^(请问|您|你)", s)):
                continue
            hit = bool(ANSWER_HINT.search(s))
            solid = bool(CHECK.search(s) or FIX.search(s))
            if NOISE.search(s) and not solid:
                continue
            if NO_ISSUE.search(s) and not solid:
                continue          # 「应该没有问题」之类安慰空话，无诊断信息，弃用
            if GREETING.match(s) and not hit:
                continue
            cand.append((_rel(query, s) + (0.30 if hit else 0.0)
                         + (0.25 if solid else 0.0), s))
    cand.sort(key=lambda x: -x[0])
    # 整条问诊里找不到实质技师判断时，宁可弃用这条，也不把寒暄/车主问句当证据
    return cand[0][1][:limit] if cand else ""


def answer_retrieve(query, pipe, k=3):
    """问答界面的证据召回：优先技师的实质诊断句，压低车主纯问句。

    返回 (docs, hit_ids)，docs 为「参考资料N…」格式，可直接重建训练同构 prompt。
    与 A8 消融口径相互独立，不参与任何评测数字。
    """
    from retriever import tokenize
    from modules import extract_codes
    codes = set(extract_codes(query))
    hits = pipe.r.search(query, top_k=30)
    # 带口语词（「P0300 是什么意思」）时，码卡会被「是什么意思」这类问诊对话
    # 淹没在 top-30 之外。用纯码单独检索一次，强制召回对应知识卡。
    cards = []
    if codes:
        code_hits = pipe.r.search(" ".join(sorted(codes)), top_k=10)
        cards = [h for h in code_hits
                 if h.doc.get("kind") == "code_card" and h.doc.get("code") in codes][:2]
    if not cards:
        cards = [h for h in hits if h.doc.get("kind") == "code_card"
                 and (not codes or h.doc.get("code") in codes)][:2]

    # 故障码知识卡本身已是完整结构化答案（系统归属 / 成因 / 排查 / 建议 / 注意），
    # 面向专业技师定位下，无需再召回口语化维修案例作佐证——那类案例常码写错、
    # 表述含糊，反而引入噪音。命中码卡时直接返回码卡。
    if cards:
        docs, ids = [], []
        for h in cards:
            ev = DOC_PREFIX.sub("", h.doc["text"]).strip()
            docs.append("参考资料%d%s" % (len(docs) + 1, ev))
            ids.append(h.doc["id"])
        return docs, ids

    qt = set(tokenize(query))
    scored = []
    for h in hits:
        d = h.doc
        if d.get("kind") == "code_card":
            continue
        t = d.get("text", "")
        tech = bool(re.match(r"^\s*技师[:：]", t))
        judge = bool(ANSWER_HINT.search(t))
        dt = set(tokenize(t))
        ov = len(qt & dt) / max(1, min(len(qt), len(dt)))
        s = h.score * (1.0 + 0.9 * (tech and judge) + 0.35 * ov)
        if not tech and not judge:
            s *= 0.55
        scored.append((s, h))
    scored.sort(key=lambda x: -x[0])
    picked, qids = [], set()
    for _, h in scored:
        qid = h.doc.get("qid") or h.doc["id"]
        if qid in qids:
            continue
        picked.append(h)
        qids.add(qid)
        if len(picked) >= k:
            break
    # 候选池：已选 + 剩余高分候选；逐条校验「有实质判断」再收录
    pool, seen = [], set()
    for h in picked + [x for _, x in scored]:
        d = h.doc
        key = d.get("qid") or d["id"]       # 同一条问诊只收一次，避免重复证据
        if key not in seen:
            seen.add(key)
            pool.append(h)
    docs, ids = [], []
    for h in pool:
        d = h.doc
        ev = tech_evidence(d, query)
        if not ev:
            continue
        if NOISE.search(ev) and not (CHECK.search(ev) or FIX.search(ev)):
            continue          # 寒暄 / 纯图片 / 约时间发图，不是诊断内容
        if NO_ISSUE.search(ev) and not (CHECK.search(ev) or FIX.search(ev)):
            continue          # 「应该没有问题」安慰空话，不是诊断证据
        if _rel(query, ev) < 0.10:
            continue          # 与问题几乎无词面重叠：BM25 高分也可能是跑题记录
        if not (CHECK.search(ev) or FIX.search(ev) or CAUSE.search(ev)
                or (ANSWER_HINT.search(ev) and not NOISE.search(ev))):
            continue          # 无判断的记录不进证据
        if len(docs) >= k:
            break
        docs.append("参考资料%d【维修案例】%s" % (len(docs) + 1, ev))
        ids.append(d["id"])
    return docs, ids


def compose_answer(query, docs, abstain, hit_ids=None):
    """把检索到的故障码知识卡组织成「结论 / 成因 / 排查 / 建议 / 依据」的直接回答。

    本系统面向专业技师，仅支持故障码诊断；所有内容均来自命中的真实知识卡，
    不引入资料外知识；原始记录由前端折叠区展示。
    """
    if abstain:
        return abstain.get("answer") or "资料不足，无法作答。建议实车检测。"
    n = len(docs)
    if n == 0:
        return ("**结论**：知识库中没有与该问题足够相关的记录，无法给出判断。\n"
                "**建议**：请面向技师输入标准故障码（如 P0300、P0455）。\n"
                "**依据**：无")

    hit_ids = hit_ids or []
    cards = []
    for i, d in enumerate(docs, 1):
        t = _strip_prefix(d)
        m = CODE_HEAD.search(t)
        if m:
            cards.append((i, m.group(1), m.group(2).strip(), m.group(3).strip(),
                          m.group(4).strip(), _fields(t)))

    junk = re.compile(r"(自检通过|无故障|正常|未定义)")
    cards = [c for c in cards if not junk.search(c[2])] or cards

    lines = []
    used = []

    # ---- 故障码题：结构化知识卡本身就是完整回答 ----
    if cards:
        i, code, name, sysname, sev, f = cards[0]
        used.append(i)
        lines.append(f"**结论**：与问题最匹配的是故障码 {code}「{name}」"
                     f"（{sysname}系统，严重程度：{sev}）。")
        if f.get("常见成因"):
            causes = [c.strip() for c in re.split(r"[；;]", f["常见成因"]) if c.strip()]
            lines.append("**可能原因**：" + "；".join(causes[:5]) + "。")
        if f.get("排查要点"):
            checks = [c.strip() for c in re.split(r"[；;]", f["排查要点"]) if c.strip()]
            lines.append("**排查顺序**：" + "；".join(checks[:5]) + "。")
        if f.get("维修建议"):
            lines.append("**维修建议**：" + f["维修建议"].strip("。") + "。")
        if f.get("注意"):
            lines.append("**注意**：" + f["注意"].strip("。") + "。")
        for i2, code2, name2, *_ in cards[1:]:
            used.append(i2)
            lines.append(f"（并列可能：故障码 {code2}「{name2}」，需读码确认。）")
        lines.append("**依据**：" + "、".join(f"参考资料{i}" for i in used) + "。")
        return "\n".join(lines)

    # ---- 非故障码输入：本系统面向专业技师，仅支持故障码诊断 ----
    lines.append("**结论**：未识别到有效的故障码。")
    lines.append("**建议**：请面向技师输入标准故障码（如 P0300、P0455），"
                 "系统将返回该码对应的系统归属、常见成因、排查顺序与维修建议。")
    lines.append("**依据**：无")
    return "\n".join(lines)


# ---------------------------------------------------------------- 路由
@app.route("/")
def index():
    return send_from_directory(BASE, "qa.html")


@app.route("/showcase")
def showcase():
    return send_from_directory(BASE, "index.html")


@app.route("/assets/<path:name>")
def assets(name):
    return send_from_directory(os.path.join(BASE, "assets"), name)


@app.route("/api/health")
def health():
    if not STATE["ready"] and not STATE["error"]:
        wait_ready(12)
    return jsonify({
        "ready": STATE["ready"],
        "error": STATE["error"],
        "mode": "generative-live" if GEN.status == "ready" else "retrieval-live",
        "model_loaded": GEN.status == "ready",
        "model_status": GEN.status,
        "model_error": GEN.error,
        "configs": ALLOWED,
        "docs": STATE["docs"],
        "boot_s": STATE["boot_s"],
        "note": ("实时检索 + 本地 4bit 模型生成" if GEN.status == "ready"
                 else "实时检索（无本地模型，结论式抽取）"),
    })


@app.route("/api/codes")
def codes():
    """返回知识库覆盖的全部故障码清单，供前端速查选择栏使用。"""
    if not STATE["ready"] and not STATE["error"]:
        wait_ready(12)
    codes = STATE.get("codes")
    if codes is None:
        pipe = get_pipe()
        cards = [d for d in pipe.r.docs if d.get("kind") == "code_card"]
        codes = sorted(set(d.get("code") for d in cards if d.get("code")))
        STATE["codes"] = codes
    return jsonify({"codes": codes, "count": len(codes)})


@app.route("/api/ask", methods=["POST"])
def ask():
    d = request.get_json(force=True) or {}
    q = (d.get("q") or "").strip()
    cfg = d.get("cfg", "A8")
    if not q:
        return jsonify({"error": "请输入问题"}), 400
    if len(q) > 200:
        q = q[:200]
    if cfg not in ALLOWED:
        cfg = "A8"
    if not wait_ready(90):
        return jsonify({"error": "检索索引仍在加载，请稍后重试",
                        "detail": STATE["error"]}), 503

    t0 = time.time()
    trace = []
    built = get_pipe().build(q, cfg, trace=trace)
    answer_model = None
    m7 = {"applied": False}
    fallback = None

    if built["abstain"]:
        docs, hit_ids = built["docs"], built["hit_ids"]
        system, user = built["system"], built["user"]
        answer = built["abstain"]["answer"]
        source = "m9-template"
    else:
        # 问答界面专用证据召回：把「含技师诊断、能回答问题」的资料选进来。
        # A8 的 MMR 重排只优化检索层指标，会留下车主问句，模型无从作答。
        # 该口径独立于消融评测，不参与任何评测数字。
        docs, hit_ids = answer_retrieve(q, get_pipe(), k=3)
        # 库外故障码兜底：问题里识别到「P/B/C/U + 4位数字」的码格式，但
        # 检索结果里没有对应知识卡 → 该码不在知识库中，明确拒答，绝不退回
        # 到无关问诊记录硬凑答案。
        q_codes = extract_codes(q)
        if q_codes:
            doc_codes = {m.group(1).upper() for d in docs
                         for m in [CODE_HEAD.search(d)] if m}
            missing = [c for c in q_codes if c not in doc_codes]
            if missing:
                answer = ("**结论**：故障码 " + "、".join(missing) +
                          " 暂不在当前知识库（121 个故障码）中，无法给出诊断。\n"
                          "**建议**：请核对故障码是否正确，或换用知识库内收录的标准故障码（如 P0300、P0455）。\n"
                          "**依据**：无（知识库未收录该码）")
                return jsonify({
                    "config": cfg,
                    "desc": CFG_DESC.get(cfg, ""),
                    "query": q,
                    "system": NO_EV_SYS,
                    "user": "【问题】\n" + q,
                    "docs": [],
                    "n_docs": 0,
                    "hit_ids": [],
                    "hit_scores": built["hit_scores"],
                    "meta": built["meta"],
                    "abstain": None,
                    "trace": trim(trace),
                    "answer": answer,
                    "answer_source": "m9-template",
                    "answer_model": None,
                    "model_status": GEN.status,
                    "fallback": "code_not_in_kb",
                    "verify": {"cited": [], "n_docs": 0, "invalid": [],
                               "has_citation": False, "fake_cite_dlg": False},
                    "m7": m7,
                    "elapsed": round(time.time() - t0, 2),
                })
        system = RAG_SYS if docs else NO_EV_SYS
        user = ("【参考资料】\n" + "\n".join(docs) + "\n\n【问题】\n" + q) if docs \
            else ("【问题】\n" + q)
        n = len(docs)

        # ① 确定性结构化组织：全部来自命中资料，稳定、可追溯
        structured = compose_answer(q, docs, None, hit_ids)

        # ② 本地模型生成：保留真实生成能力，但须通过质量门控。
        # 故障码知识卡本身就是完整结构化答案，无需再让 0.5B 模型复述一遍。
        has_card = any(CODE_HEAD.search(d) for d in docs)
        if GEN.status == "loading":
            GEN.wait(timeout=40)
        if GEN.status == "ready" and docs and not has_card:
            answer_model = GEN.generate(system, user, max_new_tokens=170)
        cand = None
        if answer_model:
            cand = answer_model
            v = m4_verify(cand, n)
            if v.get("invalid"):
                fixed, act = m7_repair(cand, n, mode="strip")
                cand = fixed
                m7 = {"applied": True, "action": act.get("action"),
                      "invalid": act.get("invalid")}
            cited = sorted({int(x) for x in re.findall(r"参考资料\s*(\d+)", cand)})
            cited = [i for i in cited if 1 <= i <= n] or [1]
            refs_used = "、".join(f"参考资料{i}" for i in cited)
            if not re.search(r"依据\*{0,2}\s*[:：]", cand):
                tail = cand.rstrip()
                if tail and tail[-1] not in "。！？.!?":
                    tail += "。"
                cand = tail + "\n**依据**：" + refs_used + "。"

        # ③ 合成：模型给「自然语言结论」，资料给「可执行的排查步骤」。
        # 0.5B 模型直接综合多条资料不可靠（会抄单句、标错依据），但它的单句
        # 结论往往比摘录更像回答。只有结论与证据有词面重叠、且不否认资料时
        # 才采用；否则整条回退到结构化答案，绝不呈现无依据的模型发挥。
        answer, source = structured, "extractive"
        fallback = "model_skipped_code_card" if has_card else "model_unavailable"
        if cand:
            fallback = None
            m = re.search(r"\*{0,2}结论\*{0,2}\s*[:：]\s*(.+)", cand)
            txt = m.group(1).strip().rstrip("。") if m else ""
            evs = [DOC_PREFIX.sub("", d) for d in docs]
            ev_rel = max((_overlap(txt, e) for e in evs), default=0.0) if txt else 0.0
            ok = (8 <= len(txt) <= 180 and ev_rel >= 0.10
                  and not re.search(r"(无法|未检索|资料不足|没有给出|不确定)", txt)
                  and "参考资料" not in txt and "｜" not in txt)
            if ok:
                lines = []
                for ln in structured.split("\n"):
                    lines.append(("**结论**：" + txt + "。") if ln.startswith("**结论**") else ln)
                answer = "\n".join(lines)
                source = "hybrid"
            else:
                fallback = "model_conclusion_rejected"

    n_docs = len(docs)
    return jsonify({
        "config": cfg,
        "desc": CFG_DESC.get(cfg, ""),
        "query": q,
        "system": system,
        "user": user,
        "docs": docs,
        "n_docs": n_docs,
        "hit_ids": hit_ids,
        "hit_scores": built["hit_scores"],
        "meta": built["meta"],
        "abstain": built["abstain"],
        "trace": trim(trace),
        "answer": answer,
        "answer_source": source,
        "answer_model": answer_model,
        "model_status": GEN.status,
        "fallback": fallback,
        "verify": m4_verify(answer, 0 if built["abstain"] else n_docs),
        "m7": m7,
        "elapsed": round(time.time() - t0, 2),
    })


def trim(trace):
    out = []
    for st in trace:
        s = dict(st)
        for k in ("hits", "selected", "fused"):
            if isinstance(s.get(k), list) and len(s[k]) > 6:
                s[k] = s[k][:6]
        if isinstance(s.get("dense_top"), list) and len(s["dense_top"]) > 5:
            s["dense_top"] = s["dense_top"][:5]
        out.append(s)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 5058)))
    ap.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    ap.add_argument("--no-preload", action="store_true")
    ap.add_argument("--no-model", action="store_true",
                    help="禁用本地生成模型（强制走结论式抽取）")
    a = ap.parse_args()
    if not a.no_preload:
        threading.Thread(target=warm, daemon=True).start()
    GEN.start(enabled=not a.no_model)
    print(f"[serve] http://{a.host}:{a.port}  (rag={RAG}, gen={GEN.status})", flush=True)
    app.run(host=a.host, port=a.port, threaded=True, debug=False)
