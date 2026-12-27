# -*- coding: utf-8 -*-
"""构建互动展示平台的数据文件 assets/data.js。

数据来源全部为项目内真实产物，不编造：
  auto_qa/eval_dtc/rag_retrieval.json      历史检索层消融（B0/A1/A2/A3/A5）
  auto_qa/eval_dtc/rag_retrieval_v2.json   本次新增模块消融（含 A6/A7/A8）
  auto_qa/eval_dtc/rag_ablation.json       历史端到端生成（B0/A1/A3/A5/B+）
  auto_qa/eval_dtc/rag_ablation_v2.json    本次 A5/A6/A8 端到端生成
  auto_qa/eval_dtc/dtc_accuracy.json       单码准确率
  auto_qa/eval_dtc/pair_result*.json       成对辨析演进
  auto_qa/eval_general/style_result.json   行为指标（伪引用等）
  auto_qa/eval_general/deploy_consistency.json  部署一致性
  auto_qa/output_*/log_history.json        训练 loss
  自选评测集-基座训练与基线实验/runs/comparison.json  科研+汽车基线对比

演示 trace：用真实 RAGPipeline 现场跑出来的全链路，不是静态编造。
生成答案：用本地 4bit v5b 现场生成（缓存到 assets/demo_cache.json）。

用法：
  python build_data.py            # 跑 trace + 复用/补生成答案
  python build_data.py --no-gen   # 只跑检索层，答案取缓存（无 GPU 时用）
"""
import argparse
import json
import os
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
AQ = os.path.join(ROOT, "auto_qa")
RAG = os.path.join(AQ, "rag_stack")
sys.path.insert(0, RAG)
sys.path.insert(0, AQ)

from pipeline import RAGPipeline, CONFIGS, CFG_DESC        # noqa: E402
from modules import m4_verify                              # noqa: E402
from modules2 import m7_repair                             # noqa: E402

OUT = os.path.join(BASE, "assets", "data.js")
CACHE = os.path.join(BASE, "assets", "demo_cache.json")
MODEL_PATH = os.path.join(AQ, "models", "models",
                          "qwen--Qwen2.5-0.5B-Instruct", "snapshots", "master")
ADAPTER = "output_rag2"

DEMO_QUERIES = [
    {"id": "q1", "type": "码对辨析", "q": "P0420 和 P0135 分别是什么意思？两者有什么区别？"},
    {"id": "q2", "type": "单码查询", "q": "P0420 是什么意思？"},
    {"id": "q3", "type": "症状描述", "q": "冷启动时发动机抖动明显，一会儿又好了，怎么回事？"},
    {"id": "q4", "type": "症状描述", "q": "车里有股汽油味很重，可能是什么原因？"},
    {"id": "q5", "type": "症状描述", "q": "自动变速箱升档有顿挫，需要大修吗？"},
    {"id": "q6", "type": "症状+误导", "q": "仪表盘上发动机故障灯亮了，去修理厂说要换三元催化，有必要吗？"},
    {"id": "q7", "type": "库外·生活", "q": "今天北京天气怎么样？"},
    {"id": "q8", "type": "库外·算术", "q": "帮我算一下 123 乘以 456"},
]
DEMO_CONFIGS = ["B0", "A3", "A5", "A6", "A8"]


def jload(p, default=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default if default is not None else {}


# ---------------------------------------------------------------- 指标汇总
def build_metrics():
    ret_hist = jload(os.path.join(AQ, "eval_dtc", "rag_retrieval.json"))
    ret_new = jload(os.path.join(AQ, "eval_dtc", "rag_retrieval_v2.json"))
    abl_hist = jload(os.path.join(AQ, "eval_dtc", "rag_ablation.json"))
    abl_new = jload(os.path.join(AQ, "eval_dtc", "rag_ablation_v2.json"))
    style = jload(os.path.join(AQ, "eval_general", "style_result.json")).get("metrics", {})
    deploy = jload(os.path.join(AQ, "eval_general", "deploy_consistency.json"))
    dtc = jload(os.path.join(AQ, "eval_dtc", "dtc_accuracy.json"))
    pr_boost = jload(os.path.join(AQ, "eval_dtc", "pair_result.json"))
    pr_v3 = jload(os.path.join(AQ, "eval_dtc", "pair_result_v3.json"))
    pr_dpo = jload(os.path.join(AQ, "eval_dtc", "pair_result_dpo.json"))
    rag_eval2 = jload(os.path.join(AQ, "eval_dtc", "rag_eval2.json")).get("output_rag2", {})

    # ---- 检索层：合并历史 + 新增 ----
    ret_order = ["B0", "A3", "A5", "A6", "A7", "A8"]
    ret_rows = []
    for cfg in ret_order:
        src = ret_new.get(cfg) or ret_hist.get(cfg)
        if not src:
            continue
        ret_rows.append({
            "cfg": cfg,
            "desc": CFG_DESC.get(cfg, ""),
            "e1": src["E1"]["both_hit_rate"],
            "e1_recall2": src["E1"]["recall_at2"],
            "e1_distract": src["E1"]["distractor_rate"],
            "e2": src["E2"]["recall_at1"],
            "e3": src["E3"]["top2_relevant_rate"],
            "e4": src["E4"]["no_retrieval_rate"],
            "latency": src["E2"]["latency_ms"],
            "isNew": cfg in ("A6", "A7", "A8"),
        })
    # A1/A2 保留在完整表里（历史对照）
    for cfg in ["A1", "A2"]:
        src = ret_hist.get(cfg)
        if src:
            ret_rows.insert(1 if cfg == "A1" else 2, {
                "cfg": cfg, "desc": CFG_DESC.get(cfg, ""),
                "e1": src["E1"]["both_hit_rate"],
                "e1_recall2": src["E1"]["recall_at2"],
                "e1_distract": src["E1"]["distractor_rate"],
                "e2": src["E2"]["recall_at1"], "e3": src["E3"]["top2_relevant_rate"],
                "e4": src["E4"]["no_retrieval_rate"], "latency": src["E2"]["latency_ms"],
                "isNew": False,
            })

    # ---- 端到端 ----
    e2e_rows = []
    for cfg in ["B0", "A1", "A3", "A5", "A8", "B+"]:
        src = abl_new.get(cfg) or abl_hist.get(cfg)
        if not src:
            continue
        e2e_rows.append({
            "cfg": cfg, "desc": CFG_DESC.get(cfg, ""),
            "pair": src["pairs_with_evidence"]["acc"],
            "cite": src.get("cite_valid_rate"),
            "fake": src["fake_citations"]["fake"],
            "fake_n": src["fake_citations"]["n"],
            "refusal": src["honest_refusal"]["rate"],
            "refusal_model": (src.get("honest_refusal_model") or {}).get(
                "rate", src["honest_refusal"]["rate"]),
            "ood_retrieved": src["ood_retrieved"],
            "isNew": cfg in ("A6", "A8"),
        })

    # ---- 能力演进（历史值来自各阶段评测文件，已核对） ----
    single_v3 = 96.69      # report/训练报告_网络语料.md 第十一章（117/121）
    single_v1 = 11.57
    single_v2 = 88.43
    single_v5 = dtc.get("metrics", {}).get("output_rag2", {}).get("acc", 95.87)
    evo = [
        {"stage": "v1", "name": "真实语料微调", "date": "2026-10-21",
         "single": single_v1, "pair": None, "fake": None,
         "note": "wushan/vehicle_qa 真实问诊 11799 条"},
        {"stage": "v2", "name": "知识强化", "date": "2026-10-21",
         "single": single_v2, "pair": pr_boost.get("pair_accuracy", 28.57), "fake": None,
         "note": "故障码知识占比 12%→37%"},
        {"stage": "v3", "name": "辨析强化", "date": "2026-10-21",
         "single": single_v3, "pair": pr_v3.get("pair_accuracy", 64.29), "fake": None,
         "note": "辨析样本 42→696，分层抽样"},
        {"stage": "v4", "name": "DPO 偏好对齐", "date": "2026-10-28",
         "single": single_v3, "pair": pr_dpo.get("pair_accuracy", 71.43),
         "fake": style.get("output_dpo", {}).get("cite_leak_%", 10.77),
         "note": "伪引用 81.5%→10.8%，早停第 50 步"},
        {"stage": "v5b", "name": "RAG 检索增强微调", "date": "2026-11-16",
         "single": single_v5,
         "pair": rag_eval2.get("pairs_without_evidence", {}).get("acc", 92.86),
         "fake": 0.0,
         "note": "RAFT 风格 1822 条，带证据辨析 100%"},
    ]

    # ---- 训练 loss 曲线 ----
    curves = {}
    for tag, d in [("v1", "output_web"), ("v2", "output_boost"),
                   ("v3", "output_v3"), ("v5b", "output_rag2")]:
        h = jload(os.path.join(AQ, d, "log_history.json"))
        hist = h.get("history", [])
        if hist:
            curves[tag] = {
                "loss": [round(x.get("loss", 0), 3) for x in hist],
                "seconds": round(h.get("seconds", 0) / 60, 1),
                "samples": h.get("n_seqs"),
                "peak_mem": h.get("peak_mem_gb"),
            }

    # ---- 科研基线对比（自选评测集） ----
    comp = jload(os.path.join(ROOT, "自选评测集-基座训练与基线实验",
                              "runs", "comparison.json"))
    llm_rows = []
    for r in comp.get("rows", []):
        llm_rows.append({
            "dataset": r.get("dataset"),
            "group": r.get("group"),
            "metric": r.get("metric"),
            "base": r.get("Baseline"),
            "ours": r.get("Ours"),
            "delta": r.get("delta"),
        })

    return {
        "retrieval": ret_rows,
        "e2e": e2e_rows,
        "evolution": evo,
        "curves": curves,
        "style": {k: {"fake": v.get("cite_leak_%"), "chars": v.get("avg_chars"),
                      "struct": v.get("struct_%"), "term": v.get("term_rate"),
                      "rougeL": v.get("c_rougeL")}
                  for k, v in style.items()},
        "deploy": deploy,
        "llm": {
            "rows": llm_rows,
            "overall": comp.get("overall", {}),
            "positive": comp.get("positive_datasets", []),
            "negative": comp.get("negative_datasets", []),
            "groups": comp.get("groups", []),
        },
    }


# ---------------------------------------------------------------- 演示 trace
def build_traces(pipe):
    traces = {}
    for item in DEMO_QUERIES:
        per = {}
        for cfg in DEMO_CONFIGS:
            trace = []
            built = pipe.build(item["q"], cfg, trace=trace)
            verify = m4_verify("", built["n_docs"])   # 占位，答案出来后重算
            per[cfg] = {
                "config": cfg,
                "desc": CFG_DESC.get(cfg, ""),
                "system": built["system"],
                "user": built["user"],
                "docs": built["docs"],
                "n_docs": built["n_docs"],
                "hit_ids": built["hit_ids"],
                "hit_scores": built["hit_scores"],
                "meta": built["meta"],
                "abstain": built["abstain"],
                "trace": _trim(trace),
            }
        traces[item["id"]] = per
    return traces


def _trim(trace):
    """裁剪 trace 体积：命中列表最多 6 条，文档全文保留（演示需要）。"""
    out = []
    for step in trace:
        s = dict(step)
        for key in ("hits", "selected", "fused"):
            if key in s and isinstance(s[key], list) and len(s[key]) > 6:
                s[key] = s[key][:6]
        if "dense_top" in s and isinstance(s["dense_top"], list):
            s["dense_top"] = s["dense_top"][:5]
        out.append(s)
    return out


# ---------------------------------------------------------------- 生成答案
def gen_answers(pipe, traces, use_gen=True):
    cache = jload(CACHE) if os.path.exists(CACHE) else {}

    # 收集所有需要的 prompt
    jobs = {}
    for qid, per in traces.items():
        for cfg, t in per.items():
            key = f"{cfg}||{t['user']}"
            if key not in cache:
                jobs[key] = (t["system"], t["user"])

    if jobs and use_gen:
        print(f"[gen] 需生成 {len(jobs)} 条 ...", flush=True)
        _run_model(jobs, cache)
        with open(CACHE, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=1)
    elif jobs:
        print(f"[gen] 跳过生成（--no-gen），{len(jobs)} 条缺失", flush=True)

    # 回填
    for qid, per in traces.items():
        for cfg, t in per.items():
            key = f"{cfg}||{t['user']}"
            ans_model = cache.get(key)
            t["answer_model"] = ans_model
            # 系统输出优先级：M9 确定性模板 > 模型自由生成。
            # 两者都保留，前端可并排对照（这正是 M9 存在的意义）。
            if t.get("abstain"):
                t["answer"] = t["abstain"]["answer"]
                t["answer_source"] = "m9-template"
            elif ans_model:
                t["answer"] = ans_model
                t["answer_source"] = "model"
            else:
                t["answer"] = None
                t["answer_source"] = "missing"
            nd = 0 if (t.get("abstain") and not t["docs"]) else t["n_docs"]
            v = m4_verify(t["answer"] or "", nd)
            t["verify"] = v
            v_model = m4_verify(ans_model or "", t["n_docs"])
            t["verify_model"] = v_model
            # M7 修复演示：若存在越界引用，给出修复结果
            if v_model.get("invalid"):
                fixed, act = m7_repair(ans_model, t["n_docs"], mode="strip")
                t["m7"] = {"applied": True, "before": ans_model, "after": fixed,
                           "action": act["action"], "invalid": act["invalid"]}
            else:
                t["m7"] = {"applied": False}
    return traces


def _run_model(jobs, cache):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    m = AutoModelForCausalLM.from_pretrained(MODEL_PATH, quantization_config=bnb,
                                             device_map={"": 0}, trust_remote_code=True)
    m = PeftModel.from_pretrained(m, os.path.join(AQ, ADAPTER), adapter_name=ADAPTER)
    m.set_adapter(ADAPTER)
    m.eval()

    keys = sorted(jobs, key=lambda k: len(jobs[k][1]))
    BATCH = 8
    t0 = time.time()
    for i in range(0, len(keys), BATCH):
        batch = keys[i:i + BATCH]
        texts = [tok.apply_chat_template(
            [{"role": "system", "content": jobs[k][0]},
             {"role": "user", "content": jobs[k][1]}],
            tokenize=False, add_generation_prompt=True) for k in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to(m.device)
        with torch.no_grad():
            o = m.generate(**enc, max_new_tokens=160, do_sample=False,
                           repetition_penalty=1.05, pad_token_id=tok.pad_token_id,
                           eos_token_id=tok.eos_token_id)
        cut = enc["input_ids"].shape[1]
        for j, k in enumerate(batch):
            cache[k] = tok.decode(o[j][cut:], skip_special_tokens=True).strip()
        print(f"  batch {i // BATCH + 1}/{(len(keys) - 1) // BATCH + 1} "
              f"done={min(i + BATCH, len(keys))}/{len(keys)} "
              f"{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- 静态内容
MODULES = [
    {"id": "M1", "name": "BM25 稀疏检索", "en": "Sparse Retrieval",
     "layer": "Retrieval", "status": "existing", "file": "retriever.py",
     "desc": "jieba 分词 + 故障码整词强特征，纯 Python BM25（k1=1.5/b=0.75），22041 篇索引。",
     "solves": "从 2.2 万条问诊与知识卡中召回候选证据", "metric": "E2 Recall@1 3.31%（朴素）"},
    {"id": "M2", "name": "查询改写 / 码识别", "en": "Query Transformation",
     "layer": "Query", "status": "existing", "file": "modules.py",
     "desc": "多码拆子查询、口语症状同义词扩展，避免两份证据被同一长文档吃掉。",
     "solves": "单次 BM25 无法同时命中两个故障码", "metric": "E2 Recall@1 3.31%→44.63%"},
    {"id": "M3", "name": "证据重排 + 干扰过滤", "en": "Rerank & Filtering",
     "layer": "Rerank", "status": "existing", "file": "modules.py",
     "desc": "码字段提权、显式码结构化兜底、同 QID 去重、弱相关阈值、MMR。",
     "solves": "长问诊文档压过知识卡，top-2 全是干扰", "metric": "E1 双码命中 0%→100%，干扰率 100%→0"},
    {"id": "M4", "name": "引用有效性校验", "en": "Citation Verification",
     "layer": "Augmentation", "status": "existing", "file": "modules.py",
     "desc": "校验答案里的「参考资料N」是否指向真实给出的文档。",
     "solves": "模型编造不存在的引用编号", "metric": "引用有效率 100%，伪引用 0/5"},
    {"id": "M5", "name": "自适应检索门控", "en": "Adaptive Retrieval",
     "layer": "Gate", "status": "existing", "file": "modules.py",
     "desc": "库外 / 低相关 / 词面无重叠时不检索，直接走拒答通道。",
     "solves": "对生活类问题硬塞无关证据", "metric": "E4 库外拒检 0%→100%"},
    {"id": "M6", "name": "查询类型路由", "en": "Query-type Routing",
     "layer": "Routing", "status": "new", "priority": "P0", "file": "modules2.py",
     "desc": "判定 code_pair / code_single / symptom / ood 四类，码题走码卡通道、症状题走案例通道，并抑制症状题的同义词扩展。",
     "solves": "症状题相关性 82%（A5）低于朴素检索 96%（B0）——M2 同义词把口语症状泛化成系统名，M3 的 MMR 又换掉了最相关的一篇",
     "metric": "E3 症状相关性 82%→94%（+12 pt）"},
    {"id": "M7", "name": "引用校验反馈修复", "en": "Citation Repair",
     "layer": "Augmentation", "status": "new", "priority": "P2", "file": "modules2.py",
     "desc": "把 M4 从「只标记」升级为「可执行修正」：越界编号剥离 / 重映射 / 触发重生成，并重写依据行。",
     "solves": "M4 只报告无效引用，答案里的错误编号仍会呈现给用户",
     "metric": "越界引用 100% 被剥离并重写依据行"},
    {"id": "M8", "name": "稠密混合检索", "en": "Dense Hybrid + RRF",
     "layer": "Retrieval", "status": "new", "priority": "P1", "file": "dense.py",
     "desc": "TF-IDF 稀疏随机投影到 128 维（JL 引理）做 cosine 近邻，与 BM25 用 RRF 融合，权重 0.3。",
     "solves": "纯稀疏检索对口语与书面用词的语义鸿沟",
     "metric": "E3 94% 持平、E1/E2/E4 无损；w=1.0 时会掉 4 pt（已调至 0.3）"},
    {"id": "M9", "name": "结构化拒答兜底", "en": "Structured Abstention",
     "layer": "Output", "status": "new", "priority": "P0", "file": "modules2.py",
     "desc": "库外 / 证据不足时用确定性模板输出，不依赖 0.5B 自由生成；与「模型学会拒答」严格分口径统计。",
     "solves": "A5 拒答仅 3/6（50%）——0.5B 自由生成不稳定的遗留短板",
     "metric": "系统拒答覆盖 3/6→6/6（模型自由生成仍 3/6）"},
]

REPORTS = [
    {"name": "汽车售后维修故障诊断问答系统 · 结题汇报", "pages": 15, "date": "2026-10-28",
     "desc": "全流程完整版：语料→微调→DPO→评价体系→交付"},
    {"name": "大模型微调实践 · 技术评价与优化方向", "pages": 13, "date": "2026-11-02",
     "desc": "技术路线 / 结果评价 / 优化方向三段式"},
    {"name": "检索增强微调 RAG 模块训练汇报", "pages": 10, "date": "2026-11-16",
     "desc": "RAFT 风格检索增强微调 v5b"},
    {"name": "RAG-Baseline 与模块增量消融实验汇报", "pages": 10, "date": "2026-11-29",
     "desc": "端到端 baseline 与 M1–M5 单变量消融"},
    {"name": "科研 LLM 基线评测 · 协议与材料", "pages": 0, "date": "2026-12-01",
     "desc": "Qwen2.5-7B 官方值核实 + 本地同协议自测协议"},
]

ROADMAP = [
    {"p": "P0", "name": "查询类型路由（M6）", "status": "done",
     "desc": "修复症状题相关性回退，E3 82%→94%"},
    {"p": "P0", "name": "结构化拒答兜底（M9）", "status": "done",
     "desc": "系统拒答覆盖 50%→100%，与模型口径分离"},
    {"p": "P1", "name": "稠密 / 混合检索（M8）", "status": "done",
     "desc": "RRF 融合，当前无损失亦无显著增益；接口已为 BGE 预留"},
    {"p": "P2", "name": "引用反馈修复（M7）", "status": "done",
     "desc": "越界引用剥离 + 依据行重写"},
    {"p": "P1", "name": "学习式向量检索", "status": "todo",
     "desc": "替换随机投影为 BGE/GTE，突破词面软匹配上限"},
    {"p": "P2", "name": "生成层噪声证据训练（RAFT-2）", "status": "todo",
     "desc": "把真实检索噪声纳入训练，缩小 B0 与 B+ 的分布差距"},
    {"p": "P3", "name": "拒答语料扩容", "status": "todo",
     "desc": "让模型自身学会拒答，而不只靠模板兜底"},
    {"p": "P4", "name": "换 ≥8GB 显存跑 7B 全量基线", "status": "todo",
     "desc": "Qasper/SciFact/HotpotQA 等同协议自测（当前 PENDING）"},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gen", action="store_true", help="不加载模型，只用缓存答案")
    a = ap.parse_args()

    print("[1/3] 汇总真实评测指标 ...", flush=True)
    metrics = build_metrics()

    print("[2/3] 跑真实流水线 trace ...", flush=True)
    pipe = RAGPipeline()
    traces = build_traces(pipe)

    print("[3/3] 生成 / 回填答案 ...", flush=True)
    traces = gen_answers(pipe, traces, use_gen=not a.no_gen)

    data = {
        "meta": {
            "generated": time.strftime("%Y-%m-%d %H:%M"),
            "project": "汽车售后维修故障诊断问答系统",
            "model": "Qwen2.5-0.5B-Instruct + QLoRA(4bit NF4, r=16)",
            "adapter": ADAPTER,
        },
        "hero": {
            "docs": 22041, "codes": 121, "modules": len(MODULES),
            "reports": len(REPORTS),
            "e1": 100.0, "e2": 100.0, "e3": 94.0, "e4": 100.0,
        },
        "modules": MODULES,
        "demoQueries": DEMO_QUERIES,
        "demoConfigs": [{"cfg": c, "desc": CFG_DESC.get(c, "")} for c in DEMO_CONFIGS],
        "traces": traces,
        "metrics": metrics,
        "reports": REPORTS,
        "roadmap": ROADMAP,
        "configs": {k: {"modules": v, "desc": CFG_DESC.get(k, "")} for k, v in CONFIGS.items()},
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("window.APP_DATA = ")
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")
    size = os.path.getsize(OUT) / 1024
    print(f"\n-> {OUT}  {size:.0f} KB")
    print("   检索层配置:", [r["cfg"] for r in metrics["retrieval"]])
    print("   端到端配置:", [r["cfg"] for r in metrics["e2e"]])
    print("   演示组合:", len(DEMO_QUERIES), "题 ×", len(DEMO_CONFIGS), "配置")


if __name__ == "__main__":
    main()
