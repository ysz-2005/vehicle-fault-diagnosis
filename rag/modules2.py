# -*- coding: utf-8 -*-
"""增量模块 M6 / M7 / M9 —— 承接 report.md §7 路线图与 §5 遗留短板。

M6 查询类型路由（P0）：有码 → 码卡通道；无码症状 → 案例通道。修复 A3/A5 在 E3
   无码症状题上从 96% 掉到 86%/82% 的回退（"码卡优先"把无码题也导向码卡）。
M7 引用校验反馈修复（P2）：把 M4 从"只标记"升级为"可执行修正"——越界编号剥离、
   重映射、或触发带约束的重生成。
M9 结构化拒答兜底（§5 遗留）：库外/证据不足时用确定性模板输出，不依赖 0.5B
   自由生成。注意：这是 **系统级兜底**，不等于模型学会拒答，评测需分列口径。
"""
import re
import sys
import os

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from retriever import extract_codes, tokenize

# ---------- M6：查询类型路由 ----------
SYMPTOM_HINT = re.compile(
    r"(抖动|异响|顿挫|没劲|加速无力|费油|油耗|冒烟|熄火|打不着|启动困难|"
    r"水温|过热|漏油|漏液|刹车|方向盘|空调|异味|汽油味|故障灯|报警|亮灯|"
    r"怠速|熄火|换挡|噪音|震动|跑偏|abs|esp|气囊)")
OOD_HINT = re.compile(r"(天气|股票|菜谱|电影|旅游|诗词|诗歌|古诗|对联|翻译|写一段|写一首|"
                      r"一首诗|作文|情书|笑话|讲个故事|小说|文案|数学题|"
                      r"红烧肉|开会|圆周率|乘以|除以|算一下|写代码|代码示例|编程|"
                      r"冒泡排序|推荐.*电影|几点开会)")
# 注意：不要用「代码」「排序」这类单字词做 OOD 特征——
# 「发动机代码是多少」是汽车领域问题，曾被误判为库外（E4 100%→90% 的真实回归）。
# 反向信号：长自由文本只有命中汽车领域词才走案例通道，否则判库外。
# 起因是线上实测「帮我写一首关于春天的诗」（10 字）被 len>=10 规则放进 symptom 通道，
# 门控因症状题放宽阈值而放行，硬塞了两条无关问诊记录。
DOMAIN_HINT = re.compile(
    r"(车|发动机|引擎|变速|波箱|离合|底盘|悬挂|转向|刹车|制动|轮胎|轮毂|"
    r"空调|暖风|冷却|水温|水箱|防冻液|机油|汽油|柴油|电瓶|蓄电池|发电机|"
    r"气囊|仪表|传感器|节气门|喷油|点火|火花塞|涡轮|三元|氧传感|颗粒捕捉|"
    r"故障|维修|保养|汽修|机修|4s|车型|年款|排量|里程|怠速|抖动|异响|"
    r"大灯|远光|近光|雾灯|转向灯|尾灯|刹车灯|示宽灯|灯泡|反光镜|后视镜|"
    r"继电器|保险丝|线束|插头|开关|门锁|车窗|雨刮|座椅|天窗|中控|遥控|"
    r"电控|模块|电脑板|配件|总成|原厂|副厂|价位|多少钱|异味的|啸叫)")


def m6_route(query):
    """判定查询类型，决定走码卡通道还是案例通道。

    返回 (route, meta)：
      route ∈ {code_pair, code_single, symptom, ood}
    """
    codes = list(dict.fromkeys(extract_codes(query)))
    qt = set(tokenize(query))
    meta = {"codes": codes, "n_tok": len(qt)}
    if OOD_HINT.search(query) and not codes:
        return "ood", {**meta, "why": "out_of_domain_keyword"}
    if len(codes) >= 2:
        return "code_pair", {**meta, "why": "two_or_more_codes"}
    if len(codes) == 1:
        return "code_single", {**meta, "why": "single_code"}
    if SYMPTOM_HINT.search(query):
        return "symptom", {**meta, "why": "symptom_keyword"}
    # 无码且无明确症状词：命中汽车领域词就按「自由描述」走案例通道，否则判库外
    if DOMAIN_HINT.search(query):
        return "symptom", {**meta, "why": "domain_free_text"}
    return "ood", {**meta, "why": "no_domain_signal"}


# ---------- M7：引用校验反馈修复 ----------
CITE_RE = re.compile(r"参考资料\s*(\d+)")
TAIL_RE = re.compile(r"[；;，,、\s]*依据\s*[:：].*$", re.S)


def m7_repair(answer, n_docs, mode="strip", fallback_tail=None):
    """修正无效引用。返回 (new_answer, action)。

    mode:
      strip    —— 删除越界编号（引用的「参考资料N」整体替换为空），并重写依据行
      remap    —— 越界编号映射到最近的合法编号
      regen    —— 不修改文本，返回需要重生成的信号（由上层构造 retry prompt）
    """
    answer = answer or ""
    nums = [int(x) for x in CITE_RE.findall(answer)]
    invalid = sorted({n for n in nums if n < 1 or n > n_docs})
    if not invalid:
        return answer, {"action": "none", "invalid": []}

    if mode == "regen":
        return answer, {"action": "regen", "invalid": invalid,
                        "n_docs": n_docs}

    new = answer
    if mode == "remap" and n_docs >= 1:
        def _fix(m):
            n = int(m.group(1))
            if 1 <= n <= n_docs:
                return m.group(0)
            return f"参考资料{min(max(1, n), n_docs)}"
        new = CITE_RE.sub(_fix, new)
        act = "remap"
    else:
        def _del(m):
            n = int(m.group(1))
            return m.group(0) if 1 <= n <= n_docs else ""
        new = CITE_RE.sub(_del, new)
        act = "strip"

    # 清理因剥离产生的空括号 / 连续标点
    new = re.sub(r"[（(]\s*[，,；;]?\s*[)）]", "", new)
    new = re.sub(r"([，,；;])\s*([。．.])", r"\2", new)
    new = re.sub(r"[ \t]{2,}", " ", new).strip()

    tail = fallback_tail
    if tail is None:
        kept = sorted({n for n in nums if 1 <= n <= n_docs})
        if kept:
            tail = "依据：参考资料" + "、参考资料".join(str(n) for n in kept) + "（已修正越界编号）"
        else:
            tail = "依据：无（未检索到可引用的参考资料）"
    # 重写依据行，避免保留被删编号后的残缺句
    if TAIL_RE.search(new):
        new = TAIL_RE.sub("", new).rstrip("；;，, ")
    new = new.rstrip("。；;，, ") + "。" + tail
    return new, {"action": act, "invalid": invalid, "n_docs": n_docs,
                 "removed": len(invalid)}


# ---------- M9：结构化拒答兜底 ----------
ABSTAIN_TPL = {
    "out_of_domain": ("该问题不属于汽车售后维修故障诊断范围，现有知识库无法作答。"
                      "如需诊断，请描述车辆症状或提供仪表盘故障码。"),
    "no_evidence": ("现有资料不足以回答该问题，无法给出可靠结论。"
                    "建议补充故障码、车型年款与具体症状，或到店做实车检测。"),
    "low_relevance": ("检索到的资料与问题相关度不足，为避免误导不作推断。"
                      "建议提供故障码或更具体的症状描述，必要时进行实车检测。"),
}


def m9_abstain(query, reason="no_evidence", extra=None):
    """确定性拒答输出。返回 (answer, meta)。

    与模型自由生成的区别必须写清：本模板输出 100% 可控、不会编造，
    但它证明的是「系统能识别不该答」，不是「0.5B 学会了诚实拒答」。
    """
    key = reason if reason in ABSTAIN_TPL else "no_evidence"
    body = ABSTAIN_TPL[key]
    if extra:
        body += extra
    answer = f"**结论**：{body}\n依据：无（未检索到可引用的参考资料）"
    return answer, {"template": key, "reason": reason,
                    "deterministic": True, "n_chars": len(answer)}


if __name__ == "__main__":
    for q in ["P0420 和 P0135 分别是什么意思？", "P0420 是什么意思？",
              "冷启动时发动机抖动明显，一会儿又好了", "今天北京天气怎么样？",
              "帮我写一段 Python 冒泡排序", "车有点问题"]:
        print(f"{str(m6_route(q)):<64} <- {q}")
    bad = "**结论**：三元催化器效率低。依据：参考资料1、参考资料5"
    print("\nM7 strip:", m7_repair(bad, n_docs=2)[0])
    print("M7 remap:", m7_repair(bad, n_docs=2, mode="remap")[0])
    print("M9:", m9_abstain("今天天气", "out_of_domain")[0])
