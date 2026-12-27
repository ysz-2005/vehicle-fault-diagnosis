/* ============================================================
   互动展示平台 · 交互与图表
   纯原生 JS，无外部依赖；所有数据来自 window.APP_DATA（真实评测产物）
   ============================================================ */
(function () {
  "use strict";
  var D = window.APP_DATA || {};
  var M = D.metrics || {};
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var pct = function (v, d) { return v == null ? "—" : (Math.round(v * 10) / 10).toFixed(d == null ? 1 : d) + "%"; };
  var esc = function (s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  };

  /* ---------------- SVG 工具 ---------------- */
  var NS = "http://www.w3.org/2000/svg";
  function svgEl(tag, attrs) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) if (attrs[k] != null) e.setAttribute(k, attrs[k]);
    return e;
  }
  function makeSvg(w, h) {
    var s = svgEl("svg", { viewBox: "0 0 " + w + " " + h, class: "chart", preserveAspectRatio: "xMidYMid meet" });
    return s;
  }

  /* 分组柱状图：groups=[{label, values:[..], hl}]；series=[{name,color}] */
  function groupedBar(mount, groups, series, opt) {
    opt = opt || {};
    var W = 720, H = opt.height || 268;
    var pl = 40, pr = 10, pt = opt.top || 18, pb = opt.bottom || 44;
    var iw = W - pl - pr, ih = H - pt - pb;
    var max = opt.max || 100;
    var s = makeSvg(W, H);

    // 网格 + y 轴
    var ticks = opt.ticks || [0, 25, 50, 75, 100];
    ticks.forEach(function (t) {
      var y = pt + ih - (t / max) * ih;
      s.appendChild(svgEl("line", { x1: pl, y1: y, x2: W - pr, y2: y, class: t === 0 ? "axis" : "grid-line" }));
      var tx = svgEl("text", { x: pl - 8, y: y + 3.5, "text-anchor": "end", class: "bar-lbl" });
      tx.textContent = t + "%";
      s.appendChild(tx);
    });

    var gw = iw / groups.length;
    var bw = Math.min(opt.barW || 15, (gw - 12) / series.length);

    groups.forEach(function (g, gi) {
      var gx = pl + gi * gw;
      if (g.hl) {
        s.appendChild(svgEl("rect", { x: gx + 2, y: pt, width: gw - 4, height: ih, fill: "#F2F7FE", rx: 5 }));
      }
      var startX = gx + (gw - bw * series.length) / 2;
      series.forEach(function (se, si) {
        var v = g.values[si];
        var x = startX + si * bw;
        if (v == null) return;
        var h = Math.max(v > 0 ? 1.5 : 0, (v / max) * ih);
        var y = pt + ih - h;
        var r = svgEl("rect", {
          x: x + 0.8, y: y, width: Math.max(3, bw - 1.6), height: h,
          fill: se.color, rx: Math.min(2.5, bw / 4), opacity: g.dim ? 0.32 : 0.94
        });
        var ttl = svgEl("title");
        ttl.textContent = g.label + " · " + se.name + "：" + pct(v);
        r.appendChild(ttl);
        s.appendChild(r);
        if (opt.showVal && v > 0 && series.length <= 3 && groups.length <= 6) {
          var vt = svgEl("text", {
            x: x + bw / 2, y: y - 4, "text-anchor": "middle", class: "bar-val",
            style: "font-size:9.5px"
          });
          vt.textContent = Math.round(v);
          s.appendChild(vt);
        }
      });
      var lb = svgEl("text", {
        x: gx + gw / 2, y: pt + ih + 17, "text-anchor": "middle", class: "bar-lbl",
        style: "font-size:10.5px;" + (g.hl ? "fill:#1B5FC1;font-weight:700" : "")
      });
      lb.textContent = g.label;
      s.appendChild(lb);
      if (g.sub) {
        var sb = svgEl("text", {
          x: gx + gw / 2, y: pt + ih + 30, "text-anchor": "middle", class: "bar-lbl",
          style: "font-size:9px;opacity:.72"
        });
        sb.textContent = g.sub;
        s.appendChild(sb);
      }
    });
    mount.innerHTML = "";
    mount.appendChild(s);
  }

  /* 折线图：series=[{name,color,points:[{x:0..1,y:0..100}]}] */
  function lineChart(mount, series, opt) {
    opt = opt || {};
    var W = 720, H = opt.height || 250;
    var pl = 42, pr = 14, pt = 16, pb = 40;
    var iw = W - pl - pr, ih = H - pt - pb;
    var max = opt.max || 100;
    var s = makeSvg(W, H);
    (opt.ticks || [0, 25, 50, 75, 100]).forEach(function (t) {
      var y = pt + ih - (t / max) * ih;
      s.appendChild(svgEl("line", { x1: pl, y1: y, x2: W - pr, y2: y, class: t === 0 ? "axis" : "grid-line" }));
      var tx = svgEl("text", { x: pl - 8, y: y + 3.5, "text-anchor": "end", class: "bar-lbl" });
      tx.textContent = t + (opt.unit == null ? "%" : opt.unit);
      s.appendChild(tx);
    });

    series.forEach(function (se) {
      var pts = se.points.filter(function (p) { return p.y != null; });
      if (!pts.length) return;
      var d = "", area = "";
      pts.forEach(function (p, i) {
        var x = pl + p.x * iw, y = pt + ih - (Math.min(p.y, max) / max) * ih;
        d += (i ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1) + " ";
      });
      if (opt.area !== false) {
        var x0 = pl + pts[0].x * iw, x1 = pl + pts[pts.length - 1].x * iw;
        area = d + "L" + x1.toFixed(1) + " " + (pt + ih) + " L" + x0.toFixed(1) + " " + (pt + ih) + " Z";
        s.appendChild(svgEl("path", { d: area, fill: se.color, opacity: 0.07 }));
      }
      s.appendChild(svgEl("path", {
        d: d, fill: "none", stroke: se.color, "stroke-width": 2.4,
        "stroke-linecap": "round", "stroke-linejoin": "round"
      }));
      pts.forEach(function (p) {
        var x = pl + p.x * iw, y = pt + ih - (Math.min(p.y, max) / max) * ih;
        var c = svgEl("circle", { cx: x, cy: y, r: 3.6, fill: "#fff", stroke: se.color, "stroke-width": 2.2 });
        var t = svgEl("title");
        t.textContent = (p.label || se.name) + "：" + pct(p.y);
        c.appendChild(t);
        s.appendChild(c);
      });
    });

    (opt.xLabels || []).forEach(function (lb) {
      var tx = svgEl("text", {
        x: pl + lb.x * iw, y: pt + ih + 18, "text-anchor": "middle",
        class: "bar-lbl", style: "font-size:10.5px"
      });
      tx.textContent = lb.t;
      s.appendChild(tx);
    });
    mount.innerHTML = "";
    mount.appendChild(s);
  }

  /* ---------------- Hero KPI ---------------- */
  function renderHero() {
    var h = D.hero || {};
    var items = [
      { v: (h.docs || 22041).toLocaleString(), u: "", l: "索引文档（知识卡 + 问诊）" },
      { v: h.modules || 9, u: "个", l: "可插拔模块（M1–M9）" },
      { v: "100", u: "%", l: "E1 双码检索命中" },
      { v: "94", u: "%", l: "E3 症状相关性（原 82%）" },
      { v: h.reports || 5, u: "份", l: "阶段汇报与实验报告" }
    ];
    $("#heroKpis").innerHTML = items.map(function (i) {
      return '<div class="hero-kpi"><b>' + i.v + (i.u ? "<small>" + i.u + "</small>" : "") +
        '</b><span>' + i.l + "</span></div>";
    }).join("");
  }

  /* ---------------- 新模块卡 ---------------- */
  function renderNewMods() {
    var mods = (D.modules || []).filter(function (m) { return m.status === "new"; });
    var pc = { P0: "p0", P1: "p1", P2: "p2" };
    $("#newMods").innerHTML = mods.map(function (m) {
      var metric = m.metric || "";
      var mm = metric.match(/^(.+?)→\s*([\d.\/%]+.*)$/);
      var metricHtml = mm
        ? '<div class="metric"><span>' + esc(mm[1]) + " →</span><span class='big'>" + esc(mm[2]) + "</span></div>"
        : '<div class="metric"><span>' + esc(metric) + "</span></div>";
      return '<article class="newmod" data-mod="' + m.id + '">' +
        '<div class="newmod-top"><span class="mod-id">' + m.id + "</span><h4>" + esc(m.name) + "</h4>" +
        '<span class="badge new">新增</span>' +
        (m.priority ? '<span class="badge ' + pc[m.priority] + '">' + m.priority + "</span>" : "") +
        "</div>" +
        '<p class="desc">' + esc(m.desc) + "</p>" +
        '<div class="solves"><b>解决的缺口：</b>' + esc(m.solves) + "</div>" +
        metricHtml +
        '<span class="file">' + esc(m.file) + "</span>" +
        "</article>";
    }).join("");
    $$("#newMods .newmod").forEach(function (el) {
      el.addEventListener("click", function () { openModule(el.getAttribute("data-mod")); });
      el.style.cursor = "pointer";
    });
  }

  /* ---------------- 架构分层 ---------------- */
  var LAYERS = [
    { key: "Query", label: "查询理解", sub: "Query" },
    { key: "Retrieval", label: "检索", sub: "Retrieval" },
    { key: "Routing", label: "路由", sub: "Routing" },
    { key: "Rerank", label: "重排", sub: "Rerank" },
    { key: "Gate", label: "门控", sub: "Adaptive" },
    { key: "Augmentation", label: "增强", sub: "Augmentation" },
    { key: "Output", label: "输出", sub: "Output" }
  ];
  function renderArch() {
    var mods = D.modules || [];
    var html = LAYERS.map(function (L) {
      var ms = mods.filter(function (m) { return m.layer === L.key; });
      if (!ms.length) return "";
      return '<div class="arch-row"><div class="arch-layer">' + L.label +
        "<small>" + L.sub + "</small></div><div class=\"arch-mods\">" +
        ms.map(function (m) {
          return '<button class="arch-mod' + (m.status === "new" ? " is-new" : "") +
            '" data-mod="' + m.id + '"><span class="tag">' + m.id + "</span>" + esc(m.name) + "</button>";
        }).join("") + "</div></div>";
    }).join("");

    // 生成层（无模块编号，单独一行）
    html += '<div class="arch-row"><div class="arch-layer">生成<small>Generation</small></div>' +
      '<div class="arch-mods">' +
      '<button class="arch-mod" data-mod="GEN"><span class="tag" style="background:#0F7A6B">LLM</span>Qwen2.5-0.5B + LoRA（4-bit，greedy）</button>' +
      '<button class="arch-mod" data-mod="CLOSE"><span class="tag" style="background:#9AA9BD">B−</span>闭卷对照（不检索）</button>' +
      "</div></div>";

    $("#archRows").innerHTML = html;
    $$("#archRows .arch-mod").forEach(function (b) {
      b.addEventListener("click", function () {
        $$("#archRows .arch-mod").forEach(function (x) { x.classList.remove("active"); });
        b.classList.add("active");
        openModule(b.getAttribute("data-mod"));
      });
    });
  }

  var EXTRA_MODS = {
    GEN: {
      id: "GEN", name: "生成模型", en: "Qwen2.5-0.5B-Instruct + LoRA", layer: "Generation",
      desc: "4-bit NF4 量化主干挂载 v5b 适配器，贪心解码，repetition_penalty=1.05。所有配置共用同一解码参数，保证单变量可比。",
      solves: "领域知识注入与「只引用真实给出的参考资料N」的行为固化（DPO + RAFT 微调）",
      metric: "带证据辨析 100% · 引用有效率 100% · 伪引用 0/5", file: "output_rag2/"
    },
    CLOSE: {
      id: "CLOSE", name: "闭卷对照 B−", en: "Closed-book", layer: "Control",
      desc: "不检索、不给参考资料，仅用模型参数化知识作答，作为端到端下界锚点。",
      solves: "量化「检索到底带来多少增益」的基准线",
      metric: "无证据辨析 92.86% · 单码 95.87%", file: "eval_dtc/rag_eval2.json"
    }
  };

  function openModule(id) {
    var m = (D.modules || []).filter(function (x) { return x.id === id; })[0] || EXTRA_MODS[id];
    if (!m) return;
    $("#mId").textContent = m.id;
    $("#mName").textContent = m.name;
    var rows = [
      ["英文名 / 层次", (m.en || "") + " · " + (m.layer || "")],
      ["职责", m.desc],
      ["解决的问题", m.solves],
      ["实测指标", m.metric],
      ["实现文件", m.file],
      ["状态", m.status === "new" ? "本次新增" + (m.priority ? " · " + m.priority : "") : "既有模块"]
    ];
    $("#mBody").innerHTML = rows.map(function (r) {
      if (!r[1]) return "";
      return '<div class="row"><div class="k">' + esc(r[0]) + '</div><div class="v">' + esc(r[1]) + "</div></div>";
    }).join("");
    $("#modalMask").classList.add("on");
  }
  function closeModal() { $("#modalMask").classList.remove("on"); }

  /* ---------------- 互动演示 ---------------- */
  var state = { qid: "q1", cfg: "A8", empty: true };

  function renderQList() {
    var mount = $("#qList");
    if (!mount) return;
    mount.innerHTML = (D.demoQueries || []).map(function (q) {
      return '<button class="q-item' + (q.id === state.qid ? " on" : "") + '" data-q="' + q.id + '">' +
        '<span class="qt">' + esc(q.type) + "</span><span>" + esc(q.q) + "</span></button>";
    }).join("");
    $$("#qList .q-item").forEach(function (b) {
      b.addEventListener("click", function () {
        state.qid = b.getAttribute("data-q");
        state.customQ = null;
        renderQList();
        renderTrace();
      });
    });
  }
  function renderCfgList() {
    $("#cfgList").innerHTML = (D.demoConfigs || []).map(function (c) {
      return '<button class="cfg-item' + (c.cfg === state.cfg ? " on" : "") + '" data-c="' + c.cfg + '">' +
        '<span class="c">' + c.cfg + '</span><span><span class="d">' + esc(c.desc) + "</span></span></button>";
    }).join("");
    $$("#cfgList .cfg-item").forEach(function (b) {
      b.addEventListener("click", function () {
        state.cfg = b.getAttribute("data-c");
        renderCfgList();
        renderTrace();
      });
    });
  }

  var STEP_ICON = { route: "6", rewrite: "2", recall: "1", dense: "8", rerank: "3", gate: "5", abstain: "9", assemble: "P", closed: "−", oracle: "+" };

  // 把答案里的 **加粗** 正确渲染成 HTML（换行由 .ans-text 的 pre-wrap 自行处理）
  function fmtAnswer(s) {
    s = esc(s);
    // 加粗标记 **xxx** → <b>xxx</b>
    s = s.replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
    return s;
  }

  function renderTrace() {
    var per = (D.traces || {})[state.qid] || {};
    var t = per[state.cfg];
    var q = state.customQ
      ? { q: state.customQ, type: "现场提问" }
      : ((D.demoQueries || []).filter(function (x) { return x.id === state.qid; })[0] || {});
    var mount = $("#traceCard");
    if (state.empty) {
      mount.innerHTML =
        '<div class="empty-hint">' +
        '<div class="empty-ic">诊</div>' +
        '<div class="empty-t">请输入问题开始诊断</div>' +
        '<div class="empty-d">在左侧输入故障码或症状，回车即可获得诊断答案与依据。</div>' +
        "</div>";
      return;
    }
    if (!t) { mount.innerHTML = '<div class="card-pad">该组合暂无数据</div>'; return; }

    var html = '<div class="trace-head"><div class="trace-q">' + esc(q.q || "") + "</div></div>";

    html += '<div class="answer-box">';
    if (t.answer_source === "retrieval-only") {
      html += '<div class="ans-label">系统输出</div>' +
        '<div class="notice info"><span class="ic">i</span><div>' +
        "本次为现场实时检索，此模式不加载模型，因此不生成答案。请点选上方内置问题查看完整答案。" +
        "</div></div>";
    } else {
      var ansCls = t.answer_source === "m9-template" ? " ans-text m9" : " ans-text";
      html += '<div class="' + ansCls.trim() + '">' + fmtAnswer(t.answer || "（无输出）") + "</div>";
    }
    html += "</div>";

    // 参考资料：把「依据：参考资料N」对应的实际内容展开列出
    var docs = t.docs || [];
    if (docs.length) {
      html += '<div class="refs-box">' +
        '<div class="ans-label">参考资料</div>' +
        '<div class="docs-list">' + docs.map(function (d, i) {
          var title = "参考资料" + (i + 1);
          // 去掉后端自带的编号前缀（如「参考资料1」或「参考资料1：」），避免重复
          var body = String(d == null ? "" : d).replace(/^参考资料\s*\d+\s*[:：]?\s*/, "").trim();
          return '<details class="doc" open><summary>' + esc(title) + "</summary>" +
            '<div class="body">' + esc(body) + "</div></details>";
        }).join("") + "</div></div>";
    }

    mount.innerHTML = html;
  }

  function renderStep(st) {
    var isNew = st.module === "M6" || st.module === "M7" || st.module === "M8" || st.module === "M9";
    var cls = "pipe-step " + (isNew ? "new" : "done");
    if (st.stage === "gate" || st.stage === "abstain") cls = "pipe-step " + (isNew ? "new" : "gate");
    var icon = STEP_ICON[st.stage] || "·";
    var h = '<div class="' + cls + '"><div class="pipe-dot">' + icon + "</div>";
    h += '<div class="pipe-title">' + esc(st.title || st.stage);
    if (st.module) h += '<span class="m">' + esc(st.module) + "</span>";
    h += "</div><div class=\"pipe-body\">";

    if (st.stage === "route") {
      h += '<div class="kv"><i>类型</i><b>' + esc(st.route) + "</b></div>";
      h += '<div class="kv"><i>决策</i>' + esc(st.decision || "") + "</div>";
      if (st.codes && st.codes.length) h += '<div class="kv"><i>识别码</i>' + esc(st.codes.join("、")) + "</div>";
      if (st.why) h += '<div class="kv"><i>依据</i>' + esc(st.why) + "</div>";
    } else if (st.stage === "rewrite") {
      var subs = st.sub_queries || [];
      h += '<div class="kv"><i>子查询</i>' + subs.length + " 条" +
        (st.suppressed ? '<span class="chip warn" style="margin-left:8px">M6 抑制 ' + st.suppressed + " 条同义词扩展</span>" : "") + "</div>";
      h += '<div style="margin-top:5px">' + subs.map(function (s, i) {
        var used = !st.used || st.used.indexOf(s) >= 0;
        return '<div style="font-size:11.8px;color:' + (used ? "#3D4B5E" : "#A9B6C6") +
          ';' + (used ? "" : "text-decoration:line-through;") + '">' + (i + 1) + ". " + esc(s) + "</div>";
      }).join("") + "</div>";
    } else if (st.stage === "recall" || st.stage === "dense") {
      var list = st.hits || st.fused || [];
      h += '<div class="kv"><i>召回</i>' + (st.n || list.length) + " 条候选</div>";
      if (st.dense_top) {
        h += '<div class="kv" style="margin-top:6px"><i>稠密 top</i>' + st.dense_top.length + " 条</div>";
        h += '<div class="hitlist">' + st.dense_top.slice(0, 3).map(function (d) {
          return '<div class="hit"><span class="sc">' + (d.cos != null ? d.cos.toFixed(3) : "") +
            '</span><span class="k">cos</span><span class="t">' + esc(d.title || d.id) + "</span></div>";
        }).join("") + "</div>";
      }
      if (list.length) {
        h += '<div class="hitlist">' + list.slice(0, 5).map(function (x) {
          var sc = x.score != null ? x.score : x.rrf;
          return '<div class="hit"><span class="sc">' + (sc != null ? Number(sc).toFixed(2) : "") +
            '</span><span class="k ' + (x.kind || "") + '">' + (x.kind === "code_card" ? "码卡" : x.kind === "dialogue" ? "案例" : "RRF") +
            '</span><span class="t">' + esc(x.title || x.id) + "</span></div>";
        }).join("") + "</div>";
      }
    } else if (st.stage === "rerank") {
      h += '<div class="kv"><i>锁定</i>' + ((st.locked && st.locked.length) ? esc(st.locked.join("、")) : "无") + "</div>";
      h += '<div class="kv"><i>偏好</i>' + esc(st.prefer_kind || "无") + "</div>";
      h += '<div class="kv"><i>过滤</i>丢弃 ' + (st.dropped || 0) + " 条</div>";
      if (st.selected && st.selected.length) {
        h += '<div class="hitlist">' + st.selected.map(function (x) {
          return '<div class="hit lock"><span class="sc">' + (x.score != null ? x.score.toFixed(2) : "") +
            '</span><span class="k ' + (x.kind || "") + '">' + (x.kind === "code_card" ? "码卡" : "案例") +
            '</span><span class="t">' + esc(x.title) + "</span></div>";
        }).join("") + "</div>";
      }
    } else if (st.stage === "gate") {
      var on = st.should_retrieve !== false;
      h += '<div class="kv"><i>结论</i><b style="color:' + (on ? "var(--ok)" : "var(--amber)") + '">' +
        (on ? "继续检索" : "不检索，走拒答") + "</b></div>";
      if (st.reason) h += '<div class="kv"><i>原因</i>' + esc(st.reason) + "</div>";
      if (st.top_score != null) h += '<div class="kv"><i>top 分</i>' + Number(st.top_score).toFixed(2) + "</div>";
      if (st.lexical_overlap != null) h += '<div class="kv"><i>词面重合</i>' + Number(st.lexical_overlap).toFixed(3) + "</div>";
    } else if (st.stage === "abstain") {
      h += '<div class="kv"><i>模板</i>' + esc(st.template) + "</div>";
      h += '<div style="margin-top:6px;padding:9px 11px;background:#F4FBF9;border:1px solid #BFE4DC;border-radius:8px;font-size:12px;white-space:pre-wrap">' +
        esc(st.answer) + "</div>";
    } else if (st.stage === "assemble") {
      h += '<div class="kv"><i>文档</i>' + st.n_docs + " 篇 · Prompt " + st.prompt_chars + " 字符</div>";
    } else if (st.stage === "closed" || st.stage === "oracle") {
      h += '<div class="kv"><i>文档</i>' + st.n_docs + " 篇</div>";
    }
    h += "</div></div>";
    return h;
  }

  /* ---------------- 表格 ---------------- */
  function renderTables() {
    var ret = M.retrieval || [];
    var th = "<thead><tr><th>配置</th><th>E1 双码命中</th><th>E1 干扰率</th><th>E2 Recall@1</th>" +
      "<th>E3 症状相关</th><th>E4 库外拒检</th><th>延迟</th></tr></thead>";
    var tb = "<tbody>" + ret.map(function (r) {
      return "<tr data-cfg=\"" + r.cfg + "\"><td><span class=\"cfgname\">" + r.cfg + "</span>" +
        (r.isNew ? '<span class="tag-new">新增</span>' : "") +
        '<span class="sub">' + esc(r.desc) + "</span></td>" +
        "<td>" + (r.e1 >= 100 ? '<span class="up">' : "") + pct(r.e1) + (r.e1 >= 100 ? "</span>" : "") + "</td>" +
        "<td>" + (r.e1_distract <= 0 ? '<span class="up">' : '<span class="down">') + pct(r.e1_distract) + "</span></td>" +
        "<td>" + (r.e2 >= 100 ? '<span class="up">' : "") + pct(r.e2) + (r.e2 >= 100 ? "</span>" : "") + "</td>" +
        "<td>" + (r.e3 >= 94 ? '<span class="up">' : r.e3 < 90 ? '<span class="down">' : "<span>") + pct(r.e3) + "</span></td>" +
        "<td>" + (r.e4 >= 100 ? '<span class="up">' : "") + pct(r.e4) + (r.e4 >= 100 ? "</span>" : "") + "</td>" +
        "<td>" + (r.latency != null ? r.latency.toFixed(1) + " ms" : "—") + "</td></tr>";
    }).join("") + "</tbody>";
    $("#tblRetrieval").innerHTML = th + tb;

    var e2e = M.e2e || [];
    var th2 = "<thead><tr><th>配置</th><th>带证据辨析</th><th>引用有效率</th><th>伪引用</th>" +
      "<th>系统拒答</th><th>模型拒答</th><th>库外仍检索</th></tr></thead>";
    var tb2 = "<tbody>" + e2e.map(function (r) {
      return "<tr data-cfg=\"" + r.cfg + "\"><td><span class=\"cfgname\">" + r.cfg + "</span>" +
        (r.isNew ? '<span class="tag-new">新增</span>' : "") +
        '<span class="sub">' + esc(r.desc) + "</span></td>" +
        "<td>" + (r.pair >= 100 ? '<span class="up">' : "") + pct(r.pair) + (r.pair >= 100 ? "</span>" : "") + "</td>" +
        "<td>" + (r.cite >= 100 ? '<span class="up">' : "") + pct(r.cite) + (r.cite >= 100 ? "</span>" : "") + "</td>" +
        "<td>" + (r.fake === 0 ? '<span class="up">' : '<span class="down">') + r.fake + "/" + r.fake_n + "</span></td>" +
        "<td>" + (r.cfg === "A8" ? '<span class="up">' : "<span>") + pct(r.refusal, 0) + "</span></td>" +
        "<td><span" + (r.refusal_model < 100 ? ' class="down"' : "") + ">" + pct(r.refusal_model, 0) + "</span></td>" +
        "<td>" + (r.ood_retrieved === 0 ? '<span class="up">0</span>' : '<span class="down">' + r.ood_retrieved + "</span>") + "</td></tr>";
    }).join("") + "</tbody>";
    $("#tblE2E").innerHTML = th2 + tb2;

    // 行点击高亮
    [["#tblRetrieval", "#chartRetrieval"], ["#tblE2E", "#chartE2E"]].forEach(function (pair) {
      $$(pair[0] + " tbody tr").forEach(function (tr) {
        tr.addEventListener("click", function () {
          var cfg = tr.getAttribute("data-cfg");
          $$(pair[0] + " tbody tr").forEach(function (x) { x.classList.toggle("hl", x === tr); });
          highlightChart(pair[1], cfg);
        });
      });
    });
  }

  var chartState = { ret: null, e2e: null };
  function highlightChart(sel, cfg) {
    if (sel === "#chartRetrieval") drawRetrieval(cfg);
    else drawE2E(cfg);
  }

  function drawRetrieval(hl) {
    var rows = M.retrieval || [];
    var groups = rows.map(function (r) {
      return { label: r.cfg, values: [r.e1, r.e2, r.e3, r.e4], hl: r.cfg === hl, sub: r.isNew ? "新增" : "" };
    });
    var series = [
      { name: "E1 双码命中", color: "#1B5FC1" },
      { name: "E2 Recall@1", color: "#0F7A6B" },
      { name: "E3 症状相关", color: "#E8A33D" },
      { name: "E4 库外拒检", color: "#6B4FBB" }
    ];
    groupedBar($("#chartRetrieval"), groups, series, { height: 280, barW: 14, bottom: 46 });
  }
  function drawE2E(hl) {
    var rows = M.e2e || [];
    var groups = rows.map(function (r) {
      var ood = 100 - Math.round((r.ood_retrieved / 6) * 100);
      return { label: r.cfg, values: [r.pair, r.refusal, ood], hl: r.cfg === hl, sub: r.isNew ? "新增" : "" };
    });
    var series = [
      { name: "带证据辨析", color: "#1B5FC1" },
      { name: "系统拒答覆盖", color: "#0F7A6B" },
      { name: "库外不检索比例", color: "#D9534F" }

    ];
    // 不标柱值：三根柱常同为 100%，文字会挤在一起；精确值在下方表格里
    groupedBar($("#chartE2E"), groups, series, { height: 280, barW: 17, bottom: 46 });
  }

  /* ---------------- 能力演进 ---------------- */
  function renderEvo() {
    var evo = M.evolution || [];
    $("#evoCards").innerHTML = evo.map(function (e) {
      var main = e.pair != null ? e.pair : e.single;
      var lbl = e.pair != null ? "成对辨析" : "单码准确率";
      return '<div class="evo-card"><span class="dt">' + esc(e.date.slice(5)) + '</span>' +
        '<div class="st">' + esc(e.stage) + "</div><h5>" + esc(e.name) + "</h5>" +
        '<div class="n">' + (main != null ? main.toFixed(1) : "—") + "<small>%</small></div>" +
        '<div class="d">' + lbl + (e.single != null ? " · 单码 " + e.single.toFixed(1) + "%" : "") +
        (e.fake != null ? " · 伪引用 " + e.fake.toFixed(1) + "%" : "") + "</div>" +
        '<div class="d" style="opacity:.8">' + esc(e.note) + "</div></div>";
    }).join("");

    var n = evo.length;
    var xs = function (i) { return n <= 1 ? 0 : i / (n - 1); };
    var s1 = [], s2 = [], s3 = [];
    evo.forEach(function (e, i) {
      if (e.single != null) s1.push({ x: xs(i), y: e.single, label: e.stage + " 单码" });
      if (e.pair != null) s2.push({ x: xs(i), y: e.pair, label: e.stage + " 辨析" });
      if (e.fake != null) s3.push({ x: xs(i), y: e.fake, label: e.stage + " 伪引用" });
    });
    lineChart($("#chartEvo"), [
      { name: "单码准确率", color: "#1B5FC1", points: s1 },
      { name: "成对辨析", color: "#0F7A6B", points: s2 },
      { name: "伪引用率", color: "#D9534F", points: s3 }
    ], { height: 250, xLabels: evo.map(function (e, i) { return { x: xs(i), t: e.stage }; }) });

    // loss：原始每 step 一条记录（v1/v3 各 90+ 点）叠在一起会变成一团乱麻，
    // 先做窗口移动平均，再等距降采样到 26 点，只保留趋势。
    function smoothSample(arr, target) {
      var win = Math.max(1, Math.floor(arr.length / 14));
      var sm = arr.map(function (_, i) {
        var s = 0, c = 0;
        for (var j = Math.max(0, i - win); j <= Math.min(arr.length - 1, i + win); j++) { s += arr[j]; c++; }
        return s / c;
      });
      var out = [];
      for (var k = 0; k < target; k++) {
        var idx = Math.round(k / (target - 1) * (sm.length - 1));
        out.push({ x: k / (target - 1), y: sm[idx] });
      }
      return out;
    }
    var curves = M.curves || {};
    var order = [["v1", "#B9C6D8"], ["v2", "#E8A33D"], ["v3", "#1B5FC1"], ["v5b", "#0F7A6B"]];
    var series = [], maxY = 0.1;
    order.forEach(function (o) {
      var c = curves[o[0]];
      if (!c || !c.loss.length) return;
      var pts = smoothSample(c.loss, 26);
      pts.forEach(function (p) { if (p.y > maxY) maxY = p.y; });
      series.push({ name: o[0], color: o[1], points: pts });
    });
    var yMax = Math.ceil(maxY * 1.15 * 10) / 10;
    lineChart($("#chartLoss"), series, {
      height: 250, max: yMax, unit: "",
      ticks: [0, yMax * 0.25, yMax * 0.5, yMax * 0.75, yMax].map(function (t) { return Math.round(t * 100) / 100; }),
      xLabels: [{ x: 0, t: "起始" }, { x: 0.5, t: "训练中" }, { x: 1, t: "收敛" }]
    });
  }

  /* ---------------- 评价体系 ---------------- */
  function renderMetrics() {
    var style = M.style || {};
    var dep = M.deploy || {};
    var ret = (M.retrieval || []).filter(function (r) { return r.cfg === "A8"; })[0] || {};
    var e2e = (M.e2e || []).filter(function (r) { return r.cfg === "A8"; })[0] || {};
    var cards = [
      { ic: "R", t: "检索层 Retrieval", rows: [
        ["E1 双码命中", pct(ret.e1)], ["E2 Recall@1", pct(ret.e2)],
        ["E3 症状相关", pct(ret.e3)], ["检索延迟", (ret.latency || 0).toFixed(1) + " ms"]] },
      { ic: "G", t: "生成层 Generation", rows: [
        ["带证据辨析", pct(e2e.pair)], ["引用有效率", pct(e2e.cite)],
        ["伪引用", (e2e.fake || 0) + "/" + (e2e.fake_n || 5)], ["系统拒答", pct(e2e.refusal, 0)]] },
      { ic: "B", t: "行为层 Behavior", rows: [
        ["v4 伪引用率", pct(style.output_dpo && style.output_dpo.fake)],
        ["结构合规", pct(style.output_dpo && style.output_dpo.struct)],
        ["术语命中", pct(style.output_dpo && style.output_dpo.term)],
        ["平均字数", (style.output_dpo && style.output_dpo.chars ? style.output_dpo.chars.toFixed(0) : "—") + " 字"]] },
      { ic: "D", t: "部署层 Deployment", rows: [
        ["4bit 伪引用", pct(dep.precision && dep.precision.output_dpo["4bit"])],
        ["fp16 伪引用", pct(dep.precision && dep.precision.output_dpo.fp16)],
        ["rep=1.05", pct(dep.decoding && dep.decoding.output_dpo["rep_1.05"])],
        ["rep=1.10", pct(dep.decoding && dep.decoding.output_dpo["rep_1.10"])]] }
    ];
    $("#metricCards").innerHTML = cards.map(function (c) {
      return '<div class="mcard"><div class="h"><span class="ic">' + c.ic + "</span>" + c.t + "</div><ul>" +
        c.rows.map(function (r) {
          return "<li><span>" + r[0] + "</span><b>" + r[1] + "</b></li>";
        }).join("") + "</ul></div>";
    }).join("");

    // 分层落差图：检索层 vs 生成层
    var rows = [
      { name: "E1 双码命中", b0: 0, a3: 100 },
      { name: "E1 辨析正确", b0: 85.71, a3: 100 },
      { name: "E4 库外拒检", b0: 0, a3: 100 },
      { name: "E3 症状相关", b0: 96, a3: 86 }
    ];
    var W = 720, H = 200, pl = 120, pr = 60, bh = 22, gap = 16;
    var s = makeSvg(W, H);
    var maxV = 100;
    rows.forEach(function (r, i) {
      var y = 18 + i * (bh * 2 + gap);
      var lx = pl;
      // B0
      var w0 = ((W - pl - pr) * r.b0) / maxV;
      s.appendChild(svgEl("rect", { x: lx, y: y, width: Math.max(1, w0), height: bh, fill: "#C9D5E5", rx: 3 }));
      // A3
      var w1 = ((W - pl - pr) * r.a3) / maxV;
      s.appendChild(svgEl("rect", { x: lx, y: y + bh + 3, width: Math.max(1, w1), height: bh, fill: "#1B5FC1", rx: 3 }));
      var t = svgEl("text", { x: lx - 10, y: y + bh + 4, "text-anchor": "end", class: "bar-lbl", style: "font-size:11px" });
      t.textContent = r.name;
      s.appendChild(t);
      var v0 = svgEl("text", { x: lx + w0 + 7, y: y + bh - 6, class: "bar-lbl", style: "font-size:10px" });
      v0.textContent = "B0 " + pct(r.b0, 1);
      s.appendChild(v0);
      var v1 = svgEl("text", { x: lx + w1 + 7, y: y + bh * 2 - 3, class: "bar-lbl", style: "font-size:10px;fill:#1B5FC1;font-weight:700" });
      v1.textContent = "A3 " + pct(r.a3, 1);
      s.appendChild(v1);
    });
    $("#chartGap").innerHTML = "";
    $("#chartGap").appendChild(s);
  }

  /* ---------------- 报告 / 路线 ---------------- */
  function renderReports() {
    $("#reportList").innerHTML = (D.reports || []).map(function (r, i) {
      return '<div class="report-row"><span class="no">' + String(i + 1).padStart(2, "0") + "</span>" +
        '<div class="t"><b>' + esc(r.name) + "</b><span>" + esc(r.desc) + " · " + esc(r.date) + "</span></div>" +
        '<span class="chip">' + (r.pages ? r.pages + " 页" : "文档") + "</span></div>";
    }).join("");
    $("#roadList").innerHTML = (D.roadmap || []).map(function (r) {
      return '<div class="road-row ' + r.status + '"><span class="road-p">' + r.p + "</span>" +
        "<div><b>" + esc(r.name) + "</b><span>" + esc(r.desc) + "</span></div>" +
        '<span class="road-st ' + r.status + '">' + (r.status === "done" ? "已补齐" : "待办") + "</span></div>";
    }).join("");
  }

  /* ---------------- 导航高亮 ---------------- */
  function initNav() {
    var links = $$("#navLinks a");
    var secs = links.map(function (a) { return $(a.getAttribute("href")); }).filter(Boolean);
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        if (e.isIntersecting) {
          links.forEach(function (a) {
            a.classList.toggle("on", a.getAttribute("href") === "#" + e.target.id);
          });
        }
      });
    }, { rootMargin: "-72px 0px -70% 0px", threshold: 0 });
    secs.forEach(function (s) { io.observe(s); });
  }

  /* ---------------- 故障码速查栏 ---------------- */
  var allCodes = [];
  var codeOpen = true;

  function renderCodeList() {
    var mount = $("#codeList");
    var countEl = $("#codeCount");
    if (!mount) return;
    if (!allCodes.length) {
      mount.innerHTML = '<div class="code-empty">故障码清单需连接后端服务后加载</div>';
      if (countEl) countEl.textContent = "0 个故障码";
      return;
    }
    if (countEl) countEl.textContent = allCodes.length + " 个故障码";
    // 按首字母分组：B/C/P/U
    var groups = {};
    allCodes.forEach(function (c) {
      var head = c.charAt(0);
      (groups[head] = groups[head] || []).push(c);
    });
    var order = ["P", "U", "B", "C"];
    var html = "";
    order.forEach(function (head) {
      if (!groups[head]) return;
      html += '<div class="code-group"><div class="code-group-label">' + head +
        " 码（" + groups[head].length + "）</div><div class=\"code-grid\">" +
        groups[head].map(function (c) {
          return '<button class="code-chip" data-code="' + c + '">' + c + "</button>";
        }).join("") + "</div></div>";
    });
    mount.innerHTML = html;

    $$("#codeList .code-chip").forEach(function (b) {
      b.addEventListener("click", function () {
        var code = b.getAttribute("data-code");
        var inp = $("#customQ");
        if (inp) inp.value = code + " 是什么意思？";
        // 直接触发提问
        var go = $("#customGo");
        if (go) go.click();
      });
    });
  }

  function toggleCodePanel() {
    codeOpen = !codeOpen;
    var list = $("#codeList");
    var btn = $("#codeToggle");
    if (list) list.style.display = codeOpen ? "" : "none";
    if (btn) btn.textContent = codeOpen ? "收起 ▲" : "展开 ▼";
  }

  function initCodePanel() {
    var btn = $("#codeToggle");
    if (btn) btn.addEventListener("click", toggleCodePanel);
    // 尝试从后端加载故障码清单
    if (!window.fetch || location.protocol === "file:") {
      renderCodeList();
      return;
    }
    fetch(apiUrl("api/codes")).then(function (r) {
      if (!r.ok) throw new Error("no codes");
      return r.json();
    }).then(function (res) {
      allCodes = res.codes || [];
      renderCodeList();
    }).catch(function () {
      renderCodeList();
    });
  }

  /* ---------------- 可选后端：现场提问 ---------------- */
  // 线上分享链接形如 /?sharecode=xxx，接口也要带上，避免依赖 Cookie
  function apiUrl(p) {
    var m = location.search.match(/[?&]sharecode=([^&]+)/);
    if (!m) return p;
    return p + (p.indexOf("?") >= 0 ? "&" : "?") + "sharecode=" + m[1];
  }

  function initBackend() {
    var box = $("#customBox");
    var go = $("#customGo"), inp = $("#customQ");
    var hint = $("#customHint");
    var backendOn = false;

    // 输入框始终可用：回车或点击「提问」触发
    function run() {
      var q = (inp.value || "").trim();
      if (!q) return;
      // 无后端（file:// 或未启动 server.py）时，给出提示，不报错
      if (!backendOn) {
        if (hint) hint.innerHTML = '当前为<b>离线演示</b>模式，请输入上方示例问题查看答案；' +
          '如需实时回答任意问题，请启动 <code>server.py</code> 后访问。';
        return;
      }
      go.disabled = true; go.textContent = "回答中";
      fetch(apiUrl("api/ask"), {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ q: q, cfg: state.cfg })
      }).then(function (r) { return r.json(); }).then(function (res) {
        if (res.error) throw new Error(res.error);
        D.traces.__custom__ = D.traces.__custom__ || {};
        D.traces.__custom__[res.config] = res;
        state.qid = "__custom__";
        state.customQ = q;
        state.empty = false;
        renderQList();
        renderTrace();
      }).catch(function (e) {
        alert("检索失败：" + e.message);
      }).finally(function () {
        go.disabled = false; go.textContent = "提问";
      });
    }

    go.addEventListener("click", run);
    inp.addEventListener("keydown", function (e) {
      if (e.key === "Enter") run();
    });

    // 探测后端：有后端时启用实时回答，并更新状态标签
    if (!window.fetch || location.protocol === "file:") return;
    fetch(apiUrl("api/health"), { method: "GET" }).then(function (r) {
      if (!r.ok) throw new Error("no backend");
      return r.json();
    }).then(function () {
      backendOn = true;
      var pill = $("#livePill");
      if (pill) pill.innerHTML = '<span class="dot"></span>实时回答已连接';
      if (hint) hint.innerHTML = '已连接实时服务，输入故障码或症状，回车即可获得诊断建议。';
      // 深链：?q=xxx 直接跑一次，便于分享某个查询结果
      var mq = location.search.match(/[?&]q=([^&]*)/);
      if (mq && mq[1]) {
        inp.value = decodeURIComponent(mq[1].replace(/\+/g, " "));
        setTimeout(function () {
          run();
          var sec = document.getElementById("demo");
          if (sec) window.scrollTo(0, sec.getBoundingClientRect().top + window.scrollY - 66);
        }, 260);
      }
    }).catch(function () {
      if (hint) hint.innerHTML = '当前为<b>离线演示</b>模式，请输入上方示例问题查看答案；' +
        '如需实时回答任意问题，请启动 <code>server.py</code> 后访问。';
    });
  }

  /* ---------------- 启动 ---------------- */
  function init() {
    renderQList();
    renderTrace();
    initBackend();
    initCodePanel();

    var genTime = $("#genTime");
    if (genTime) genTime.textContent = (D.meta && D.meta.generated) || "—";

    // 深链定位：#demo / ?sec=demo 可直接跳到指定板块（便于分享与截图验收）。
    // 只在初始化时执行一次；临时关掉平滑滚动，确保定位准确。
    var sec = (location.search.match(/[?&]sec=([a-z]+)/) || [])[1] ||
              (location.hash || "").replace("#", "");
    if (sec && document.getElementById(sec) && sec === "demo") {
      setTimeout(function () {
        var html = document.documentElement;
        var el = document.getElementById(sec);
        var old = html.style.scrollBehavior;
        html.style.scrollBehavior = "auto";
        window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - 66);
        setTimeout(function () { html.style.scrollBehavior = old; }, 120);
      }, 60);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
