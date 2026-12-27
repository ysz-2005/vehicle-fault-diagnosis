(function () {
  "use strict";

  var $ = function (s) { return document.querySelector(s); };
  var thread = $("#thread");
  var empty = $("#empty");
  var form = $("#composer");
  var input = $("#q");
  var send = $("#send");
  var statusEl = $("#status");
  var statusText = $("#statusText");

  var busy = false;
  var modelStatus = "disabled";

  var ROUTE = {
    code_single: "故障码",
    code_pair: "多故障码",
    symptom: "症状描述",
    ood: "超出知识库"
  };

  // 线上分享链接形如 /?sharecode=xxx，接口需带上
  function apiUrl(p) {
    var m = location.search.match(/[?&]sharecode=([^&]+)/);
    if (!m) return p;
    return p + (p.indexOf("?") >= 0 ? "&" : "?") + "sharecode=" + m[1];
  }

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  // 答案里的 **结论** / **依据** 转成加粗，其余保持纯文本（先转义再替换，防注入）
  function fmt(s) {
    return esc(s).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  }

  function atBottom() {
    thread.scrollTop = thread.scrollHeight;
  }

  function setStatus(kind, text) {
    statusEl.className = "status " + kind;
    statusText.textContent = text;
  }

  function addUser(text) {
    var el = document.createElement("div");
    el.className = "msg user";
    el.innerHTML = '<div class="bubble"><div class="text">' + esc(text) + "</div></div>" +
      '<div class="avatar">我</div>';
    thread.appendChild(el);
    atBottom();
  }

  function addBot(payload) {
    var el = document.createElement("div");
    el.className = "msg bot";
    var tags = [];
    var route = (payload.meta && payload.meta.route && payload.meta.route.route) || "";
    if (route) tags.push('<span class="tag">' + esc(ROUTE[route] || route) + "</span>");
    if (payload.answer_source === "model" || payload.answer_source === "hybrid") {
      tags.push('<span class="tag ok">模型回答 · 依据 ' + payload.n_docs + " 篇资料</span>");
    } else if (payload.answer_source === "extractive") {
      tags.push('<span class="tag">' + payload.n_docs + " 篇资料 · 整理成回答</span>");
    } else if (payload.answer_source === "m9-template") {
      tags.push('<span class="tag warn">资料不足 · 未作答</span>');
    }
    var secs = payload.elapsed ? payload.elapsed + "s" : "";
    if (secs) tags.push('<span class="tag">' + secs + "</span>");

    var html = '<div class="avatar">诊</div><div class="bubble">' +
      '<div class="text">' + fmt(payload.answer || "（无输出）") + "</div>" +
      '<div class="meta">' + tags.join("") + "</div>";

    var docs = payload.docs || [];
    if (docs.length) {
      html += '<details class="src"><summary>查看引用的 ' + docs.length + " 篇资料</summary>" +
        docs.map(function (d, i) {
          return '<div class="doc"><b>资料' + (i + 1) + "</b>" + esc(d) + "</div>";
        }).join("") + "</details>";
    }
    html += "</div>";

    el.innerHTML = html;
    thread.appendChild(el);
    atBottom();
  }

  function addError(msg) {
    var el = document.createElement("div");
    el.className = "msg bot";
    el.innerHTML = '<div class="avatar">诊</div><div class="bubble">' +
      '<div class="text">查询失败：' + esc(msg) + "\n请稍后重试，或换个说法描述问题。</div></div>";
    thread.appendChild(el);
    atBottom();
  }

  function addLoading() {
    var el = document.createElement("div");
    el.className = "msg bot";
    el.id = "loading";
    var tip = modelStatus === "loading" ? "首次启动，正在加载回答模型…" : "正在查阅维修资料…";
    el.innerHTML = '<div class="avatar">诊</div><div class="bubble">' +
      '<div class="text"><span class="dots"><i></i><i></i><i></i></span> ' + tip + "</div></div>";
    thread.appendChild(el);
    atBottom();
    return el;
  }

  function ask(text) {
    if (busy || !text) return;
    busy = true;
    send.disabled = true;
    if (empty) { empty.style.display = "none"; }

    addUser(text);
    var load = addLoading();
    var t0 = Date.now();

    fetch(apiUrl("api/ask"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ q: text, cfg: "A8" })
    }).then(function (r) {
      return r.json().then(function (j) { return { ok: r.ok, body: j }; });
    }).then(function (res) {
      load.remove();
      if (!res.ok || res.body.error) throw new Error(res.body.error || "服务暂不可用");
      var p = res.body;
      p.elapsed = p.elapsed || ((Date.now() - t0) / 1000).toFixed(2);
      addBot(p);
    }).catch(function (e) {
      if (load.parentNode) load.remove();
      addError(e.message || "网络异常");
    }).finally(function () {
      busy = false;
      send.disabled = false;
      input.focus();
    });
  }

  function autosize() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 150) + "px";
  }

  input.addEventListener("input", autosize);
  input.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      form.requestSubmit ? form.requestSubmit() : submit();
    }
  });

  function submit() {
    var text = (input.value || "").trim();
    if (!text) return;
    input.value = "";
    autosize();
    ask(text);
  }

  form.addEventListener("submit", function (e) {
    e.preventDefault();
    submit();
  });

  ($("#samples") || { addEventListener: function () {} }).addEventListener("click", function (e) {
    var b = e.target.closest("button[data-q]");
    if (!b) return;
    ask(b.getAttribute("data-q"));
  });

  function boot() {
    autosize();
    if (!window.fetch) {
      setStatus("off", "浏览器不支持");
      return;
    }
    fetch(apiUrl("api/health")).then(function (r) {
      if (!r.ok) throw new Error("no backend");
      return r.json();
    }).then(function (h) {
      modelStatus = h.model_status || "disabled";
      if (h.ready === false) {
        setStatus("off", "索引加载中");
      } else {
        setStatus("on", "在线 · " + (h.docs ? h.docs.toLocaleString() + " 篇资料" : "实时检索"));
      }
      // 深链：?q=xxx 直接提问
      var m = location.search.match(/[?&]q=([^&]*)/);
      if (m && m[1]) ask(decodeURIComponent(m[1].replace(/\+/g, " ")));
    }).catch(function () {
      setStatus("off", "未连接");
      input.disabled = true;
      input.placeholder = "检索服务未连接";
      send.disabled = true;
    });
  }

  boot();
})();
