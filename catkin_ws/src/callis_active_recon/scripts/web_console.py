#!/usr/bin/env python3
"""Callis Qwen VLM 实时决策展示台。

本模块只依赖 Python 标准库，提供：

* :class:`WebConsoleServer` —— 基于 ``ThreadingHTTPServer`` 的轻量 Web 服务，
  采用明亮、简洁的浅色界面实时展示 Qwen VLM 的文字推理输出、选中视点、
  三维语义沙盒查询与全局 SoM 影像；同时保留 ``/api/mission`` 与 ``/api/command``
  后端接口以兼容脚本与自动化调用。
* :func:`export_trace_html` —— 将一次任务的汇总信息与逐轮 trace 导出为
  自包含、明亮浅色主题的离线回放 HTML。

设计约束：
    - 不引入 Flask/FastAPI 等第三方 Web 框架；
    - 页面不依赖任何外网 CDN，原生 ``fetch`` 每 1.5 秒轮询 ``/api/state``；
    - 图片服务只允许 ``output_dir`` 根目录下的 ``.png`` / ``.jpg`` 文件，
      并对路径穿越做严格校验。
"""

from __future__ import annotations

import html
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Union
from urllib.parse import quote, unquote, urlsplit

__all__ = ["WebConsoleServer", "export_trace_html"]

ALLOWED_COMMANDS = frozenset({"stop_mission", "return_home"})
ALLOWED_UGV_COMMANDS = frozenset({"stop", "resume", "return_start"})
_ALLOWED_IMAGE_SUFFIXES = frozenset({".png", ".jpg"})
_MAX_REQUEST_BYTES = 2 * 1024 * 1024
_POLL_INTERVAL_MS = 1500


# ---------------------------------------------------------------------------
# 单页展示界面（明亮简洁风格，纯原生 HTML/CSS/JS，无外部依赖）
# ---------------------------------------------------------------------------

_PAGE_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CALLIS · Qwen VLM 主动侦察与决策输出</title>
<style>
:root {
  --bg: #f6f8fa;
  --surface: #ffffff;
  --surface-soft: #f8fafc;
  --border: #e2e8f0;
  --border-strong: #cbd5e1;
  --text: #0f172a;
  --text-2: #334155;
  --muted: #64748b;
  --blue: #2563eb;
  --blue-soft: #eff6ff;
  --blue-border: #bfdbfe;
  --emerald: #059669;
  --emerald-soft: #ecfdf5;
  --emerald-border: #a7f3d0;
  --amber: #b45309;
  --amber-soft: #fffbeb;
  --amber-border: #fde68a;
  --rose: #be123c;
  --rose-soft: #fff1f2;
  --rose-border: #fecdd3;
  --radius: 12px;
  --mono: "JetBrains Mono", "SFMono-Regular", ui-monospace, Menlo, Consolas, monospace;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  min-height: 100vh;
  background: var(--bg);
  color: var(--text);
  font-family: "Inter", "PingFang SC", "Noto Sans SC", "Microsoft YaHei", system-ui, -apple-system, sans-serif;
  font-size: 14px;
  line-height: 1.6;
  -webkit-font-smoothing: antialiased;
}
.num { font-family: var(--mono); font-variant-numeric: tabular-nums; }

/* 顶部简洁状态栏 */
.topbar {
  position: sticky;
  top: 0;
  z-index: 20;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px 20px;
  padding: 13px 28px;
  background: rgba(255, 255, 255, 0.96);
  border-bottom: 1px solid var(--border);
}
.brand-group {
  display: flex;
  align-items: center;
  gap: 12px;
}
.brand-mark {
  width: 10px;
  height: 10px;
  border-radius: 3px;
  background: var(--blue);
  flex-shrink: 0;
}
.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 15.5px;
  font-weight: 700;
  color: var(--text);
}
.brand span {
  font-weight: 400;
  font-size: 13px;
  color: var(--muted);
  border-left: 1px solid var(--border);
  padding-left: 12px;
}

.telemetry {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 10px;
}
.kpi {
  display: inline-flex;
  align-items: baseline;
  gap: 6px;
  padding: 5px 11px;
  border-radius: 8px;
  background: var(--surface-soft);
  border: 1px solid var(--border);
  font-size: 12.5px;
  color: var(--muted);
}
.kpi b {
  color: var(--text);
  font-weight: 600;
  font-family: var(--mono);
  font-variant-numeric: tabular-nums;
}
.conn {
  font-size: 12px;
  color: var(--muted);
  padding-left: 2px;
}

.badge {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 12px;
  border-radius: 999px;
  border: 1px solid var(--border-strong);
  background: var(--surface-soft);
  color: var(--text-2);
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.03em;
}
.badge::before {
  content: "";
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: currentColor;
}
.badge.active { color: var(--emerald); background: var(--emerald-soft); border-color: var(--emerald-border); }
.badge.busy { color: var(--amber); background: var(--amber-soft); border-color: var(--amber-border); }
.badge.return { color: var(--blue); background: var(--blue-soft); border-color: var(--blue-border); }
.badge.done { color: var(--emerald); background: var(--emerald-soft); border-color: var(--emerald-border); }
.badge.fault { color: var(--rose); background: var(--rose-soft); border-color: var(--rose-border); }
.badge.offline { color: var(--muted); background: var(--surface-soft); border-color: var(--border); }

main {
  max-width: 1460px;
  margin: 0 auto;
  padding: 20px 28px 44px;
}

/* 提示条 */
.fault-banner {
  display: none;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 16px;
  padding: 12px 16px;
  border-radius: 10px;
  border: 1px solid var(--rose-border);
  border-left: 4px solid var(--rose);
  background: var(--rose-soft);
  color: var(--rose);
  font-size: 13.5px;
}
.fault-banner.show { display: flex; }
.fault-banner code {
  font-family: var(--mono);
  font-size: 12px;
  background: rgba(190, 18, 60, 0.08);
  padding: 2px 6px;
  border-radius: 5px;
}

.report-banner {
  margin-bottom: 16px;
  padding: 15px 18px;
  border-radius: var(--radius);
  border: 1px solid var(--emerald-border);
  border-left: 4px solid var(--emerald);
  background: var(--emerald-soft);
}
.report-banner h2 {
  margin: 0 0 6px;
  font-size: 14px;
  font-weight: 700;
  color: var(--emerald);
}
.report-banner p { margin: 0; color: var(--text); font-size: 14.5px; }

/* 主体双栏：左侧主打 Qwen 文字输出，右侧辅助影像 */
.layout {
  display: grid;
  grid-template-columns: minmax(0, 1.38fr) minmax(320px, 0.82fr);
  gap: 18px;
  align-items: start;
}
@media (max-width: 1040px) { .layout { grid-template-columns: 1fr; } }
.column {
  display: flex;
  flex-direction: column;
  gap: 16px;
  min-width: 0;
}

/* 卡片容器 */
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 18px 20px;
}
.card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 14px;
  padding-bottom: 10px;
  border-bottom: 1px solid var(--border);
}
.card-head h2 {
  margin: 0;
  font-size: 14.5px;
  font-weight: 700;
  color: var(--text);
}
.card-sub {
  font-size: 12px;
  color: var(--muted);
}

/* 当前轮次 Qwen 重点输出卡片 */
.latest-card {
  border-left: 4px solid var(--blue);
}
.latest-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 12px;
}
.latest-reasoning {
  font-size: 16px;
  line-height: 1.78;
  color: var(--text);
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  margin: 0 0 14px;
}
.latest-progress {
  padding: 9px 13px;
  border-radius: 8px;
  background: var(--surface-soft);
  border: 1px solid var(--border);
  color: var(--text-2);
  font-size: 13px;
  margin-bottom: 12px;
}
.meta-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 8px;
}
.meta-label {
  font-size: 12px;
  color: var(--muted);
  margin-right: 2px;
}

/* 标签芯片 */
.chip {
  display: inline-flex;
  align-items: center;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  background: var(--surface-soft);
  border: 1px solid var(--border);
  color: var(--text-2);
}
.chip.round { background: var(--blue-soft); border-color: var(--blue-border); color: var(--blue); }
.chip.vp { background: var(--emerald-soft); border-color: var(--emerald-border); color: var(--emerald); font-family: var(--mono); }
.chip.tool { background: var(--amber-soft); border-color: var(--amber-border); color: var(--amber); font-family: var(--mono); font-weight: 500; }

/* 历史时间轴 */
.timeline {
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.round-item {
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
  background: var(--surface-soft);
}
.round-item-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
}
.round-item-head .left {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 7px;
}
.round-reasoning {
  margin: 0 0 10px;
  font-size: 14.5px;
  line-height: 1.7;
  color: var(--text);
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
.round-progress {
  font-size: 12.5px;
  color: var(--text-2);
  margin-bottom: 8px;
}
details.raw-json {
  margin-top: 8px;
}
details.raw-json summary {
  cursor: pointer;
  font-size: 12px;
  color: var(--muted);
  user-select: none;
}
details.raw-json summary:hover { color: var(--blue); }
details.raw-json pre {
  margin: 6px 0 0;
  padding: 10px 12px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text-2);
  font-family: var(--mono);
  font-size: 11.5px;
  line-height: 1.5;
  white-space: pre-wrap;
  word-break: break-word;
  max-height: 260px;
  overflow: auto;
}

/* 右侧图像与候选表 */
.image-list {
  display: grid;
  grid-template-columns: 1fr;
  gap: 10px;
}
.image-card {
  margin: 0;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--surface-soft);
  overflow: hidden;
  cursor: zoom-in;
  transition: border-color .15s ease;
}
.image-card:hover { border-color: var(--blue); }
.image-card img {
  display: block;
  width: 100%;
  max-height: 360px;
  object-fit: contain;
  background: #f1f5f9;
}
.image-card figcaption {
  padding: 7px 11px;
  font-size: 12px;
  color: var(--text-2);
  border-top: 1px solid var(--border);
  background: var(--surface);
}
.image-card.missing { opacity: .45; }

table.compact {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}
table.compact th, table.compact td {
  text-align: left;
  padding: 7px 8px;
  border-bottom: 1px solid var(--border);
}
table.compact th {
  color: var(--muted);
  font-weight: 600;
  background: var(--surface-soft);
}
table.compact td {
  color: var(--text-2);
  font-family: var(--mono);
  font-size: 12px;
}
table.compact td.reason-cell {
  font-family: inherit;
  color: var(--text-2);
}

.empty {
  padding: 18px 14px;
  border: 1px dashed var(--border-strong);
  border-radius: 9px;
  text-align: center;
  color: var(--muted);
  font-size: 13px;
  background: var(--surface-soft);
}

/* 浅色灯箱 */
.lightbox {
  position: fixed;
  inset: 0;
  z-index: 60;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px;
  background: rgba(15, 23, 42, 0.55);
  backdrop-filter: blur(4px);
}
.lightbox[hidden] { display: none; }
.lightbox-box {
  max-width: min(92vw, 1280px);
  max-height: 90vh;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  box-shadow: 0 24px 60px rgba(15, 23, 42, 0.25);
}
.lightbox-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 16px;
  border-bottom: 1px solid var(--border);
  font-size: 13px;
  color: var(--text-2);
}
.lightbox-close {
  border: 1px solid var(--border);
  background: var(--surface-soft);
  color: var(--text);
  border-radius: 7px;
  padding: 4px 10px;
  cursor: pointer;
  font-size: 12.5px;
}
.lightbox-close:hover { border-color: var(--blue); color: var(--blue); }
.lightbox-box img {
  display: block;
  max-width: 100%;
  max-height: calc(90vh - 52px);
  object-fit: contain;
  background: #f8fafc;
}

/* 地面无人车 · 空地协同导航 */
.ugv-card { margin-bottom: 16px; }
.ugv-body {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 260px;
  gap: 16px;
  align-items: start;
}
@media (max-width: 820px) { .ugv-body { grid-template-columns: 1fr; } }
.ugv-metrics {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 8px;
}
.ugv-metric {
  padding: 7px 10px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface-soft);
}
.ugv-metric span {
  display: block;
  margin-bottom: 2px;
  color: var(--muted);
  font-size: 11.5px;
}
.ugv-metric b {
  display: block;
  color: var(--text);
  font-family: var(--mono);
  font-size: 13px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  overflow-wrap: anywhere;
}
.ugv-empty {
  padding: 6px 0;
  color: var(--muted);
  font-size: 13px;
}
.ugv-map {
  display: block;
  margin: 0;
  padding: 6px;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--surface-soft);
}
.ugv-map[hidden], .ugv-map.missing { display: none; }
.ugv-map img {
  display: block;
  width: 100%;
  border-radius: 6px;
}
.ugv-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 12px;
  padding-top: 12px;
  border-top: 1px dashed var(--border);
}
.ugv-controls input {
  flex: 1 1 220px;
  min-width: 180px;
  padding: 7px 10px;
  border: 1px solid var(--border-strong);
  border-radius: 8px;
  background: var(--surface);
  color: var(--text);
  font: inherit;
  font-size: 12.5px;
}
.ugv-controls input:focus {
  outline: 2px solid var(--blue-border);
  border-color: var(--blue);
}
.ugv-btn {
  padding: 7px 12px;
  border: 1px solid var(--border-strong);
  border-radius: 8px;
  background: var(--surface);
  color: var(--text-2);
  font: inherit;
  font-size: 12.5px;
  cursor: pointer;
}
.ugv-btn:hover { border-color: var(--blue); color: var(--blue); }
.ugv-btn.primary {
  border-color: var(--blue);
  background: var(--blue);
  color: #ffffff;
}
.ugv-btn.primary:hover { color: #ffffff; filter: brightness(1.04); }
.ugv-btn.danger {
  border-color: var(--rose-border);
  background: var(--rose-soft);
  color: var(--rose);
}
.ugv-note {
  min-height: 1.2em;
  color: var(--muted);
  font-size: 12px;
}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand-group">
    <span class="brand-mark" aria-hidden="true"></span>
    <div class="brand">
      CALLIS · Qwen VLM 主动侦察与决策输出
      <span>三维语义沙盒按需查询 · 自主补扫闭环</span>
    </div>
  </div>
  <div class="telemetry">
    <span id="status-badge" class="badge offline">CONNECTING</span>
    <span class="kpi">位置 <b id="uav-pos">--</b></span>
    <span class="kpi">用时 <b id="elapsed">--</b> / <b id="budget">--</b></span>
    <span class="kpi">语义覆盖 <b id="voxel-ratio">--</b></span>
    <span class="kpi">决策轮次 <b id="round-count">0</b></span>
    <span id="conn" class="conn">连接中…</span>
  </div>
</header>

<main>
  <div id="fault-banner" class="fault-banner" role="alert">
    <div><strong>定位异常熔断（FAULT_ODOM_DIVERGED）</strong> · 已停止下发新目标并保持悬停保护：<code id="fault-reason">--</code></div>
  </div>

  <div id="report-wrap"></div>

  <section class="card ugv-card" id="ugv-card">
    <div class="card-head">
      <h2>地面无人车 · 空地协同导航</h2>
      <span class="card-sub" id="ugv-sub">等待车端状态</span>
    </div>
    <div class="ugv-body">
      <div>
        <div id="ugv-status" class="ugv-status">
          <div class="ugv-empty">暂无地面无人车状态，等待车端上报…</div>
        </div>
        <div class="ugv-controls">
          <input id="ugv-goal-input" type="text" autocomplete="off"
                 placeholder="坐标 42,44 或语义目标 东侧主路">
          <button id="ugv-goal-send" class="ugv-btn primary" type="button">发送车端目标</button>
          <button id="ugv-stop" class="ugv-btn danger" type="button">车端急停</button>
          <button id="ugv-return" class="ugv-btn" type="button">返回起点</button>
          <span id="ugv-note" class="ugv-note" role="status"></span>
        </div>
      </div>
      <figure class="ugv-map" id="ugv-map-wrap" hidden>
        <img id="ugv-costmap" alt="地面无人车语义代价图" loading="lazy"
             src="/images/ugv_costmap.png"
             data-src="/images/ugv_costmap.png"
             onerror="this.parentNode.classList.add('missing')">
      </figure>
    </div>
  </section>

  <div class="layout">
    <div class="column">
      <section class="card latest-card">
        <div class="card-head">
          <h2>当前轮次 Qwen 决策输出</h2>
          <span class="card-sub" id="current-task-sub">自动补全三维语义地图未知区域</span>
        </div>
        <div id="latest-body">
          <div class="empty">正在等待 Qwen VLM 返回首轮决策输出…</div>
        </div>
      </section>

      <section class="card">
        <div class="card-head">
          <h2>Qwen 决策输出时间轴</h2>
          <span class="card-sub">按最新轮次倒序展示</span>
        </div>
        <div id="timeline" class="timeline">
          <div class="empty">暂无历史决策记录</div>
        </div>
      </section>
    </div>

    <div class="column">
      <section class="card">
        <div class="card-head">
          <h2>全局 SoM 标注俯视图</h2>
          <span class="card-sub">点击图片可放大查看</span>
        </div>
        <div id="som-grid" class="image-list">
          <div class="empty">等待生成全局 SoM 俯视图…</div>
        </div>
      </section>

      <section class="card" id="sandbox-card">
        <div class="card-head">
          <h2>三维语义沙盒局部切片</h2>
          <span class="card-sub">Qwen 按需调用的局部三维视角</span>
        </div>
        <div id="views-grid" class="image-list">
          <div class="empty">本轮暂未调用三维沙盒视角渲染</div>
        </div>
      </section>

      <section class="card">
        <div class="card-head">
          <h2>当前候选补扫视点</h2>
          <span class="card-sub">信息增益与飞行代价排序</span>
        </div>
        <div id="candidates-wrap">
          <div class="empty">暂无候选视点</div>
        </div>
      </section>
    </div>
  </div>
</main>

<div id="lightbox" class="lightbox" hidden>
  <div class="lightbox-box">
    <div class="lightbox-bar">
      <span id="lightbox-caption"></span>
      <button id="lightbox-close" class="lightbox-close" type="button">关闭</button>
    </div>
    <img id="lightbox-img" alt="">
  </div>
</div>

<script>
(function () {
  var lastSomKey = "";
  var lastViewsKey = "";
  var lastTimelineKey = "";
  var ugvMapRequested = false;

  function $(id) { return document.getElementById(id); }

  function esc(v) {
    return String(v === undefined || v === null ? "" : v)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function first() {
    for (var i = 0; i < arguments.length; i += 1) {
      var v = arguments[i];
      if (v !== undefined && v !== null && v !== "") return v;
    }
    return null;
  }

  function asArray(v) {
    if (v === undefined || v === null || v === "") return [];
    return Array.isArray(v) ? v : [v];
  }

  function asNumber(v) {
    var n = Number(v);
    return (v !== "" && v !== null && v !== undefined && isFinite(n)) ? n : null;
  }

  function fmtNumber(v, digits) {
    var n = asNumber(v);
    return n === null ? "--" : n.toFixed(digits === undefined ? 1 : digits);
  }

  function fmtDuration(v) {
    var n = asNumber(v);
    if (n === null) return "--";
    if (n < 60) return n.toFixed(1) + " s";
    var m = Math.floor(n / 60);
    var s = Math.round(n - m * 60);
    return m + "m " + (s < 10 ? "0" + s : s) + "s";
  }

  function fmtPercent(v) {
    var n = asNumber(v);
    if (n === null) return "--";
    var pct = n <= 1.0001 ? n * 100 : n;
    return pct.toFixed(1) + "%";
  }

  function basename(p) {
    var s = String(p || "").replace(/\\/g, "/");
    var q = s.indexOf("?");
    if (q >= 0) s = s.slice(0, q);
    var parts = s.split("/");
    return parts[parts.length - 1] || "";
  }

  function itemSrc(item) {
    if (typeof item === "string") return item;
    if (item && typeof item === "object") {
      return first(item.path, item.file, item.filename, item.url, item.image, item.src, item.name) || "";
    }
    return "";
  }

  function itemCaption(item, idx) {
    if (item && typeof item === "object") {
      return first(item.label, item.caption, item.title, item.name, "视图 " + (idx + 1));
    }
    return basename(item) || ("视图 " + (idx + 1));
  }

  function imageUrl(item) {
    var raw = String(itemSrc(item) || "");
    if (!raw) return "";
    if (raw.indexOf("data:image/") === 0) return raw;
    return "/images/" + encodeURIComponent(basename(raw));
  }

  function isSom(item) { return /som/i.test(String(itemSrc(item))); }

  function collectImages() {
    var out = [];
    for (var i = 0; i < arguments.length; i += 1) {
      var v = arguments[i];
      if (v === undefined || v === null || v === "") continue;
      if (Array.isArray(v)) out = out.concat(v);
      else if (typeof v === "object" && !itemSrc(v)) continue;
      else out.push(v);
    }
    var seen = {};
    return out.filter(function (item) {
      var key = imageUrl(item);
      if (!key || seen[key]) return false;
      seen[key] = true;
      return true;
    });
  }

  function summarizeSandboxCall(call) {
    if (typeof call === "string") return call;
    if (!call || typeof call !== "object") return "";
    var name = first(call.name, call.tool, call.action, "sandbox");
    var res = call.result && typeof call.result === "object" ? call.result : {};
    var parts = [name];
    if (Array.isArray(res.center_xy) && res.center_xy.length >= 2) {
      parts.push("(" + fmtNumber(res.center_xy[0], 1) + ", " + fmtNumber(res.center_xy[1], 1) + ")");
    }
    if (res.known_pct !== undefined && res.known_pct !== null) {
      parts.push("已知 " + fmtNumber(res.known_pct, 1) + "%");
    }
    if (call.duration_s !== undefined && call.duration_s !== null) {
      parts.push(fmtNumber(call.duration_s, 2) + "s");
    }
    return parts.join(" · ");
  }

  function normalizeState(raw) {
    var s = (raw && typeof raw === "object") ? raw : {};
    var roundSource = [];
    [s.rounds, s.trace_entries, s.history, s.iterations].some(function (arr) {
      if (Array.isArray(arr) && arr.length) { roundSource = arr; return true; }
      return false;
    });
    var rounds = asArray(roundSource).filter(function (r) { return r && typeof r === "object"; });
    var current = (s.current_round && typeof s.current_round === "object")
      ? s.current_round
      : (rounds.length ? rounds[rounds.length - 1] : null);
    var uav = first(s.uav_position, s.uav, s.position, s.pose, {});
    if (Array.isArray(uav)) uav = { x: uav[0], y: uav[1], z: uav[2] };
    if (!uav || typeof uav !== "object") uav = {};
    var map = first(s.map_stats, s.map, s.semantic_map, {});
    if (!map || typeof map !== "object") map = {};
    var status = String(first(s.status, s.state, s.mission_status, "ACTIVE")).toUpperCase();
    return {
      raw: s,
      rounds: rounds,
      current: current,
      uav: uav,
      map: map,
      status: status,
      elapsed: first(s.elapsed_s, s.flight_time_s, s.elapsed),
      budget: first(s.budget_s, s.mission_budget_s, s.budget),
      knownRatio: first(map.known_ratio, map.coverage_ratio, map.coverage, s.known_ratio),
      currentTask: first(s.current_task, s.current_mission, s.mission, s.task, ""),
      missionReport: first(s.mission_report, s.report, null),
      faultReason: first(s.fault_reason, s.error_reason, null),
      ugv: normalizeUgv(s.ugv)
    };
  }

  function normalizeUgv(raw) {
    if (!raw) return null;
    if (typeof raw === "string") {
      try { raw = JSON.parse(raw); } catch (err) { return null; }
    }
    if (Array.isArray(raw)) {
      if (!raw.length) return null;
      return { path: raw };
    }
    if (typeof raw !== "object") return null;
    return Object.keys(raw).length ? raw : null;
  }

  function statusLabel(st) {
    var map = {
      ACTIVE: "主动侦察中",
      MISSION_ACTIVE: "任务执行中",
      RETURNING_HOME: "自主返航中",
      LANDING: "自主降落中",
      HOVER_STANDBY: "悬停待命",
      DONE: "补扫完成 · 已降落",
      FAULT_ODOM_DIVERGED: "定位异常保护"
    };
    return map[st] || st;
  }

  function renderTop(n) {
    var badge = $("status-badge");
    var st = n.status;
    badge.textContent = statusLabel(st);
    var cls = "badge ";
    if (st === "MISSION_ACTIVE") cls += "busy";
    else if (st === "RETURNING_HOME" || st === "LANDING") cls += "return";
    else if (st === "DONE" || st === "ACTIVE") cls += "active";
    else if (st === "FAULT_ODOM_DIVERGED") cls += "fault";
    else cls += "offline";
    badge.className = cls;

    var fb = $("fault-banner");
    if (st === "FAULT_ODOM_DIVERGED") {
      fb.classList.add("show");
      $("fault-reason").textContent = n.faultReason ? String(n.faultReason) : "odometry diverged";
    } else {
      fb.classList.remove("show");
    }

    var uav = n.uav || {};
    var x = first(uav.x, uav[0]);
    var y = first(uav.y, uav[1]);
    var z = first(uav.z, uav[2]);
    $("uav-pos").textContent = (asNumber(x) !== null)
      ? fmtNumber(x, 1) + ", " + fmtNumber(y, 1) + ", " + fmtNumber(z, 1) + " m"
      : "--";
    $("elapsed").textContent = fmtDuration(n.elapsed);
    $("budget").textContent = fmtDuration(n.budget);
    $("voxel-ratio").textContent = fmtPercent(n.knownRatio);
    $("round-count").textContent = String(n.rounds.length);
    if (n.currentTask) $("current-task-sub").textContent = String(n.currentTask);
  }

  function ugvPoint(value) {
    if (!value) return null;
    if (Array.isArray(value)) return { x: value[0], y: value[1] };
    if (typeof value === "object") {
      return { x: first(value.x, value[0]), y: first(value.y, value[1]) };
    }
    return null;
  }

  function ugvCoordText(value) {
    var p = ugvPoint(value);
    if (!p) return "--";
    var x = asNumber(p.x);
    var y = asNumber(p.y);
    if (x === null || y === null) return "--";
    return fmtNumber(x, 1) + ", " + fmtNumber(y, 1) + " m";
  }

  function ugvGoalText(u) {
    var raw = first(
      u.goal, u.target, u.target_pose, u.target_goal, u.goal_pose,
      u.destination, u.mission, u.mission_goal
    );
    if (raw === null) return "--";
    if (typeof raw === "string") return raw;
    var text = ugvCoordText(raw);
    return text === "--" ? String(raw) : text;
  }

  function ugvMetric(label, value) {
    return '<div class="ugv-metric"><span>' + esc(label) + "</span><b>" +
      esc(value) + "</b></div>";
  }

  function showUgvMap() {
    var wrap = $("ugv-map-wrap");
    var img = $("ugv-costmap");
    if (!wrap || !img) return;
    wrap.hidden = false;
    if (!ugvMapRequested) {
      ugvMapRequested = true;
      var base = img.getAttribute("data-src") || "/images/ugv_costmap.png";
      wrap.classList.remove("missing");
      img.src = base + "?t=" + Date.now();
    }
  }

  function renderUgv(raw) {
    var box = $("ugv-status");
    var sub = $("ugv-sub");
    var wrap = $("ugv-map-wrap");
    var u = normalizeUgv(raw);
    if (!u) {
      box.innerHTML = '<div class="ugv-empty">暂无地面无人车状态，等待车端上报…</div>';
      sub.textContent = "等待车端状态";
      if (wrap) wrap.hidden = true;
      return;
    }

    var state = first(u.state, u.status, u.nav_state, u.navigation_state, u.mission_state);
    var mode = first(u.mode, u.nav_mode, u.navigation_mode, u.driving_mode);
    var current = first(u.position, u.pose, u.current_pose, u.xy, u.current_xy);
    if (current === null && (u.x !== undefined || u.y !== undefined)) {
      current = { x: u.x, y: u.y };
    }
    var remaining = first(
      u.remaining_distance_m, u.remaining_distance, u.distance_remaining_m,
      u.remaining_m, u.goal_distance_m, u.distance_to_goal_m
    );
    var roadFit = first(
      u.road_fit_ratio, u.road_fit, u.road_ratio, u.road_adherence_ratio,
      u.road_fit_pct, u.semantic_road_ratio
    );
    var minLaser = first(
      u.min_laser_distance_m, u.min_laser_distance, u.min_laser_range_m,
      u.min_scan_m, u.lidar_min_distance_m, u.lidar_min_range_m,
      u.nearest_obstacle_m
    );
    var avoid = first(u.avoid_count, u.avoidance_count, u.avoid_events, u.obstacle_avoid_count);
    var estop = first(u.estop_count, u.emergency_stop_count, u.estop_events, u.emergency_stops);
    var mileage = first(
      u.odometer_m, u.mileage_m, u.traveled_distance_m, u.distance_traveled_m,
      u.odom_distance_m
    );

    var remainingText = asNumber(remaining) === null ? "--" : fmtNumber(remaining, 1) + " m";
    var laserText = asNumber(minLaser) === null ? "--" : fmtNumber(minLaser, 2) + " m";
    var mileageText = asNumber(mileage) === null ? "--" : fmtNumber(mileage, 1) + " m";

    var metrics = [
      ugvMetric("状态", first(state, "--")),
      ugvMetric("模式", first(mode, "--")),
      ugvMetric("当前坐标", ugvCoordText(current)),
      ugvMetric("目标点", ugvGoalText(u)),
      ugvMetric("剩余距离", remainingText),
      ugvMetric("道路贴合比", fmtPercent(roadFit)),
      ugvMetric("最小激光距离", laserText),
      ugvMetric("避障/急停次数", fmtNumber(avoid, 0) + " / " + fmtNumber(estop, 0)),
      ugvMetric("已行驶里程", mileageText)
    ];
    box.innerHTML = '<div class="ugv-metrics">' + metrics.join("") + "</div>";
    sub.textContent = "实时车端状态";
    showUgvMap();
  }

  function renderReport(report) {
    var wrap = $("report-wrap");
    if (report === null || report === undefined || report === "") {
      wrap.innerHTML = "";
      return;
    }
    var text = (typeof report === "object")
      ? first(report.answer, report.summary, report.report, JSON.stringify(report, null, 2))
      : String(report);
    wrap.innerHTML = '<section class="report-banner"><h2>任务总结报告</h2><p>' + esc(text) + "</p></section>";
  }

  function viewpointLabel(item) {
    if (item && typeof item === "object") {
      return String(first(item.label, item.id, item.viewpoint_id, item.name, JSON.stringify(item)));
    }
    return String(item);
  }

  function roundTimeChip(r) {
    var dur = first(r.duration_s, r.latency_s, r.cost_s);
    if (dur !== null) return '<span class="chip">耗时 ' + esc(fmtDuration(dur)) + "</span>";
    var el = first(r.elapsed_s, r.elapsed);
    if (el !== null) return '<span class="chip">时刻 ' + esc(fmtDuration(el)) + "</span>";
    return "";
  }

  function renderLatest(n) {
    var box = $("latest-body");
    var r = n.current;
    if (!r) {
      box.innerHTML = '<div class="empty">正在等待 Qwen VLM 返回首轮决策输出…</div>';
      return;
    }
    var no = first(r.round, r.round_index, r.iteration, r.index, n.rounds.length || 1);
    var phase = first(r.phase, r.stage, r.state, "PLAN");
    var reasoning = first(r.reasoning, r.thought, r.rationale, r.qwen_reasoning, r.reason, "（本轮未提供文字理由）");
    var progress = first(r.progress, r.task_progress, null);
    var selected = asArray(first(r.selected_viewpoints, r.selected, r.viewpoint_queue, r.next_viewpoints, []));
    var calls = asArray(first(r.sandbox_calls, r.tool_calls, r.sandbox_queries, r.calls, []));

    var html = '<div class="latest-meta">' +
      '<span class="chip round">第 ' + esc(no) + " 轮</span>" +
      '<span class="chip">' + esc(phase) + "</span>" +
      roundTimeChip(r) +
      "</div>";
    html += '<p class="latest-reasoning">' + esc(reasoning) + "</p>";
    if (progress !== null && progress !== "") {
      var pText = (typeof progress === "number")
        ? "任务进度 " + (progress <= 1 ? (progress * 100).toFixed(1) : progress.toFixed(1)) + "%"
        : (typeof progress === "object" ? JSON.stringify(progress) : String(progress));
      html += '<div class="latest-progress">' + esc(pText) + "</div>";
    }
    if (selected.length) {
      html += '<div class="meta-row"><span class="meta-label">规划视点：</span>' +
        selected.map(function (vp) { return '<span class="chip vp">' + esc(viewpointLabel(vp)) + "</span>"; }).join("") +
        "</div>";
    }
    if (calls.length) {
      html += '<div class="meta-row"><span class="meta-label">沙盒查询：</span>' +
        calls.map(function (c) {
          var s = summarizeSandboxCall(c);
          return s ? '<span class="chip tool">' + esc(s) + "</span>" : "";
        }).join("") +
        "</div>";
    }
    box.innerHTML = html;
  }

  function renderTimeline(n) {
    var timeline = $("timeline");
    if (!n.rounds.length) {
      if (lastTimelineKey !== "empty") {
        lastTimelineKey = "empty";
        timeline.innerHTML = '<div class="empty">暂无历史决策记录</div>';
      }
      return;
    }
    var key = String(n.rounds.length) + ":" + JSON.stringify(n.rounds[n.rounds.length - 1].reasoning || "");
    if (key === lastTimelineKey) return;
    lastTimelineKey = key;

    var indexed = n.rounds.map(function (r, i) { return { r: r, i: i }; }).reverse();
    timeline.innerHTML = indexed.map(function (entry) {
      var r = entry.r;
      var no = first(r.round, r.round_index, r.iteration, r.index, entry.i + 1);
      var phase = first(r.phase, r.stage, r.state, "PLAN");
      var reasoning = first(r.reasoning, r.thought, r.rationale, r.qwen_reasoning, r.reason, "—");
      var progress = first(r.progress, r.task_progress, null);
      var selected = asArray(first(r.selected_viewpoints, r.selected, r.viewpoint_queue, r.next_viewpoints, []));
      var calls = asArray(first(r.sandbox_calls, r.tool_calls, r.sandbox_queries, r.calls, []));
      var output = first(r.output, r.decision, r.output_json, r.qwen_output, r.result, null);

      var html = '<article class="round-item"><div class="round-item-head"><div class="left">' +
        '<span class="chip round">第 ' + esc(no) + " 轮</span>" +
        '<span class="chip">' + esc(phase) + "</span>" +
        roundTimeChip(r) +
        "</div></div>";
      html += '<p class="round-reasoning">' + esc(reasoning) + "</p>";
      if (progress !== null && progress !== "") {
        var pText = (typeof progress === "number")
          ? "进度 " + (progress <= 1 ? (progress * 100).toFixed(1) : progress.toFixed(1)) + "%"
          : (typeof progress === "object" ? JSON.stringify(progress) : String(progress));
        html += '<div class="round-progress">' + esc(pText) + "</div>";
      }
      if (selected.length) {
        html += '<div class="meta-row"><span class="meta-label">视点：</span>' +
          selected.map(function (vp) { return '<span class="chip vp">' + esc(viewpointLabel(vp)) + "</span>"; }).join("") +
          "</div>";
      }
      if (calls.length) {
        html += '<div class="meta-row"><span class="meta-label">沙盒：</span>' +
          calls.map(function (c) {
            var s = summarizeSandboxCall(c);
            return s ? '<span class="chip tool">' + esc(s) + "</span>" : "";
          }).join("") +
          "</div>";
      }
      if (output !== null) {
        var jsonText = typeof output === "string" ? output : JSON.stringify(output, null, 2);
        html += '<details class="raw-json"><summary>查看结构化 JSON</summary><pre>' + esc(jsonText) + "</pre></details>";
      }
      return html + "</article>";
    }).join("");
  }

  function renderImages(containerId, items, emptyText, cacheKind) {
    var key = items.map(imageUrl).join("|");
    if (cacheKind === "som" && key === lastSomKey) return;
    if (cacheKind === "views" && key === lastViewsKey) return;
    if (cacheKind === "som") lastSomKey = key;
    if (cacheKind === "views") lastViewsKey = key;

    var el = $(containerId);
    if (!items.length) {
      el.innerHTML = '<div class="empty">' + esc(emptyText) + "</div>";
      return;
    }
    el.innerHTML = items.map(function (item, idx) {
      var src = imageUrl(item);
      var cap = itemCaption(item, idx);
      return '<figure class="image-card" data-src="' + esc(src) + '" data-caption="' + esc(cap) + '">' +
        '<img loading="lazy" src="' + esc(src) + '" alt="' + esc(cap) + '" ' +
        'onerror="this.closest(\'.image-card\').classList.add(\'missing\')">' +
        "<figcaption>" + esc(cap) + "</figcaption></figure>";
    }).join("");
    Array.prototype.forEach.call(el.querySelectorAll(".image-card"), function (card) {
      card.addEventListener("click", function () {
        openLightbox(card.getAttribute("data-src"), card.getAttribute("data-caption"));
      });
    });
  }

  function renderSideVisuals(n) {
    var cur = n.current || {};
    var allInputs = collectImages(cur.input_images, cur.images, n.raw.input_images);
    var somItems = collectImages(
      n.raw.som_image, n.raw.som_images, n.raw.som_path,
      cur.som_image, cur.som_images, cur.som_path, cur.global_som
    );
    var viewItems = collectImages(
      cur.views_3d, cur.view_3d, cur.images_3d, cur.sandbox_views,
      cur.three_d_views, cur.views, n.raw.views_3d, n.raw.images_3d
    );
    if (!somItems.length) somItems = allInputs.filter(isSom);
    if (!viewItems.length) viewItems = allInputs.filter(function (x) { return !isSom(x); });

    renderImages("som-grid", somItems, "等待生成全局 SoM 俯视图…", "som");
    renderImages("views-grid", viewItems, "本轮暂未调用三维沙盒视角渲染", "views");

    var rawCand = first(cur.candidate_viewpoints, cur.candidates, n.raw.candidate_viewpoints, n.raw.candidates, []);
    var wrap = $("candidates-wrap");
    if (!Array.isArray(rawCand) || !rawCand.length) {
      wrap.innerHTML = '<div class="empty">暂无候选视点</div>';
      return;
    }
    var rows = rawCand.slice(0, 8).map(function (item, i) {
      var id = first(item.id, item.viewpoint_id, item.name, i + 1);
      var pos = Array.isArray(item.position) ? item.position : [];
      var x = first(item.x, pos[0], "");
      var y = first(item.y, pos[1], "");
      var z = first(item.z, pos[2], "");
      var score = first(item.score, item.gain, item.value, "");
      var reason = first(item.reason, item.note, "");
      return "<tr><td><b>" + esc(id) + "</b></td><td>" +
        esc(fmtNumber(x, 1)) + ", " + esc(fmtNumber(y, 1)) + ", " + esc(fmtNumber(z, 1)) +
        "</td><td>" + esc(fmtNumber(score, 1)) + '</td><td class="reason-cell">' + esc(reason) + "</td></tr>";
    }).join("");
    wrap.innerHTML = '<table class="compact"><thead><tr><th>编号</th><th>坐标 (m)</th><th>评分</th><th>说明</th></tr></thead><tbody>' +
      rows + "</tbody></table>";
  }

  function openLightbox(src, caption) {
    if (!src) return;
    $("lightbox-img").src = src;
    $("lightbox-caption").textContent = caption || "";
    $("lightbox").hidden = false;
  }

  function closeLightbox() {
    $("lightbox").hidden = true;
    $("lightbox-img").src = "";
  }

  $("lightbox-close").addEventListener("click", closeLightbox);
  $("lightbox").addEventListener("click", function (ev) {
    if (ev.target === $("lightbox")) closeLightbox();
  });
  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape" && !$("lightbox").hidden) closeLightbox();
  });

  function setOnline(online) {
    $("conn").textContent = online ? "● 已连接" : "● 重连中…";
    $("conn").style.color = online ? "var(--emerald)" : "var(--rose)";
  }

  function setUgvNote(text, isError) {
    var note = $("ugv-note");
    if (!note) return;
    note.textContent = text || "";
    note.style.color = isError ? "var(--rose)" : "var(--muted)";
  }

  function parseUgvGoal(text) {
    var raw = String(text || "").trim();
    if (!raw) return null;
    var match = raw.match(/^([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*[,，]\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))$/);
    if (match) {
      var x = Number(match[1]);
      var y = Number(match[2]);
      if (isFinite(x) && isFinite(y)) return { x: x, y: y };
      return null;
    }
    return { mission: raw };
  }

  async function postUgv(path, payload) {
    var res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    var data = null;
    try { data = await res.json(); } catch (err) { data = null; }
    if (!res.ok || (data && data.ok === false)) {
      throw new Error((data && (data.error || data.message)) || ("HTTP " + res.status));
    }
    return data;
  }

  async function sendUgvCommand(command, label) {
    try {
      await postUgv("/api/ugv/command", { command: command });
      setUgvNote(label + "已发送", false);
    } catch (err) {
      setUgvNote(label + "失败：" + err.message, true);
    }
  }

  $("ugv-goal-send").addEventListener("click", async function () {
    var goal = parseUgvGoal($("ugv-goal-input").value);
    if (!goal) {
      setUgvNote("请输入有效坐标，例如 42,44", true);
      return;
    }
    try {
      await postUgv("/api/ugv/goal", goal);
      setUgvNote("车端目标已发送", false);
    } catch (err) {
      setUgvNote("目标发送失败：" + err.message, true);
    }
  });

  $("ugv-goal-input").addEventListener("keydown", function (ev) {
    if (ev.key === "Enter") $("ugv-goal-send").click();
  });

  $("ugv-stop").addEventListener("click", function () {
    sendUgvCommand("stop", "车端急停");
  });
  $("ugv-return").addEventListener("click", function () {
    sendUgvCommand("return_start", "返回起点");
  });

  async function poll() {
    try {
      var res = await fetch("/api/state", { cache: "no-store" });
      if (!res.ok) throw new Error("HTTP " + res.status);
      var data = await res.json();
      setOnline(true);
      var n = normalizeState(data);
      renderTop(n);
      renderUgv(n.ugv);
      renderReport(n.missionReport);
      renderLatest(n);
      renderTimeline(n);
      renderSideVisuals(n);
    } catch (err) {
      setOnline(false);
    }
  }

  poll();
  setInterval(poll, 1500);
})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# 服务端
# ---------------------------------------------------------------------------


class WebConsoleServer:
    """Callis Qwen VLM 实时决策展示 / 控制 Web 服务。

    Args:
        output_dir: 运行产物目录，``/images/<name>`` 从这里读取图片。
        host: 监听地址，默认 ``0.0.0.0``。
        port: 监听端口，默认 ``8088``；传 ``0`` 时由系统自动分配（便于测试）。
        state_provider: 返回当前状态字典的回调，供 ``/api/state`` 使用。
        on_mission: 任务下发回调，签名为 ``(mission, budget_s) -> dict``。
        on_command: 指令回调，签名为 ``(command) -> dict``，command 仅允许
            ``stop_mission`` 或 ``return_home``。
        on_ugv_goal: 地面无人车目标回调，签名为 ``(payload) -> dict``，payload
            形如 ``{"x": float, "y": float}`` 或 ``{"mission": str}``。
        on_ugv_command: 地面无人车指令回调，签名为 ``(command) -> dict``，
            command 仅允许 :data:`ALLOWED_UGV_COMMANDS` 中的值。
    """

    def __init__(
        self,
        output_dir: Union[str, Path],
        host: str = "0.0.0.0",
        port: int = 8088,
        state_provider: Optional[Callable[[], Dict[str, Any]]] = None,
        on_mission: Optional[Callable[[str, float], Dict[str, Any]]] = None,
        on_command: Optional[Callable[[str], Dict[str, Any]]] = None,
        on_ugv_goal: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        on_ugv_command: Optional[Callable[[str], Dict[str, Any]]] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.host = str(host)
        self.port = int(port)
        self.state_provider = state_provider
        self.on_mission = on_mission
        self.on_command = on_command
        self.on_ugv_goal = on_ugv_goal
        self.on_ugv_command = on_ugv_command

        self.server_port = self.port
        self.url = "http://127.0.0.1:%d" % self.server_port
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        """在 daemon 线程中启动 ``ThreadingHTTPServer``（幂等）。"""
        with self._lock:
            if self._httpd is not None:
                return
            httpd = _ConsoleHTTPServer((self.host, self.port), _ConsoleRequestHandler)
            httpd.console = self  # type: ignore[attr-defined]
            self._httpd = httpd
            self.server_port = int(httpd.server_address[1])
            display_host = "127.0.0.1" if self.host in ("", "0.0.0.0", "::") else self.host
            if ":" in display_host and not display_host.startswith("["):
                display_host = "[%s]" % display_host
            self.url = "http://%s:%d" % (display_host, self.server_port)
            thread = threading.Thread(
                target=httpd.serve_forever,
                kwargs={"poll_interval": 0.1},
                name="callis-web-console",
                daemon=True,
            )
            self._thread = thread
            thread.start()

    def stop(self) -> None:
        """优雅关闭 HTTP 服务并回收监听 socket（幂等）。"""
        with self._lock:
            httpd = self._httpd
            thread = self._thread
            self._httpd = None
            self._thread = None
        if httpd is None:
            return
        try:
            httpd.shutdown()
        finally:
            httpd.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

    def __enter__(self) -> "WebConsoleServer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    # -- helpers used by the request handler ------------------------------

    def _resolve_image(self, filename: str) -> Optional[Path]:
        """把文件名安全解析到 ``output_dir`` 内；越界或不存在返回 None。"""
        base = self.output_dir.resolve()
        candidate = (base / filename).resolve()
        try:
            candidate.relative_to(base)
        except ValueError:
            return None
        if candidate.parent != base or not candidate.is_file():
            return None
        return candidate

    def _get_state(self) -> Dict[str, Any]:
        if self.state_provider is None:
            return {}
        try:
            value = self.state_provider()
        except Exception as exc:  # noqa: BLE001 - 异常必须转成 JSON 返回
            return {"ok": False, "error": "state_provider failed: %s" % (exc,)}
        if isinstance(value, dict):
            return value
        return {"ok": False, "error": "state_provider must return a dict", "value": str(value)}


class _ConsoleHTTPServer(ThreadingHTTPServer):
    """允许端口复用、请求线程随主进程退出的 HTTP 服务。"""

    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 32


class _BadRequest(Exception):
    """请求体 / 字段校验失败。"""


class _ConsoleRequestHandler(BaseHTTPRequestHandler):
    """控制台 HTTP 路由处理器。"""

    protocol_version = "HTTP/1.1"
    server_version = "CallisWebConsole/2.0"
    sys_version = ""

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    # -- response helpers -------------------------------------------------

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
        self.close_connection = True

    def _send_json(self, payload: Any, status: int = 200) -> None:
        try:
            body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        except (TypeError, ValueError) as exc:
            status = 500
            body = json.dumps(
                {"ok": False, "error": "JSON serialization failed: %s" % (exc,)},
                ensure_ascii=False,
            ).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status)

    def _send_html(self, text: str, status: int = 200) -> None:
        self._send_bytes(text.encode("utf-8"), "text/html; charset=utf-8", status)

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json({"ok": False, "error": message}, status)

    # -- request parsing --------------------------------------------------

    def _read_json(self) -> Dict[str, Any]:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise _BadRequest("missing Content-Length")
        try:
            length = int(raw_length)
        except (TypeError, ValueError):
            raise _BadRequest("invalid Content-Length") from None
        if length <= 0:
            raise _BadRequest("empty request body")
        if length > _MAX_REQUEST_BYTES:
            raise _BadRequest("request body too large")
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise _BadRequest("invalid JSON body") from None
        if not isinstance(payload, dict):
            raise _BadRequest("JSON body must be an object")
        return payload

    # -- GET --------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        try:
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                self._send_html(_PAGE_HTML)
                return
            if path == "/api/state":
                self._send_json(self.server.console._get_state())  # type: ignore[attr-defined]
                return
            if path.startswith("/images/"):
                self._serve_image(path)
                return
            if path == "/favicon.ico":
                self._send_bytes(b"", "image/x-icon", 204)
                return
            self._send_error_json(404, "not found")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:  # noqa: BLE001
            self._send_error_json(500, "internal error: %s" % (exc,))

    def _serve_image(self, path: str) -> None:
        prefix = "/images/"
        raw_name = path[len(prefix):]
        try:
            filename = unquote(raw_name, encoding="utf-8", errors="strict")
        except UnicodeDecodeError:
            self._send_error_json(400, "invalid image filename")
            return

        if (
            not filename
            or "\x00" in filename
            or "\\" in filename
            or "/" in filename
            or Path(filename).name != filename
        ):
            self._send_error_json(400, "invalid image filename")
            return
        if Path(filename).suffix.lower() not in _ALLOWED_IMAGE_SUFFIXES:
            self._send_error_json(404, "unsupported image type")
            return

        image_path = self.server.console._resolve_image(filename)  # type: ignore[attr-defined]
        if image_path is None:
            self._send_error_json(404, "image not found")
            return
        try:
            body = image_path.read_bytes()
        except OSError as exc:
            self._send_error_json(404, "image not readable: %s" % (exc,))
            return
        content_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
        self._send_bytes(body, content_type)

    # -- POST -------------------------------------------------------------

    def do_POST(self) -> None:  # noqa: N802
        try:
            path = urlsplit(self.path).path
            if path not in (
                "/api/mission",
                "/api/command",
                "/api/ugv/goal",
                "/api/ugv/command",
            ):
                self._send_error_json(404, "not found")
                return
            try:
                payload = self._read_json()
            except _BadRequest as exc:
                self._send_error_json(400, str(exc))
                return

            if path == "/api/mission":
                self._handle_mission(payload)
            elif path == "/api/command":
                self._handle_command(payload)
            elif path == "/api/ugv/goal":
                self._handle_ugv_goal(payload)
            else:
                self._handle_ugv_command(payload)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:  # noqa: BLE001
            self._send_error_json(500, "internal error: %s" % (exc,))

    def _handle_mission(self, payload: Dict[str, Any]) -> None:
        mission = payload.get("mission")
        if not isinstance(mission, str) or not mission.strip():
            self._send_error_json(400, "mission must be a non-empty string")
            return

        budget_raw = payload.get("budget_s", 180.0)
        try:
            budget_s = float(budget_raw)
        except (TypeError, ValueError):
            self._send_error_json(400, "budget_s must be a number")
            return
        if not math.isfinite(budget_s) or budget_s <= 0:
            self._send_error_json(400, "budget_s must be a positive finite number")
            return

        callback = self.server.console.on_mission  # type: ignore[attr-defined]
        if callback is None:
            self._send_error_json(503, "mission handler is not configured")
            return
        try:
            result = callback(mission.strip(), budget_s)
        except Exception as exc:  # noqa: BLE001
            self._send_error_json(500, "mission handler failed: %s" % (exc,))
            return
        self._send_json(result if isinstance(result, dict) else {"ok": True, "result": result})

    def _handle_command(self, payload: Dict[str, Any]) -> None:
        command = payload.get("command")
        if not isinstance(command, str) or not command.strip():
            self._send_error_json(400, "command must be a non-empty string")
            return
        command = command.strip()
        if command not in ALLOWED_COMMANDS:
            self._send_error_json(
                400,
                "unsupported command %r (allowed: %s)"
                % (command, ", ".join(sorted(ALLOWED_COMMANDS))),
            )
            return

        callback = self.server.console.on_command  # type: ignore[attr-defined]
        if callback is None:
            self._send_error_json(503, "command handler is not configured")
            return
        try:
            result = callback(command)
        except Exception as exc:  # noqa: BLE001
            self._send_error_json(500, "command handler failed: %s" % (exc,))
            return
        self._send_json(result if isinstance(result, dict) else {"ok": True, "result": result})

    def _handle_ugv_goal(self, payload: Dict[str, Any]) -> None:
        """校验并转发地面无人车导航目标（坐标点或语义目标）。"""
        if "mission" in payload:
            mission = payload.get("mission")
            if not isinstance(mission, str) or not mission.strip():
                self._send_error_json(400, "mission must be a non-empty string")
                return
            goal: Dict[str, Any] = {"mission": mission.strip()}
        else:
            x = payload.get("x")
            y = payload.get("y")
            values = []
            for name, value in (("x", x), ("y", y)):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    self._send_error_json(
                        400, "%s must be a finite number" % (name,)
                    )
                    return
                number = float(value)
                if not math.isfinite(number):
                    self._send_error_json(
                        400, "%s must be a finite number" % (name,)
                    )
                    return
                values.append(number)
            goal = {"x": values[0], "y": values[1]}

        callback = self.server.console.on_ugv_goal  # type: ignore[attr-defined]
        if callback is None:
            self._send_error_json(503, "ugv goal handler is not configured")
            return
        try:
            result = callback(goal)
        except Exception as exc:  # noqa: BLE001
            self._send_error_json(500, "ugv goal handler failed: %s" % (exc,))
            return
        self._send_json(result if isinstance(result, dict) else {"ok": True, "result": result})

    def _handle_ugv_command(self, payload: Dict[str, Any]) -> None:
        """校验并转发地面无人车控制指令。"""
        command = payload.get("command")
        if not isinstance(command, str) or not command.strip():
            self._send_error_json(400, "command must be a non-empty string")
            return
        command = command.strip()
        if command not in ALLOWED_UGV_COMMANDS:
            self._send_error_json(
                400,
                "unsupported ugv command %r (allowed: %s)"
                % (command, ", ".join(sorted(ALLOWED_UGV_COMMANDS))),
            )
            return

        callback = self.server.console.on_ugv_command  # type: ignore[attr-defined]
        if callback is None:
            self._send_error_json(503, "ugv command handler is not configured")
            return
        try:
            result = callback(command)
        except Exception as exc:  # noqa: BLE001
            self._send_error_json(500, "ugv command handler failed: %s" % (exc,))
            return
        self._send_json(result if isinstance(result, dict) else {"ok": True, "result": result})


# ---------------------------------------------------------------------------
# 离线回放 HTML 导出（同步明亮简洁浅色风格）
# ---------------------------------------------------------------------------


def _first_value(mapping: Dict[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key not in mapping:
            continue
        value = mapping[key]
        if value is None:
            continue
        if isinstance(value, str) and value == "":
            continue
        return value
    return default


def _as_sequence(value: Any) -> list:
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _looks_like_image(value: str) -> bool:
    text = value.strip().lower()
    if text.startswith("data:image/"):
        return True
    return Path(urlsplit(text).path).suffix in {".png", ".jpg", ".jpeg", ".webp", ".gif"}


def _collect_images(*values: Any) -> list:
    """从字符串 / 字典 / 嵌套序列里提取图片路径，按顺序去重。"""
    found = []

    def visit(value: Any) -> None:
        if value is None:
            return
        if isinstance(value, str):
            if _looks_like_image(value):
                found.append(value)
            return
        if isinstance(value, dict):
            candidate = _first_value(
                value,
                ("path", "file", "filename", "url", "image", "src", "name"),
                None,
            )
            if isinstance(candidate, str) and _looks_like_image(candidate):
                found.append(candidate)
            return
        if isinstance(value, (list, tuple, set)):
            for item in value:
                visit(item)

    for value in values:
        visit(value)

    seen = set()
    unique = []
    for item in found:
        key = _image_relative_src(item)
        if key and key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _image_relative_src(value: Any) -> str:
    if isinstance(value, dict):
        value = _first_value(value, ("path", "file", "filename", "url", "image", "src", "name"), "")
    raw = str(value or "")
    if raw.startswith("data:image/"):
        return raw
    name = Path(raw.replace("\\", "/")).name
    if not name:
        return ""
    return quote(name, safe="")


def _render_images(images: Sequence[Any], empty_text: str = "无图像") -> str:
    if not images:
        return '<p class="empty">%s</p>' % html.escape(empty_text)
    cards = []
    for index, image in enumerate(images):
        src = _image_relative_src(image)
        if not src:
            continue
        caption = "视图 %d" % (index + 1)
        if isinstance(image, dict):
            caption = str(
                _first_value(image, ("label", "caption", "title", "name"), caption)
            )
        else:
            caption = Path(str(image).replace("\\", "/")).name or caption
        cards.append(
            '<figure class="image-card"><img src="%s" alt="%s" loading="lazy">'
            "<figcaption>%s</figcaption></figure>"
            % (html.escape(src, quote=True), html.escape(caption, quote=True), html.escape(caption))
        )
    if not cards:
        return '<p class="empty">%s</p>' % html.escape(empty_text)
    return '<div class="gallery">%s</div>' % "".join(cards)


def _render_value(value: Any) -> str:
    if value is None:
        return '<span class="muted">—</span>'
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, float)):
        return html.escape(str(value))
    if isinstance(value, str):
        return html.escape(value)
    if isinstance(value, dict):
        if not value:
            return '<span class="muted">—</span>'
        rows = []
        for key, item in value.items():
            rows.append(
                "<tr><th>%s</th><td>%s</td></tr>"
                % (html.escape(str(key)), _render_value(item))
            )
        return '<table class="kv"><tbody>%s</tbody></table>' % "".join(rows)
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        if not items:
            return '<span class="muted">—</span>'
        return "<ul>%s</ul>" % "".join("<li>%s</li>" % _render_value(item) for item in items)
    return html.escape(str(value))


def _render_json(value: Any) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    except (TypeError, ValueError):
        text = str(value)
    return html.escape(text)


def _entry_round(entry: Dict[str, Any], index: int) -> Any:
    return _first_value(
        entry,
        ("round", "round_index", "iteration", "index", "step", "loop"),
        index + 1,
    )


def _render_sandbox_calls(calls: Sequence[Any]) -> str:
    if not calls:
        return '<p class="empty">本轮无沙盒工具调用记录。</p>'
    blocks = []
    for index, call in enumerate(calls):
        if isinstance(call, str):
            blocks.append('<div class="call"><div class="call-name">%s</div></div>' % html.escape(call))
            continue
        if not isinstance(call, dict):
            continue
        name = _first_value(call, ("name", "tool", "action", "type"), "调用 %d" % (index + 1))
        args = _first_value(call, ("args", "arguments", "params", "request", "query"), None)
        result = _first_value(
            call,
            ("result", "response", "stats", "summary", "return", "output"),
            None,
        )
        block = '<div class="call"><div class="call-name">%s</div>' % html.escape(str(name))
        if args is not None:
            block += "<details><summary>调用参数</summary><pre>%s</pre></details>" % _render_json(args)
        if result is not None:
            block += "<details><summary>返回统计</summary><pre>%s</pre></details>" % _render_json(result)
        block += "</div>"
        blocks.append(block)
    return '<div class="calls">%s</div>' % "".join(blocks)


def _render_report(report: Any) -> str:
    if report is None or report == "":
        return ""
    body = _render_value(report) if isinstance(report, dict) else "<p>%s</p>" % html.escape(str(report))
    return (
        '<section class="report"><h2>任务总结报告</h2>'
        '<div class="report-body">%s</div></section>' % body
    )


def _render_trace_entry(entry: Dict[str, Any], index: int) -> str:
    number = _entry_round(entry, index)
    phase = _first_value(entry, ("phase", "stage", "state"), "UNKNOWN")
    task = _first_value(entry, ("task", "current_task", "mission", "description"), "—")
    duration = _first_value(
        entry,
        ("elapsed_s", "duration_s", "elapsed", "latency_s", "cost_s", "time_s"),
        None,
    )
    reasoning = _first_value(
        entry,
        ("reasoning", "thought", "rationale", "qwen_reasoning", "reason"),
        None,
    )
    prompt = _first_value(entry, ("prompt", "qwen_prompt", "system_prompt", "input_prompt"), None)
    calls = _as_sequence(
        _first_value(entry, ("sandbox_calls", "tool_calls", "sandbox_queries", "calls"), [])
    )
    selected = _as_sequence(
        _first_value(entry, ("selected_viewpoints", "selected", "viewpoint_queue", "next_viewpoints"), [])
    )
    progress = _first_value(entry, ("progress", "task_progress", "completion"), None)
    output = _first_value(
        entry,
        ("output", "decision", "output_json", "qwen_output", "result"),
        None,
    )
    stats = _first_value(entry, ("sandbox_stats", "tool_stats"), None)

    images = _collect_images(
        entry.get("input_images"),
        entry.get("images"),
        entry.get("som_image"),
        entry.get("som_images"),
        entry.get("som_path"),
        entry.get("views_3d"),
        entry.get("view_3d"),
        entry.get("images_3d"),
        entry.get("sandbox_views"),
        entry.get("three_d_views"),
        entry.get("views"),
    )

    parts = ['<article class="round">']
    parts.append(
        '<header class="round-head"><span class="round-no">第 %s 轮</span>'
        '<span class="chip phase">%s</span>' % (html.escape(str(number)), html.escape(str(phase)))
    )
    if duration is not None:
        parts.append('<span class="chip">耗时 %s s</span>' % html.escape(str(duration)))
    parts.append("</header>")
    parts.append('<p class="round-task">%s</p>' % html.escape(str(task)))

    if reasoning is not None:
        parts.append(
            '<div class="section-label">Qwen 决策推理</div><div class="reasoning">%s</div>'
            % html.escape(str(reasoning))
        )
    if selected:
        chips = []
        for item in selected:
            if isinstance(item, dict):
                label = _first_value(
                    item,
                    ("label", "id", "viewpoint_id", "name"),
                    json.dumps(item, ensure_ascii=False, default=str),
                )
            else:
                label = item
            chips.append('<span class="chip ok">%s</span>' % html.escape(str(label)))
        parts.append(
            '<div class="section-label">选中视点队列</div><div class="chips">%s</div>'
            % "".join(chips)
        )
    if progress is not None:
        parts.append('<div class="section-label">任务进度</div>%s' % _render_value(progress))
    if stats is not None:
        parts.append('<div class="section-label">沙盒统计</div>%s' % _render_value(stats))
    parts.append('<div class="section-label">沙盒工具调用</div>%s' % _render_sandbox_calls(calls))
    if images:
        parts.append('<div class="section-label">关联影像</div>%s' % _render_images(images))
    if prompt is not None:
        prompt_text = prompt if isinstance(prompt, str) else json.dumps(prompt, ensure_ascii=False, indent=2, default=str)
        parts.append(
            '<details class="prompt"><summary>完整 Prompt</summary><pre>%s</pre></details>'
            % html.escape(prompt_text)
        )
    if output is not None:
        parts.append(
            '<details><summary>Qwen 结构化输出 JSON</summary><pre class="code">%s</pre></details>'
            % _render_json(output)
        )
    parts.append("</article>")
    return "".join(parts)


def export_trace_html(
    summary: Dict[str, Any],
    trace_entries: Sequence[Dict[str, Any]],
    output_html: Union[str, Path],
) -> Path:
    """导出明亮浅色主题、自包含的离线复盘 HTML。"""
    output_path = Path(output_html)
    summary = summary if isinstance(summary, dict) else {}
    entries = [e for e in (trace_entries or []) if isinstance(e, dict)]

    mission = _first_value(summary, ("mission", "current_task", "task"), "—")
    report = summary.get("mission_report") if isinstance(summary, dict) else None
    if report is None:
        for entry in entries:
            if entry.get("mission_report"):
                report = entry["mission_report"]
                break

    summary_rows = []
    for key, value in summary.items():
        if key == "mission_report":
            continue
        if key in ("rounds", "trace_entries", "history") and isinstance(value, (list, tuple)):
            continue
        summary_rows.append(
            "<tr><th>%s</th><td>%s</td></tr>"
            % (html.escape(str(key)), _render_value(value))
        )

    trace_cards = "".join(_render_trace_entry(entry, index) for index, entry in enumerate(entries))
    if not trace_cards:
        trace_cards = '<p class="empty">本次任务没有逐轮 trace 记录。</p>'

    document = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Callis Qwen VLM 离线复盘 · %(mission)s</title>
<style>
:root { --bg:#f6f8fa; --panel:#ffffff; --soft:#f8fafc; --line:#e2e8f0; --text:#0f172a; --text2:#334155; --muted:#64748b; --blue:#2563eb; --green:#059669; }
* { box-sizing: border-box; }
body { margin:0; padding:0 24px 56px; background:var(--bg); color:var(--text); font-family:"Inter","PingFang SC","Microsoft YaHei",system-ui,sans-serif; font-size:14px; line-height:1.6; }
header.top { padding:24px 0 16px; border-bottom:1px solid var(--line); margin-bottom:18px; }
header.top .eyebrow { color:var(--blue); font-size:12px; letter-spacing:.08em; font-weight:700; }
header.top h1 { margin:6px 0; font-size:21px; }
header.top .sub { color:var(--muted); font-size:13px; overflow-wrap:anywhere; }
.wrap { max-width:1260px; margin:0 auto; }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:18px 20px; margin-bottom:16px; }
.panel h2 { margin:0 0 12px; font-size:15px; }
.report { border:1px solid #a7f3d0; border-left:4px solid var(--green); background:#ecfdf5; border-radius:12px; padding:14px 16px; margin-bottom:16px; }
.report h2 { color:var(--green); margin:0 0 8px; font-size:14.5px; }
table.kv { width:100%%; border-collapse:collapse; }
table.kv th, table.kv td { text-align:left; vertical-align:top; padding:7px 9px; border-bottom:1px solid var(--line); font-size:13px; }
table.kv th { color:var(--muted); font-weight:500; width:28%%; }
table.kv td { overflow-wrap:anywhere; color:var(--text2); }
ul { margin:6px 0; padding-left:20px; }
.section-label { margin:12px 0 5px; color:var(--muted); font-size:11.5px; font-weight:700; }
.gallery { display:grid; grid-template-columns:repeat(auto-fill,minmax(220px,1fr)); gap:10px; }
.image-card { margin:0; border:1px solid var(--line); border-radius:10px; overflow:hidden; background:var(--soft); }
.image-card img { display:block; width:100%%; max-height:240px; object-fit:contain; background:#f1f5f9; }
.image-card figcaption { padding:7px 9px; color:var(--muted); font-size:11.5px; border-top:1px solid var(--line); }
.round { border:1px solid var(--line); border-radius:10px; background:var(--soft); padding:14px 16px; margin-bottom:12px; }
.round-head { display:flex; flex-wrap:wrap; align-items:center; gap:8px; }
.round-no { color:var(--blue); font-weight:700; font-size:13.5px; }
.chip { display:inline-flex; border:1px solid var(--line); border-radius:999px; padding:2px 10px; font-size:11.5px; color:var(--text2); background:var(--panel); }
.chip.phase { color:var(--blue); border-color:#bfdbfe; background:#eff6ff; }
.chip.ok { color:var(--green); border-color:#a7f3d0; background:#ecfdf5; }
.chips { display:flex; flex-wrap:wrap; gap:6px; }
.round-task { margin:8px 0 0; color:var(--text2); font-size:13px; }
.reasoning { color:var(--text); font-size:14.5px; line-height:1.7; overflow-wrap:anywhere; }
.calls { display:flex; flex-direction:column; gap:8px; }
.call { border-left:2px solid var(--line); padding:2px 0 2px 10px; }
.call-name { color:var(--text); font-weight:600; font-size:13px; }
details { margin-top:6px; }
details summary { cursor:pointer; color:var(--blue); font-size:12px; }
pre { margin:6px 0 0; padding:10px 12px; border:1px solid var(--line); border-radius:8px; background:var(--panel); color:var(--text2); white-space:pre-wrap; word-break:break-word; font-family:"JetBrains Mono","Cascadia Code",Consolas,monospace; font-size:11.5px; line-height:1.5; max-height:420px; overflow:auto; }
.empty { color:var(--muted); font-size:12.5px; padding:10px 12px; border:1px dashed var(--line); border-radius:8px; background:var(--panel); }
.muted { color:var(--muted); }
@media (max-width:900px){ body{padding:0 12px 40px;} }
</style>
</head>
<body>
<div class="wrap">
<header class="top">
  <div class="eyebrow">CALLIS · QWEN VLM 离线复盘</div>
  <h1>主动侦察决策记录</h1>
  <div class="sub">任务：%(mission)s</div>
</header>
%(report)s
<section class="panel">
  <h2>汇总指标</h2>
  %(summary)s
</section>
<section class="panel">
  <h2>逐轮 Qwen 决策输出</h2>
  %(trace)s
</section>
</div>
</body>
</html>
""" % {
        "mission": html.escape(str(mission)),
        "report": _render_report(report),
        "summary": (
            '<table class="kv"><tbody>%s</tbody></table>' % "".join(summary_rows)
            if summary_rows
            else '<p class="empty">没有汇总指标。</p>'
        ),
        "trace": trace_cards,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
    return output_path
