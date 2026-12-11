import os
import json
import base64
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from flask import Flask, request, render_template_string

app = Flask(__name__)
# Resolve artifacts relative to this file so the app also works when Vercel
# invokes the function from a different working directory.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

PLATFORM_COLORS = {
    "Gojek": "#00AA13",
    "Grab": "#2563EB",
}


def load_artifacts():
    meta_path = os.path.join(OUTPUT_DIR, "audit_summary.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            "Folder 'output/' belum ada. Jalankan 'python pipeline_etl.py' dulu."
        )
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    eval_data = {}
    eval_path = os.path.join(OUTPUT_DIR, "evaluasi_model.json")
    if os.path.exists(eval_path):
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_data = json.load(f)

    df = pd.read_parquet(os.path.join(OUTPUT_DIR, "clean_reviews.parquet"))
    recon = pd.read_csv(
        os.path.join(OUTPUT_DIR, "tabel_perbandingan_proposal_vs_aktual.csv")
    )
    return meta, eval_data, df, recon


def apply_chart_theme(fig, height=340, xaxis_title=None, yaxis_title=None):
    fig.update_layout(
        height=height,
        autosize=True,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Plus Jakarta Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            size=12,
            color="#334155",
        ),
        margin=dict(l=16, r=16, t=32, b=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title_text="",
            font=dict(size=12, color="#1E293B"),
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#0F172A",
            font=dict(color="#FFFFFF", size=12),
        ),
    )
    fig.update_xaxes(
        title_text=xaxis_title,
        showgrid=False,
        linecolor="#E2E8F0",
        tickfont=dict(color="#64748B", size=11),
        title_font=dict(color="#475569", size=12),
    )
    fig.update_yaxes(
        title_text=yaxis_title,
        showgrid=True,
        gridcolor="#F1F5F9",
        zeroline=False,
        tickfont=dict(color="#64748B", size=11),
        title_font=dict(color="#475569", size=12),
    )
    return fig


def build_confusion_matrix_json(eval_data):
    if not eval_data or "confusion_matrix" not in eval_data:
        return None
    labels = eval_data.get("labels", ["Negatif", "Netral", "Positif"])
    cm = eval_data["confusion_matrix"]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            text=[[f"{val:,}" for val in row] for row in cm],
            texttemplate="%{text}",
            textfont=dict(size=13, family="JetBrains Mono, monospace"),
            colorscale=[[0, "#F8FAFC"], [0.45, "#93C5FD"], [1, "#2563EB"]],
            showscale=False,
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z:,}<extra></extra>",
        )
    )
    fig.update_layout(
        height=310,
        autosize=True,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Plus Jakarta Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            size=12,
            color="#334155",
        ),
        margin=dict(l=20, r=20, t=20, b=40),
        xaxis=dict(title="Label Prediksi", side="bottom", tickfont=dict(color="#334155")),
        yaxis=dict(title="Label Aktual", autorange="reversed", tickfont=dict(color="#334155")),
    )
    return json.loads(fig.to_json())


def chart_json(fig):
    """Serialize figures as ordinary arrays for the browser Plotly bundle."""
    payload = json.loads(fig.to_json())

    def expand(value):
        if isinstance(value, dict):
            if set(value) >= {"dtype", "bdata"}:
                return np.frombuffer(
                    base64.b64decode(value["bdata"]),
                    dtype=np.dtype(value["dtype"]),
                ).tolist()
            return {key: expand(item) for key, item in value.items()}
        if isinstance(value, list):
            return [expand(item) for item in value]
        return value

    return expand(payload)


HTML = """
<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Gojek vs Grab — Dashboard Analisis Sentimen</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
  <style>
    :root {
      --bg: #F3F3F3;
      --surface: #FFFFFF;
      --surface-muted: #F8FAFC;
      --border: #E2E8F0;
      --border-strong: #CBD5E1;
      --text: #0F172A;
      --text-secondary: #475569;
      --text-muted: #64748B;
      --primary: #2563EB;
      --primary-hover: #1D4ED8;
      --gojek: #00AA13;
      --gojek-soft: #ECFDF5;
      --gojek-border: #A7F3D0;
      --grab: #2563EB;
      --grab-soft: #EFF6FF;
      --grab-border: #BFDBFE;
      --pos: #059669;
      --pos-soft: #ECFDF5;
      --neg: #E11D48;
      --neg-soft: #FFF1F2;
      --amber: #D97706;
      --amber-soft: #FFFBEB;
      --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
      --shadow-md: 0 4px 12px rgba(15, 23, 42, 0.05), 0 1px 3px rgba(15, 23, 42, 0.03);
      --radius: 14px;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      background: var(--bg);
      color: var(--text);
      -webkit-font-smoothing: antialiased;
      line-height: 1.5;
    }

    .mono, code { font-family: 'JetBrains Mono', ui-monospace, monospace; }
    .num { font-variant-numeric: tabular-nums; }

    /* Top Accent Strip */
    .top-strip {
      height: 4px;
      background: linear-gradient(90deg, #00AA13 0%, #0EA5E9 50%, #2563EB 100%);
    }

    /* Header */
    .masthead {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      position: sticky;
      top: 0;
      z-index: 30;
      box-shadow: var(--shadow-sm);
    }

    .masthead-inner {
      max-width: 1360px;
      margin: 0 auto;
      padding: 16px 24px 14px;
    }

    .masthead-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      flex-wrap: wrap;
      margin-bottom: 14px;
    }

    .brand-group {
      display: flex;
      align-items: center;
      gap: 14px;
    }

    .brand-mark {
      width: 40px;
      height: 40px;
      border-radius: 11px;
      background: #0F172A;
      color: #FFFFFF;
      display: grid;
      place-items: center;
      font-weight: 800;
      font-size: 0.9rem;
      letter-spacing: -0.03em;
      flex-shrink: 0;
    }

    .eyebrow {
      font-size: 0.72rem;
      font-weight: 600;
      color: var(--text-muted);
      letter-spacing: 0.03em;
    }

    .masthead h1 {
      margin: 1px 0 0;
      font-size: 1.25rem;
      font-weight: 800;
      letter-spacing: -0.02em;
      color: var(--text);
    }

    .meta-pills {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      align-items: center;
    }

    .meta-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 11px;
      border-radius: 999px;
      background: var(--surface-muted);
      border: 1px solid var(--border);
      font-size: 0.75rem;
      font-weight: 600;
      color: var(--text-secondary);
    }

    .dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      display: inline-block;
    }

    /* Segmented Pill Navigation */
    .tabs-track {
      display: inline-flex;
      gap: 4px;
      background: var(--bg);
      padding: 4px;
      border-radius: 11px;
      border: 1px solid var(--border);
      max-width: 100%;
      overflow-x: auto;
      scrollbar-width: none;
    }
    .tabs-track::-webkit-scrollbar { display: none; }

    .tab {
      background: transparent;
      border: none;
      border-radius: 8px;
      padding: 7px 14px;
      font-family: inherit;
      font-size: 0.82rem;
      font-weight: 600;
      color: var(--text-muted);
      cursor: pointer;
      white-space: nowrap;
      transition: all 0.15s ease;
    }

    .tab:hover {
      color: var(--text);
    }

    .tab.active {
      background: var(--surface);
      color: var(--text);
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
    }

    /* Main Container */
    .wrap {
      max-width: 1360px;
      margin: 0 auto;
      padding: 20px 24px 56px;
    }

    /* Filter Toolbar */
    .toolbar {
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      gap: 14px;
      flex-wrap: wrap;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 14px 18px;
      margin-bottom: 20px;
      box-shadow: var(--shadow-sm);
    }

    .filter-fields {
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      align-items: flex-end;
    }

    .field label {
      display: block;
      font-size: 0.7rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
      margin-bottom: 5px;
    }

    select, .search-input {
      appearance: none;
      background: var(--surface-muted);
      border: 1px solid var(--border-strong);
      border-radius: 9px;
      padding: 8px 34px 8px 12px;
      font-family: inherit;
      font-size: 0.84rem;
      font-weight: 600;
      color: var(--text);
      min-width: 155px;
      cursor: pointer;
      transition: border-color 0.15s ease, background 0.15s ease;
    }

    select {
      background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='%2364748B' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'%3E%3C/polyline%3E%3C/svg%3E");
      background-repeat: no-repeat;
      background-position: right 10px center;
    }

    .search-input {
      background-image: none;
      padding: 8px 12px;
      min-width: 240px;
      cursor: text;
      font-weight: 500;
    }

    select:focus, .search-input:focus {
      outline: none;
      border-color: var(--primary);
      background-color: var(--surface);
    }

    .btn-primary {
      background: var(--primary);
      color: #FFFFFF;
      border: none;
      border-radius: 9px;
      padding: 9px 18px;
      font-family: inherit;
      font-size: 0.84rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s ease, transform 0.1s ease;
    }
    .btn-primary:hover { background: var(--primary-hover); }
    .btn-primary:active { transform: translateY(1px); }

    .btn-reset {
      font-size: 0.8rem;
      font-weight: 600;
      color: var(--text-muted);
      text-decoration: none;
      padding: 9px 8px;
    }
    .btn-reset:hover { color: var(--text); }

    .scope-chip {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 7px 12px;
      border-radius: 9px;
      background: var(--surface-muted);
      border: 1px solid var(--border);
      font-size: 0.8rem;
      color: var(--text-secondary);
    }

    /* Panels */
    .panel { display: none; }
    .panel.active { display: block; animation: fadeIn 0.18s ease-out; }
    @keyframes fadeIn {
      from { opacity: 0; transform: translateY(4px); }
      to { opacity: 1; transform: translateY(0); }
    }

    /* KPI Grid */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 16px;
      margin-bottom: 18px;
    }
    @media (max-width: 1024px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    @media (max-width: 580px) { .kpi-grid { grid-template-columns: 1fr; } }

    .kpi {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 18px 20px;
      box-shadow: var(--shadow-sm);
      transition: box-shadow 0.15s ease;
    }
    .kpi:hover { box-shadow: var(--shadow-md); }

    .kpi-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }

    .kpi-label {
      font-size: 0.74rem;
      font-weight: 700;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }

    .kpi-icon {
      width: 28px;
      height: 28px;
      border-radius: 8px;
      display: grid;
      place-items: center;
      font-size: 0.85rem;
      font-weight: 700;
    }

    .kpi-value {
      font-size: 1.85rem;
      font-weight: 800;
      letter-spacing: -0.03em;
      color: var(--text);
      margin: 8px 0 8px;
      font-variant-numeric: tabular-nums;
      line-height: 1.15;
    }

    .kpi-sub {
      font-size: 0.78rem;
      color: var(--text-secondary);
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }

    .tag-gojek { color: var(--gojek); font-weight: 700; }
    .tag-grab { color: var(--grab); font-weight: 700; }

    /* Cards & Grids */
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px 22px;
      margin-bottom: 18px;
      box-shadow: var(--shadow-sm);
    }

    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 12px;
    }

    .card-title {
      margin: 0;
      font-size: 1.02rem;
      font-weight: 700;
      letter-spacing: -0.01em;
      color: var(--text);
    }

    .card-subtitle {
      margin: 3px 0 0;
      font-size: 0.81rem;
      color: var(--text-muted);
    }

    .two-col {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 18px;
    }
    @media (max-width: 920px) { .two-col { grid-template-columns: 1fr; } }

    .chart-box {
      width: 100%;
      min-height: 300px;
    }

    /* Callout */
    .callout {
      background: var(--surface-muted);
      border: 1px solid var(--border);
      border-left: 3px solid var(--primary);
      border-radius: 8px;
      padding: 11px 14px;
      margin-bottom: 14px;
      font-size: 0.82rem;
      color: var(--text-secondary);
    }

    /* Tables */
    .table-wrap { overflow-x: auto; }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.83rem;
    }

    th, td {
      padding: 11px 12px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      vertical-align: middle;
    }

    th {
      font-size: 0.72rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
      background: var(--surface-muted);
      white-space: nowrap;
    }

    tbody tr:hover { background: #F8FAFC; }
    tbody tr:last-child td { border-bottom: none; }

    .text-right { text-align: right; }

    /* Badges */
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.74rem;
      font-weight: 700;
      border: 1px solid transparent;
      white-space: nowrap;
    }

    .badge-gojek { background: var(--gojek-soft); color: var(--gojek); border-color: var(--gojek-border); }
    .badge-grab { background: var(--grab-soft); color: var(--grab); border-color: var(--grab-border); }
    .badge-neutral { background: var(--surface-muted); color: var(--text-secondary); border-color: var(--border); }

    .stars { font-size: 0.82rem; font-weight: 700; color: var(--amber); white-space: nowrap; }

    .bar-track {
      width: 84px;
      height: 7px;
      background: var(--bg);
      border-radius: 999px;
      display: inline-block;
      vertical-align: middle;
      margin-left: 8px;
      overflow: hidden;
      position: relative;
      direction: ltr;
      text-align: left;
    }

    .bar-fill { display: block !important; position: absolute; left: 0; top: 0; height: 100%; border-radius: 999px; min-width: 1px; }

    /* Audit Grid */
    .audit-list {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }
    @media (max-width: 820px) { .audit-list { grid-template-columns: 1fr; } }

    .audit-box {
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      background: var(--surface-muted);
    }

    .audit-row {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      padding: 7px 0;
      border-bottom: 1px dashed var(--border);
      font-size: 0.82rem;
    }
    .audit-row:last-child { border-bottom: none; }
    .audit-row span:first-child { color: var(--text-muted); }
    .audit-row strong { font-variant-numeric: tabular-nums; color: var(--text); }

    .hash-box {
      margin-top: 6px;
      padding: 9px 11px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 0.72rem;
      word-break: break-all;
      color: var(--text-secondary);
    }

    /* Dashboard shell */
    .app-layout { display: flex; min-height: calc(100vh - 4px); }
    .sidebar {
      width: 292px;
      flex: 0 0 292px;
      min-height: calc(100vh - 4px);
      position: sticky;
      top: 0;
      align-self: flex-start;
      background: #0B0F14;
      color: #CBD5E1;
      padding: 24px 14px;
      z-index: 40;
      transition: width .22s ease, flex-basis .22s ease, padding .22s ease;
    }
    .sidebar-brand { display:flex; align-items:center; gap:8px; padding: 4px 10px 30px; color:#fff; }
    .sidebar-logo-button { display:flex; align-items:center; gap:9px; min-width:0; flex:1; border:0; background:transparent; color:#fff; padding:0; cursor:pointer; text-align:left; }
    .sidebar-logo-button .brand-mark { width:42px; height:42px; border-radius:11px; background:#fff; color:#0B0F14; font-size:.75rem; flex:0 0 42px; }
    .sidebar-logo-button strong { font-size:.95rem; letter-spacing:.03em; white-space:nowrap; }
    .sidebar-logo-mini { display:none; font-size:1.45rem; line-height:1; letter-spacing:.08em; }
    .sidebar-info { padding: 0 10px 24px; }
    .sidebar-info .eyebrow { color:#94A3B8; line-height:1.45; }
    .sidebar-info h1 { margin:6px 0 14px; color:#fff; font-size:1.12rem; line-height:1.3; letter-spacing:-.02em; }
    .sidebar-info .meta-pills { display:flex; flex-direction:column; align-items:stretch; gap:6px; }
    .sidebar-info .meta-pill { background:#17202B; border-color:#263241; color:#CBD5E1; justify-content:flex-start; font-size:.7rem; }
    .sidebar-kicker { padding:0 10px 12px; color:#64748B; font-size:.65rem; font-weight:700; text-transform:uppercase; letter-spacing:.12em; }
    .sidebar .tabs-track { display:flex; flex-direction:column; gap:6px; width:100%; padding:0; background:transparent; border:0; overflow:visible; }
    .sidebar .tab { width:100%; display:flex; align-items:center; gap:11px; text-align:left; padding:11px 12px; color:#94A3B8; border-radius:10px; font-size:.79rem; }
    .sidebar .tab:hover { color:#fff; background:#17202B; }
    .sidebar .tab.active { color:#0F172A; background:#fff; box-shadow:none; }
    .nav-icon { width:20px; text-align:center; font-size:1rem; opacity:.9; }
    .page-content { min-width:0; flex:1; }
    .sidebar-toggle { display:inline-grid; place-items:center; border:1px solid var(--border); background:var(--surface); border-radius:9px; padding:8px 10px; cursor:pointer; font-size:1rem; }
    .sidebar-collapse { border:1px solid rgba(16,185,129,.6); background:#064E3B; color:#A7F3D0; border-radius:8px; width:30px; height:30px; cursor:pointer; font-size:1.1rem; }
    .sidebar-collapse:hover { background:#047857; color:#fff; }
    body.sidebar-collapsed .sidebar { width:76px; flex-basis:76px; padding-left:10px; padding-right:10px; }
    body.sidebar-collapsed .sidebar-brand { justify-content:center; padding-left:0; padding-right:0; }
    body.sidebar-collapsed .sidebar-logo-button { flex:0 0 42px; justify-content:center; }
    body.sidebar-collapsed .sidebar-logo-button .brand-mark, body.sidebar-collapsed .sidebar-logo-button strong { display:none; }
    body.sidebar-collapsed .sidebar-logo-mini { display:inline; }
    body.sidebar-collapsed .sidebar-kicker, body.sidebar-collapsed .sidebar .tab { font-size:0; }
    body.sidebar-collapsed .sidebar-info { display:none; }
    body.sidebar-collapsed .sidebar .tab { justify-content:center; padding-left:0; padding-right:0; }
    body.sidebar-collapsed .sidebar .nav-icon { font-size:1rem; }
    body.sidebar-collapsed .sidebar-collapse { margin-left:0; }
    .masthead-top { align-items:flex-start; }
    .masthead .brand-group { align-items:flex-start; }
    .masthead .meta-pills { margin-top:12px; }
    @media (max-width: 860px) {
      .sidebar { position:fixed; left:0; top:4px; height:calc(100vh - 4px); transform:translateX(-105%); transition:transform .2s ease; box-shadow:12px 0 30px rgba(15,23,42,.18); }
      body.sidebar-open .sidebar { transform:translateX(0); }
      .masthead-top { justify-content:flex-start; }
      .brand-group { flex:1; }
      .masthead-inner, .wrap { padding-left:18px; padding-right:18px; }
    }
  </style>
</head>
<body>
<div class="top-strip"></div>

<div class="app-layout">
<aside class="sidebar" aria-label="Navigasi dashboard">
  <div class="sidebar-brand">
    <button type="button" class="sidebar-logo-button" onclick="toggleSidebar()" aria-label="Buka atau ciutkan sidebar">
      <div class="brand-mark">G&amp;G</div>
      <strong>GOJEK × GRAB</strong>
      <span class="sidebar-logo-mini">···</span>
    </button>
    <button type="button" class="sidebar-collapse" onclick="toggleSidebar()" aria-label="Ciutkan sidebar">‹</button>
  </div>
  <div class="sidebar-info">
    <div class="eyebrow">Universitas Sriwijaya &bull; Big Data &amp; NLP Analytics</div>
    <h1>Analisis Sentimen &amp; Pola Ulasan Gojek vs Grab</h1>
    <div class="meta-pills">
      <span class="meta-pill"><span class="dot" style="background:#10B981"></span>{{ meta.processing_engine }}</span>
      <span class="meta-pill num">{{ "{:,}".format(meta.total_clean_rows) }} Ulasan</span>
      <span class="meta-pill">{{ meta.processed_at }}</span>
    </div>
  </div>
  <div class="sidebar-kicker">Analytics workspace</div>
  <nav class="tabs-track" role="tablist">
    <button type="button" class="tab {% if active_tab=='ringkasan' %}active{% endif %}" onclick="openTab(event,'ringkasan')"><span class="nav-icon">▦</span>Ringkasan</button>
    <button type="button" class="tab {% if active_tab=='rating' %}active{% endif %}" onclick="openTab(event,'rating')"><span class="nav-icon">★</span>Distribusi Rating</button>
    <button type="button" class="tab {% if active_tab=='tren' %}active{% endif %}" onclick="openTab(event,'tren')"><span class="nav-icon">↗</span>Tren Bulanan</button>
    <button type="button" class="tab {% if active_tab=='sentimen' %}active{% endif %}" onclick="openTab(event,'sentimen')"><span class="nav-icon">●</span>Sentimen &amp; Model</button>
    <button type="button" class="tab {% if active_tab=='kategori' %}active{% endif %}" onclick="openTab(event,'kategori')"><span class="nav-icon">◈</span>Kategori &amp; Sampel</button>
    <button type="button" class="tab {% if active_tab=='kualitas' %}active{% endif %}" onclick="openTab(event,'kualitas')"><span class="nav-icon">✓</span>Kualitas Data</button>
  </nav>
</aside>

<main class="wrap">
  <form class="toolbar" method="get" id="filterForm">
    <input type="hidden" name="tab" id="tabInput" value="{{ active_tab }}">
    <div class="filter-fields">
      <div class="field">
        <label for="platform">Platform</label>
        <select id="platform" name="platform">
          <option value="ALL" {% if selected_platform=="ALL" %}selected{% endif %}>Semua Platform</option>
          <option value="Gojek" {% if selected_platform=="Gojek" %}selected{% endif %}>Gojek</option>
          <option value="Grab" {% if selected_platform=="Grab" %}selected{% endif %}>Grab</option>
        </select>
      </div>
      <div class="field">
        <label for="start">Dari Bulan</label>
        <select id="start" name="start">
          {% for m in months %}<option value="{{ m }}" {% if m==start %}selected{% endif %}>{{ m }}</option>{% endfor %}
        </select>
      </div>
      <div class="field">
        <label for="end">Sampai Bulan</label>
        <select id="end" name="end">
          {% for m in months %}<option value="{{ m }}" {% if m==end %}selected{% endif %}>{{ m }}</option>{% endfor %}
        </select>
      </div>
      <button type="submit" class="btn-primary">Terapkan Filter</button>
      {% if selected_platform != "ALL" or start != months[0] or end != months[-1] %}
        <a href="/?tab={{ active_tab }}" class="btn-reset">Reset</a>
      {% endif %}
    </div>
    <div class="scope-chip">
      <span>Cakupan:</span>
      <strong>{{ selected_platform if selected_platform != "ALL" else "Gojek & Grab" }}</strong>
      <span>&middot;</span>
      <span class="num">{{ start }} s.d. {{ end }}</span>
      <span>&middot;</span>
      <strong class="num">{{ "{:,}".format(kpi.total) }} ulasan</strong>
    </div>
  </form>

  <!-- TAB 1: RINGKASAN -->
  <section id="ringkasan" class="panel {% if active_tab=='ringkasan' %}active{% endif %}">
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-top">
          <span class="kpi-label">Total Ulasan Valid</span>
          <span class="kpi-icon" style="background:var(--grab-soft);color:var(--grab)">#</span>
        </div>
        <div class="kpi-value">{{ "{:,}".format(kpi.total) }}</div>
        <div class="kpi-sub">
          <span class="tag-gojek num">Gojek {{ "{:,}".format(kpi.go_count) }}</span>
          <span class="tag-grab num">Grab {{ "{:,}".format(kpi.gr_count) }}</span>
        </div>
      </div>
      <div class="kpi">
        <div class="kpi-top">
          <span class="kpi-label">Rata-rata Rating</span>
          <span class="kpi-icon" style="background:var(--amber-soft);color:var(--amber)">&#9733;</span>
        </div>
        <div class="kpi-value">{{ kpi.avg }} <span style="font-size:1rem;font-weight:600;color:var(--text-muted)">/ 5.00</span></div>
        <div class="kpi-sub">
          <span class="tag-gojek num">Gojek {{ kpi.go }}</span>
          <span class="tag-grab num">Grab {{ kpi.gr }}</span>
        </div>
      </div>
      <div class="kpi">
        <div class="kpi-top">
          <span class="kpi-label">Proporsi Positif</span>
          <span class="kpi-icon" style="background:var(--pos-soft);color:var(--pos)">+</span>
        </div>
        <div class="kpi-value" style="color:var(--pos)">{{ kpi.pos }}%</div>
        <div class="kpi-sub">Rating 4 &amp; 5 (<span class="num">{{ "{:,}".format(kpi.pos_count) }}</span> ulasan)</div>
      </div>
      <div class="kpi">
        <div class="kpi-top">
          <span class="kpi-label">Proporsi Negatif</span>
          <span class="kpi-icon" style="background:var(--neg-soft);color:var(--neg)">&minus;</span>
        </div>
        <div class="kpi-value" style="color:var(--neg)">{{ kpi.neg }}%</div>
        <div class="kpi-sub">Rating 1 &amp; 2 (<span class="num">{{ "{:,}".format(kpi.neg_count) }}</span> ulasan)</div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Tren Volume Ulasan Bulanan</h2>
          <p class="card-subtitle">Perbandingan jumlah ulasan masuk per bulan antara Gojek dan Grab</p>
        </div>
      </div>
      <div id="chart-summary-trend" class="chart-box"></div>
    </div>

    <div class="two-col">
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Distribusi Rating 1–5</h2>
            <p class="card-subtitle">Sebaran skor bintang pada periode aktif</p>
          </div>
        </div>
        <div id="chart-summary-rating" class="chart-box"></div>
      </div>
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Top Kategori Topik Ulasan</h2>
            <p class="card-subtitle">Klasifikasi multi-label ({{ "{:,}".format(kpi.text_count) }} teks valid)</p>
          </div>
        </div>
        <div id="chart-summary-category" class="chart-box"></div>
      </div>
    </div>
  </section>

  <!-- TAB 2: DISTRIBUSI RATING -->
  <section id="rating" class="panel {% if active_tab=='rating' %}active{% endif %}">
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-top"><span class="kpi-label">Rata-rata Gojek</span><span class="badge badge-gojek">Gojek</span></div>
        <div class="kpi-value" style="color:var(--gojek)">{{ kpi.go }}</div>
        <div class="kpi-sub">Dari {{ "{:,}".format(kpi.go_count) }} ulasan</div>
      </div>
      <div class="kpi">
        <div class="kpi-top"><span class="kpi-label">Rata-rata Grab</span><span class="badge badge-grab">Grab</span></div>
        <div class="kpi-value" style="color:var(--grab)">{{ kpi.gr }}</div>
        <div class="kpi-sub">Dari {{ "{:,}".format(kpi.gr_count) }} ulasan</div>
      </div>
      <div class="kpi">
        <div class="kpi-top"><span class="kpi-label">Dominasi Bintang 5</span><span class="kpi-icon" style="background:var(--pos-soft);color:var(--pos)">5&#9733;</span></div>
        <div class="kpi-value">{{ rating_meta.star5_pct }}%</div>
        <div class="kpi-sub"><span class="num">{{ "{:,}".format(rating_meta.star5_count) }}</span> ulasan bintang 5</div>
      </div>
      <div class="kpi">
        <div class="kpi-top"><span class="kpi-label">Proporsi Bintang 1</span><span class="kpi-icon" style="background:var(--neg-soft);color:var(--neg)">1&#9733;</span></div>
        <div class="kpi-value">{{ rating_meta.star1_pct }}%</div>
        <div class="kpi-sub"><span class="num">{{ "{:,}".format(rating_meta.star1_count) }}</span> ulasan bintang 1</div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Perbandingan Distribusi Rating 1–5</h2>
          <p class="card-subtitle">Jumlah ulasan per skor bintang antara Gojek dan Grab</p>
        </div>
      </div>
      <div id="chart-rating-main" class="chart-box" style="min-height:360px"></div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Rincian Persentase per Skor Bintang</h2>
          <p class="card-subtitle">Komposisi distribusi rating masing-masing platform pada periode aktif</p>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Skor Rating</th>
              <th class="text-right">Gojek (Jumlah)</th>
              <th class="text-right">Gojek (%)</th>
              <th class="text-right">Grab (Jumlah)</th>
              <th class="text-right">Grab (%)</th>
              <th class="text-right">Total Gabungan</th>
            </tr>
          </thead>
          <tbody>
            {% for row in rating_table %}
            <tr>
              <td class="stars num">{{ row.rating }} &#9733;</td>
              <td class="text-right num">{{ "{:,}".format(row.gojek_n) }}</td>
              <td class="text-right num">
                {{ row.gojek_pct }}%
                <span class="bar-track"><span class="bar-fill" style="display:inline-block;width:{{ row.gojek_pct }}%;background:var(--gojek)"></span></span>
              </td>
              <td class="text-right num">{{ "{:,}".format(row.grab_n) }}</td>
              <td class="text-right num">
                {{ row.grab_pct }}%
                <span class="bar-track"><span class="bar-fill" style="display:inline-block;width:{{ row.grab_pct }}%;background:var(--grab)"></span></span>
              </td>
              <td class="text-right num"><strong>{{ "{:,}".format(row.total_n) }}</strong></td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 3: TREN BULANAN -->
  <section id="tren" class="panel {% if active_tab=='tren' %}active{% endif %}">
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-top"><span class="kpi-label">Bulan Puncak Volume</span></div>
        <div class="kpi-value" style="font-size:1.55rem">{{ trend_meta.peak_month }}</div>
        <div class="kpi-sub"><span class="num">{{ "{:,}".format(trend_meta.peak_count) }}</span> ulasan masuk</div>
      </div>
      <div class="kpi">
        <div class="kpi-top"><span class="kpi-label">Rata-rata / Bulan</span></div>
        <div class="kpi-value">{{ "{:,}".format(trend_meta.avg_monthly) }}</div>
        <div class="kpi-sub">Dari <span class="num">{{ trend_meta.num_months }}</span> bulan aktif</div>
      </div>
      <div class="kpi">
        <div class="kpi-top"><span class="kpi-label">Bulan Rating Tertinggi</span></div>
        <div class="kpi-value" style="font-size:1.55rem;color:var(--pos)">{{ trend_meta.best_rating_month }}</div>
        <div class="kpi-sub">Rata-rata <strong class="num">{{ trend_meta.best_rating_val }}</strong> / 5.00</div>
      </div>
      <div class="kpi">
        <div class="kpi-top"><span class="kpi-label">Bulan Rating Terendah</span></div>
        <div class="kpi-value" style="font-size:1.55rem;color:var(--neg)">{{ trend_meta.worst_rating_month }}</div>
        <div class="kpi-sub">Rata-rata <strong class="num">{{ trend_meta.worst_rating_val }}</strong> / 5.00</div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Tren Volume Ulasan Bulanan</h2>
          <p class="card-subtitle">Dinamika jumlah ulasan masuk dari {{ start }} hingga {{ end }}</p>
        </div>
      </div>
      <div id="chart-trend-volume" class="chart-box" style="min-height:360px"></div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Tren Rata-rata Rating Bulanan</h2>
          <p class="card-subtitle">Pergerakan kepuasan pengguna (skor 1–5) per bulan untuk Gojek vs Grab</p>
        </div>
      </div>
      <div id="chart-trend-rating" class="chart-box" style="min-height:320px"></div>
    </div>
  </section>

  <!-- TAB 4: SENTIMEN & MODEL -->
  <section id="sentimen" class="panel {% if active_tab=='sentimen' %}active{% endif %}">
    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Indikator Sentimen Berbasis Rating</h2>
          <p class="card-subtitle">Proksi sentimen dari skor bintang (1–2 Negatif, 3 Netral, 4–5 Positif)</p>
        </div>
      </div>
      <div class="callout">
        <strong>Catatan Metodologis:</strong> Label sentimen pada grafik ini menggunakan proksi rating (bukan anotasi manual). Untuk validasi manusia, tersedia 300 sampel terstratifikasi di <code>output/sample_300_anotasi.csv</code>.
      </div>
      <div id="chart-sentiment" class="chart-box" style="min-height:340px"></div>
    </div>

    {% if eval_data %}
    <div class="two-col">
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Evaluasi Baseline Model</h2>
            <p class="card-subtitle">{{ eval_data.model }}</p>
          </div>
          <span class="badge badge-grab num">Akurasi {{ (eval_data.accuracy*100)|round(2) }}%</span>
        </div>
        <div class="callout" style="margin-bottom:12px">
          Uji pada <strong class="num">{{ "{:,}".format(eval_data.test_size) }}</strong> data uji (20%) dari <strong class="num">{{ "{:,}".format(eval_data.deduplicated_text_rows_used) }}</strong> teks unik terdeduplikasi.
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Kelas</th>
                <th class="text-right">Precision</th>
                <th class="text-right">Recall</th>
                <th class="text-right">F1-Score</th>
                <th class="text-right">Support</th>
              </tr>
            </thead>
            <tbody>
              {% for lbl in eval_data.labels %}
              {% set f1_pct = (eval_data.classification_report[lbl]['f1-score']*100)|round(2) %}
              <tr>
                <td><strong>{{ lbl }}</strong></td>
                <td class="text-right num">{{ (eval_data.classification_report[lbl].precision*100)|round(2) }}%</td>
                <td class="text-right num">{{ (eval_data.classification_report[lbl].recall*100)|round(2) }}%</td>
                <td class="text-right num">
                  {{ f1_pct }}%
                  <span class="bar-track"><span class="bar-fill" style="width:{{ f1_pct }}%;background:var(--grab)"></span></span>
                </td>
                <td class="text-right num">{{ "{:,}".format(eval_data.classification_report[lbl].support|int) }}</td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Confusion Matrix</h2>
            <p class="card-subtitle">Distribusi prediksi model terhadap label aktual pada test set</p>
          </div>
        </div>
        <div id="chart-cm" class="chart-box" style="min-height:310px"></div>
      </div>
    </div>
    {% endif %}
  </section>

  <!-- TAB 5: KATEGORI & SAMPEL -->
  <section id="kategori" class="panel {% if active_tab=='kategori' %}active{% endif %}">
    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Kategori Masalah Multi-Label</h2>
          <p class="card-subtitle">Frekuensi kemunculan topik pada ulasan dengan teks valid</p>
        </div>
      </div>
      <div id="chart-category-main" class="chart-box" style="min-height:400px"></div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Contoh Ulasan Teranonimkan</h2>
          <p class="card-subtitle">25 sampel ulasan pertama pada periode &amp; filter aktif</p>
        </div>
        <input type="text" id="sampleSearch" class="search-input" placeholder="Cari kata di sampel ulasan..." oninput="filterSamples()">
      </div>
      <div class="table-wrap">
        <table id="sampleTable">
          <thead>
            <tr>
              <th>Platform</th>
              <th>Tanggal</th>
              <th>Rating</th>
              <th>Kategori</th>
              <th>Teks Ulasan</th>
            </tr>
          </thead>
          <tbody>
            {% for r in samples %}
            <tr>
              <td>
                <span class="badge {% if r.platform=='Gojek' %}badge-gojek{% else %}badge-grab{% endif %}">
                  {{ r.platform }}
                </span>
              </td>
              <td class="num" style="white-space:nowrap;color:var(--text-muted)">{{ r.review_date }}</td>
              <td class="stars num">{{ r.rating }} &#9733;</td>
              <td><span class="badge badge-neutral">{{ r.categories_str }}</span></td>
              <td style="max-width:480px">{{ r.review }}</td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 6: KUALITAS DATA -->
  <section id="kualitas" class="panel {% if active_tab=='kualitas' %}active{% endif %}">
    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Rekonsiliasi Proposal vs Data Aktual</h2>
          <p class="card-subtitle">Perbandingan angka rancangan proposal terhadap hasil audit dataset mentah</p>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Indikator</th>
              <th>Gojek Proposal</th>
              <th>Gojek Aktual</th>
              <th>Grab Proposal</th>
              <th>Grab Aktual</th>
              <th>Keterangan</th>
            </tr>
          </thead>
          <tbody>
            {% for r in recon %}
            <tr>
              <td><strong>{{ r.Indikator }}</strong></td>
              <td class="num">{{ r.Gojek_Proposal }}</td>
              <td class="num"><strong>{{ r.Gojek_Aktual }}</strong></td>
              <td class="num">{{ r.Grab_Proposal }}</td>
              <td class="num"><strong>{{ r.Grab_Aktual }}</strong></td>
              <td style="color:var(--text-secondary)">{{ r.Keterangan_Perubahan }}</td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Log Audit &amp; Integritas Pipeline</h2>
          <p class="card-subtitle">Ringkasan pemrosesan ETL dan checksum SHA-256 dataset sumber</p>
        </div>
      </div>
      <div class="audit-list">
        <div class="audit-box">
          <strong style="font-size:0.86rem">Ringkasan Pemrosesan</strong>
          <div class="audit-row"><span>Engine Pemrosesan</span><strong>{{ meta.processing_engine }}</strong></div>
          <div class="audit-row"><span>Total Baris Mentah</span><strong>{{ "{:,}".format(meta.total_raw_rows) }}</strong></div>
          <div class="audit-row"><span>Baris Tidak Valid Dibuang</span><strong>{{ "{:,}".format(meta.invalid_rows_dropped) }}</strong></div>
          <div class="audit-row"><span>Baris Bersih Tersimpan</span><strong>{{ "{:,}".format(meta.total_clean_rows) }}</strong></div>
          <div class="audit-row"><span>Teks Valid untuk NLP</span><strong>{{ "{:,}".format(meta.valid_nlp_text_rows) }}</strong></div>
          <div class="audit-row"><span>Ulasan Tanpa Teks Valid</span><strong>{{ "{:,}".format(meta.empty_text_rows_retained_for_rating) }}</strong></div>
        </div>
        <div class="audit-box">
          <strong style="font-size:0.86rem">Integritas Berkas Sumber (SHA-256)</strong>
          <div style="margin-top:8px;font-size:0.78rem;font-weight:700;color:var(--gojek)">Gojek &middot; {{ meta.audit_gojek.file_name }}</div>
          <div class="hash-box mono">{{ meta.audit_gojek.sha256 }}</div>
          <div style="margin-top:12px;font-size:0.78rem;font-weight:700;color:var(--grab)">Grab &middot; {{ meta.audit_grab.file_name }}</div>
          <div class="hash-box mono">{{ meta.audit_grab.sha256 }}</div>
        </div>
      </div>
    </div>
  </section>
</main>
</div>

<script>
const CHART_SPECS = {{ chart_specs_json|safe }};
const TAB_CHARTS = {
  ringkasan: ['chart-summary-trend', 'chart-summary-rating', 'chart-summary-category'],
  rating: ['chart-rating-main'],
  tren: ['chart-trend-volume', 'chart-trend-rating'],
  sentimen: ['chart-sentiment', 'chart-cm'],
  kategori: ['chart-category-main'],
  kualitas: []
};
const renderedCharts = {};

function renderTabCharts(tabId) {
  const ids = TAB_CHARTS[tabId] || [];
  ids.forEach(function(domId) {
    const el = document.getElementById(domId);
    const spec = CHART_SPECS[domId];
    if (!el || !spec || !window.Plotly) return;
    if (!renderedCharts[domId]) {
      Plotly.newPlot(el, spec.data, spec.layout, { displayModeBar: false, responsive: true });
      renderedCharts[domId] = true;
    } else {
      Plotly.Plots.resize(el);
    }
  });
}

function openTab(evt, id) {
  document.querySelectorAll('.panel').forEach(function(el) { el.classList.remove('active'); });
  document.querySelectorAll('.tab').forEach(function(el) { el.classList.remove('active'); });
  document.getElementById(id).classList.add('active');
  evt.currentTarget.classList.add('active');
  document.getElementById('tabInput').value = id;
  requestAnimationFrame(function() { renderTabCharts(id); });
}

function toggleSidebar() {
  if (window.matchMedia('(max-width: 860px)').matches) {
    document.body.classList.toggle('sidebar-open');
  } else {
    document.body.classList.toggle('sidebar-collapsed');
  }
}

function filterSamples() {
  const q = document.getElementById('sampleSearch').value.toLowerCase();
  const rows = document.querySelectorAll('#sampleTable tbody tr');
  rows.forEach(function(tr) {
    tr.style.display = tr.textContent.toLowerCase().includes(q) ? '' : 'none';
  });
}

document.addEventListener('DOMContentLoaded', function() {
  renderTabCharts('{{ active_tab }}');
});
</script>
</body>
</html>
"""


@app.route("/")
def index():
    meta, eval_data, df, recon = load_artifacts()
    months = sorted(df["review_month"].unique())
    selected_platform = request.args.get("platform", "ALL")
    active_tab = request.args.get("tab", "ringkasan")
    valid_tabs = {"ringkasan", "rating", "tren", "sentimen", "kategori", "kualitas"}
    if active_tab not in valid_tabs:
        active_tab = "ringkasan"

    start = request.args.get("start", months[0])
    end = request.args.get("end", months[-1])
    if start not in months:
        start = months[0]
    if end not in months:
        end = months[-1]
    if start > end:
        start, end = end, start

    f = df[(df["review_month"] >= start) & (df["review_month"] <= end)].copy()
    if selected_platform != "ALL":
        f = f[f["platform"] == selected_platform]

    total = len(f)
    go_df = f[f["platform"] == "Gojek"]
    gr_df = f[f["platform"] == "Grab"]
    avg = f"{f['rating'].mean():.2f}" if total else "0.00"
    go = f"{go_df['rating'].mean():.2f}" if len(go_df) else "-"
    gr = f"{gr_df['rating'].mean():.2f}" if len(gr_df) else "-"

    pos_count = int((f["sentiment_rating"] == "Positif").sum())
    neg_count = int((f["sentiment_rating"] == "Negatif").sum())
    pos = round(pos_count / total * 100, 1) if total else 0
    neg = round(neg_count / total * 100, 1) if total else 0

    text_only = f[f["has_valid_text"]].copy()
    kpi = {
        "total": total,
        "go_count": len(go_df),
        "gr_count": len(gr_df),
        "avg": avg,
        "go": go,
        "gr": gr,
        "pos": pos,
        "neg": neg,
        "pos_count": pos_count,
        "neg_count": neg_count,
        "text_count": len(text_only),
    }

    # Rating meta & table
    star5_count = int((f["rating"] == 5).sum())
    star1_count = int((f["rating"] == 1).sum())
    rating_meta = {
        "star5_count": star5_count,
        "star5_pct": round(star5_count / total * 100, 1) if total else 0,
        "star1_count": star1_count,
        "star1_pct": round(star1_count / total * 100, 1) if total else 0,
    }
    rating_table = []
    go_total = max(len(go_df), 1)
    gr_total = max(len(gr_df), 1)
    for r_score in [5, 4, 3, 2, 1]:
        gn = int((go_df["rating"] == r_score).sum())
        rn = int((gr_df["rating"] == r_score).sum())
        rating_table.append({
            "rating": r_score,
            "gojek_n": gn,
            "gojek_pct": round(gn / go_total * 100, 1) if len(go_df) else 0,
            "grab_n": rn,
            "grab_pct": round(rn / gr_total * 100, 1) if len(gr_df) else 0,
            "total_n": gn + rn,
        })

    # Monthly trend data & meta
    trend_df = f.groupby(["review_month", "platform"], as_index=False).agg(
        jumlah_ulasan=("rating", "count"),
        rata_rating=("rating", "mean"),
    )
    trend_df["rata_rating"] = trend_df["rata_rating"].round(2)

    monthly_totals = f.groupby("review_month").agg(
        total=("rating", "count"),
        avg_r=("rating", "mean"),
    )
    if len(monthly_totals):
        peak_m = str(monthly_totals["total"].idxmax())
        peak_c = int(monthly_totals["total"].max())
        avg_m = int(round(monthly_totals["total"].mean()))
        best_rm = str(monthly_totals["avg_r"].idxmax())
        best_rv = f"{monthly_totals['avg_r'].max():.2f}"
        worst_rm = str(monthly_totals["avg_r"].idxmin())
        worst_rv = f"{monthly_totals['avg_r'].min():.2f}"
        num_m = int(len(monthly_totals))
    else:
        peak_m, peak_c, avg_m, best_rm, best_rv, worst_rm, worst_rv, num_m = (
            "-", 0, 0, "-", "0.00", "-", "0.00", 0
        )
    trend_meta = {
        "peak_month": peak_m,
        "peak_count": peak_c,
        "avg_monthly": avg_m,
        "num_months": num_m,
        "best_rating_month": best_rm,
        "best_rating_val": best_rv,
        "worst_rating_month": worst_rm,
        "worst_rating_val": worst_rv,
    }

    # Build Plotly figures as JSON specs
    fig_trend_vol = px.line(
        trend_df, x="review_month", y="jumlah_ulasan", color="platform",
        markers=True, color_discrete_map=PLATFORM_COLORS,
    )
    fig_trend_vol.update_traces(line=dict(width=2.5), marker=dict(size=6))
    fig_trend_vol.update_layout(hovermode="x unified")
    apply_chart_theme(fig_trend_vol, height=340, xaxis_title="Bulan", yaxis_title="Jumlah Ulasan")

    fig_trend_rating = px.line(
        trend_df, x="review_month", y="rata_rating", color="platform",
        markers=True, color_discrete_map=PLATFORM_COLORS,
    )
    fig_trend_rating.update_traces(line=dict(width=2.5), marker=dict(size=6))
    fig_trend_rating.update_layout(hovermode="x unified")
    apply_chart_theme(fig_trend_rating, height=310, xaxis_title="Bulan", yaxis_title="Rata-rata Rating (1–5)")
    fig_trend_rating.update_yaxes(range=[1, 5.1])

    rating_df = f.groupby(["rating", "platform"], as_index=False).agg(jumlah=("rating", "count"))
    fig_rating = px.bar(
        rating_df, x="rating", y="jumlah", color="platform",
        barmode="group", color_discrete_map=PLATFORM_COLORS,
    )
    apply_chart_theme(fig_rating, height=350, xaxis_title="Skor Rating (1–5)", yaxis_title="Jumlah Ulasan")

    fig_rating_compact = px.bar(
        rating_df, x="rating", y="jumlah", color="platform",
        barmode="group", color_discrete_map=PLATFORM_COLORS,
    )
    apply_chart_theme(fig_rating_compact, height=300, xaxis_title="Skor Rating", yaxis_title="Jumlah")

    sent_df = f.groupby(["sentiment_rating", "platform"], as_index=False).agg(jumlah=("rating", "count"))
    fig_sent = px.bar(
        sent_df, x="sentiment_rating", y="jumlah", color="platform",
        barmode="group",
        category_orders={"sentiment_rating": ["Negatif", "Netral", "Positif"]},
        color_discrete_map=PLATFORM_COLORS,
    )
    apply_chart_theme(fig_sent, height=340, xaxis_title="Indikator Sentimen", yaxis_title="Jumlah Ulasan")

    if len(text_only):
        cat = text_only.assign(cat=text_only["categories_str"].str.split(r" \| ")).explode("cat")
        cat_df = (
            cat.groupby(["cat", "platform"], as_index=False)
            .agg(jumlah=("cat", "count"))
            .sort_values("jumlah", ascending=True)
        )
    else:
        cat_df = pd.DataFrame(columns=["cat", "platform", "jumlah"])

    fig_cat = px.bar(
        cat_df, x="jumlah", y="cat", color="platform",
        orientation="h", barmode="group", color_discrete_map=PLATFORM_COLORS,
    )
    apply_chart_theme(fig_cat, height=400, xaxis_title="Jumlah Penyebutan", yaxis_title="")

    fig_cat_compact = px.bar(
        cat_df, x="jumlah", y="cat", color="platform",
        orientation="h", barmode="group", color_discrete_map=PLATFORM_COLORS,
    )
    apply_chart_theme(fig_cat_compact, height=300, xaxis_title="Jumlah", yaxis_title="")

    chart_specs = {
        "chart-summary-trend": chart_json(fig_trend_vol),
        "chart-summary-rating": chart_json(fig_rating_compact),
        "chart-summary-category": chart_json(fig_cat_compact),
        "chart-rating-main": chart_json(fig_rating),
        "chart-trend-volume": chart_json(fig_trend_vol),
        "chart-trend-rating": chart_json(fig_trend_rating),
        "chart-sentiment": chart_json(fig_sent),
        "chart-category-main": chart_json(fig_cat),
    }
    cm_json = build_confusion_matrix_json(eval_data)
    if cm_json:
        chart_specs["chart-cm"] = cm_json

    samples = text_only.head(25)[
        ["platform", "review_date", "rating", "categories_str", "review"]
    ].copy()
    samples["review_date"] = samples["review_date"].astype(str).str.slice(0, 10)

    return render_template_string(
        HTML,
        meta=meta,
        eval_data=eval_data,
        kpi=kpi,
        rating_meta=rating_meta,
        rating_table=rating_table,
        trend_meta=trend_meta,
        months=months,
        selected_platform=selected_platform,
        active_tab=active_tab,
        start=start,
        end=end,
        chart_specs_json=json.dumps(chart_specs),
        samples=samples.to_dict(orient="records"),
        recon=recon.to_dict(orient="records"),
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
