"""
Kidney Biopsy AI — Clinical Web Application
=============================================
Flask app that wraps the inference engine with a
clean clinical interface for pathology review meetings.

Features:
  - Drag-and-drop WSI upload
  - Real-time progress via Server-Sent Events
  - Interactive attention heatmap overlay
  - Confidence breakdown per class
  - Export report as PDF-ready HTML

Usage:
    pip install flask
    python app.py

Then open: http://localhost:5000
"""

import os
import json
import base64
import threading
import queue
import tempfile
import numpy as np
from pathlib import Path
from io import BytesIO
from PIL import Image
from flask import (Flask, render_template_string, request,
                   jsonify, Response, send_file)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_PATH  = r"E:\kpmp_transmil_combined\fold_1_best.pt"
UPLOAD_DIR  = tempfile.gettempdir()
DEVICE      = "cuda"

DISEASE_COLORS = {
    "Acute Interstitial Nephritis" : "#E74C3C",
    "Acute Tubular Injury"         : "#E67E22",
    "Diabetic Kidney Disease"      : "#3498DB",
    "Hypertensive Kidney Disease"  : "#27AE60",
}

DISEASE_SHORT = {
    "Acute Interstitial Nephritis" : "AIN",
    "Acute Tubular Injury"         : "ATI",
    "Diabetic Kidney Disease"      : "DKD",
    "Hypertensive Kidney Disease"  : "HTN",
}

# ─────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024 * 1024  # 10GB

# Global inference engine (loaded once)
engine = None
progress_queues = {}


def get_engine():
    global engine
    if engine is None:
        from inference import KidneyBiopsyInference
        engine = KidneyBiopsyInference(MODEL_PATH, DEVICE)
    return engine


def array_to_b64(arr, format='PNG'):
    """Convert numpy array to base64 PNG string."""
    img = Image.fromarray(arr.astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format=format)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def make_overlay(thumbnail_np, attn_map, alpha=0.45):
    """Blend attention heatmap over thumbnail."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    h, w = thumbnail_np.shape[:2]
    heatmap_img = Image.fromarray(
        (cm.inferno(attn_map)[:, :, :3] * 255).astype(np.uint8))
    heatmap_img = heatmap_img.resize((w, h), Image.LANCZOS)
    base  = Image.fromarray(thumbnail_np)
    blend = Image.blend(base, heatmap_img, alpha=alpha)
    return np.array(blend)


# ─────────────────────────────────────────────
# HTML TEMPLATE
# ─────────────────────────────────────────────
HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>KidneyAI — Biopsy Classifier</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
  :root {
    --bg:        #0A0E14;
    --surface:   #111720;
    --surface2:  #18212E;
    --border:    #1E2D40;
    --text:      #E8EDF3;
    --muted:     #6B7D93;
    --accent:    #4A9EFF;
    --ain:       #E74C3C;
    --ati:       #E67E22;
    --dkd:       #4A9EFF;
    --htn:       #2ECC71;
    --radius:    12px;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
    font-size: 14px;
    min-height: 100vh;
  }

  /* ── Header ── */
  header {
    border-bottom: 1px solid var(--border);
    padding: 20px 40px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: var(--surface);
  }
  .logo {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .logo-icon {
    width: 36px; height: 36px;
    background: linear-gradient(135deg, var(--accent), #7B5EA7);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 18px;
  }
  .logo-text {
    font-family: 'DM Serif Display', serif;
    font-size: 22px;
    letter-spacing: -0.3px;
  }
  .logo-sub {
    color: var(--muted);
    font-size: 11px;
    font-family: 'DM Mono', monospace;
    letter-spacing: 1px;
    text-transform: uppercase;
  }
  .header-badge {
    background: rgba(74,158,255,0.1);
    border: 1px solid rgba(74,158,255,0.3);
    color: var(--accent);
    padding: 4px 12px;
    border-radius: 20px;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.5px;
  }

  /* ── Layout ── */
  main {
    max-width: 1280px;
    margin: 0 auto;
    padding: 40px;
    display: grid;
    grid-template-columns: 1fr 380px;
    gap: 24px;
  }
  @media (max-width: 900px) {
    main { grid-template-columns: 1fr; padding: 20px; }
  }

  /* ── Cards ── */
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
  }
  .card-header {
    padding: 16px 20px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .card-title {
    font-size: 12px;
    font-family: 'DM Mono', monospace;
    letter-spacing: 1px;
    text-transform: uppercase;
    color: var(--muted);
  }
  .card-body { padding: 20px; }

  /* ── Drop Zone ── */
  #dropzone {
    border: 2px dashed var(--border);
    border-radius: var(--radius);
    padding: 60px 40px;
    text-align: center;
    cursor: pointer;
    transition: all 0.2s;
    background: var(--surface2);
  }
  #dropzone:hover, #dropzone.drag-over {
    border-color: var(--accent);
    background: rgba(74,158,255,0.05);
  }
  #dropzone.drag-over { transform: scale(1.01); }
  .drop-icon {
    font-size: 48px;
    margin-bottom: 16px;
    opacity: 0.6;
  }
  .drop-title {
    font-family: 'DM Serif Display', serif;
    font-size: 22px;
    margin-bottom: 8px;
  }
  .drop-sub {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.6;
  }
  .drop-formats {
    margin-top: 16px;
    display: flex;
    gap: 8px;
    justify-content: center;
    flex-wrap: wrap;
  }
  .format-tag {
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 3px 10px;
    border-radius: 4px;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    color: var(--muted);
  }
  #file-input { display: none; }

  /* ── Progress ── */
  #progress-section { display: none; }
  .progress-bar-wrap {
    background: var(--surface2);
    border-radius: 4px;
    height: 6px;
    overflow: hidden;
    margin: 12px 0;
  }
  .progress-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--accent), #7B5EA7);
    border-radius: 4px;
    transition: width 0.4s ease;
    width: 0%;
  }
  .progress-msg {
    color: var(--muted);
    font-family: 'DM Mono', monospace;
    font-size: 12px;
  }

  /* ── Viewer ── */
  #viewer-section { display: none; }
  .slide-container {
    position: relative;
    background: #000;
    border-radius: 8px;
    overflow: hidden;
    min-height: 300px;
    max-height: 500px;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .slide-container img {
    max-width: 100%;
    max-height: 500px;
    object-fit: contain;
    display: block;
  }
  .overlay-toggle {
    position: absolute;
    top: 12px;
    right: 12px;
    display: flex;
    gap: 6px;
  }
  .toggle-btn {
    background: rgba(0,0,0,0.7);
    border: 1px solid rgba(255,255,255,0.15);
    color: white;
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 11px;
    cursor: pointer;
    font-family: 'DM Mono', monospace;
    letter-spacing: 0.5px;
    transition: all 0.15s;
  }
  .toggle-btn:hover { background: rgba(74,158,255,0.3); }
  .toggle-btn.active {
    background: var(--accent);
    border-color: var(--accent);
  }

  /* ── Results Panel ── */
  #results-section { display: none; }

  .prediction-banner {
    padding: 20px;
    border-radius: var(--radius);
    margin-bottom: 16px;
    border: 1px solid;
    position: relative;
    overflow: hidden;
  }
  .prediction-banner::before {
    content: '';
    position: absolute;
    inset: 0;
    opacity: 0.08;
    background: currentColor;
  }
  .pred-label {
    font-size: 11px;
    font-family: 'DM Mono', monospace;
    letter-spacing: 1px;
    text-transform: uppercase;
    opacity: 0.7;
    margin-bottom: 6px;
  }
  .pred-class {
    font-family: 'DM Serif Display', serif;
    font-size: 26px;
    line-height: 1.2;
    margin-bottom: 4px;
  }
  .pred-abbr {
    font-family: 'DM Mono', monospace;
    font-size: 12px;
    opacity: 0.6;
  }

  .confidence-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 16px;
  }
  .confidence-label {
    font-size: 12px;
    color: var(--muted);
    font-family: 'DM Mono', monospace;
    letter-spacing: 0.5px;
  }
  .confidence-value {
    font-family: 'DM Mono', monospace;
    font-size: 28px;
    font-weight: 500;
  }

  /* ── Probability Bars ── */
  .prob-list { display: flex; flex-direction: column; gap: 10px; }
  .prob-row { }
  .prob-header {
    display: flex;
    justify-content: space-between;
    margin-bottom: 4px;
    font-size: 12px;
  }
  .prob-name { color: var(--muted); }
  .prob-pct  { font-family: 'DM Mono', monospace; }
  .prob-bar-bg {
    height: 6px;
    background: var(--surface2);
    border-radius: 3px;
    overflow: hidden;
  }
  .prob-bar-fill {
    height: 100%;
    border-radius: 3px;
    transition: width 0.8s cubic-bezier(0.4,0,0.2,1);
  }

  /* ── Stats ── */
  .stats-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-top: 16px;
  }
  .stat-box {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
  }
  .stat-label {
    color: var(--muted);
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    margin-bottom: 4px;
  }
  .stat-value {
    font-family: 'DM Serif Display', serif;
    font-size: 20px;
  }

  /* ── Disclaimer ── */
  .disclaimer {
    margin-top: 16px;
    padding: 12px;
    background: rgba(231,76,60,0.05);
    border: 1px solid rgba(231,76,60,0.2);
    border-radius: 8px;
    font-size: 11px;
    color: var(--muted);
    line-height: 1.6;
  }
  .disclaimer strong { color: #E74C3C; }

  /* ── Reset ── */
  .reset-btn {
    width: 100%;
    margin-top: 12px;
    padding: 10px;
    background: transparent;
    border: 1px solid var(--border);
    border-radius: 8px;
    color: var(--muted);
    cursor: pointer;
    font-family: 'DM Sans', sans-serif;
    font-size: 13px;
    transition: all 0.15s;
  }
  .reset-btn:hover {
    border-color: var(--accent);
    color: var(--accent);
  }

  /* ── Scrollbar ── */
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: var(--bg); }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
</head>
<body>

<header>
  <div class="logo">
    <div class="logo-icon">🔬</div>
    <div>
      <div class="logo-text">KidneyAI</div>
      <div class="logo-sub">Biopsy Classification System</div>
    </div>
  </div>
  <div class="header-badge">Virchow2 + TransMIL · Research Use Only</div>
</header>

<main>
  <!-- LEFT COLUMN -->
  <div>
    <!-- Drop Zone -->
    <div class="card" id="upload-card">
      <div class="card-header">
        <span class="card-title">Whole Slide Image</span>
      </div>
      <div class="card-body">
        <div id="dropzone">
          <div class="drop-icon">🧬</div>
          <div class="drop-title">Drop biopsy slide here</div>
          <div class="drop-sub">
            or click to select a file<br>
            Supports all major WSI formats
          </div>
          <div class="drop-formats">
            <span class="format-tag">.svs</span>
            <span class="format-tag">.ndpi</span>
            <span class="format-tag">.tiff</span>
            <span class="format-tag">.mrxs</span>
            <span class="format-tag">.scn</span>
          </div>
        </div>
        <input type="file" id="file-input"
               accept=".svs,.ndpi,.tiff,.tif,.mrxs,.scn,.vms,.bif">
      </div>
    </div>

    <!-- Progress -->
    <div class="card" id="progress-section" style="margin-top:16px">
      <div class="card-header">
        <span class="card-title">Processing</span>
        <span class="card-title" id="pct-label">0%</span>
      </div>
      <div class="card-body">
        <div class="progress-bar-wrap">
          <div class="progress-bar-fill" id="prog-bar"></div>
        </div>
        <div class="progress-msg" id="prog-msg">Initializing...</div>
      </div>
    </div>

    <!-- Viewer -->
    <div class="card" id="viewer-section" style="margin-top:16px">
      <div class="card-header">
        <span class="card-title" id="slide-filename">Slide View</span>
        <div class="overlay-toggle">
          <button class="toggle-btn active" id="btn-original"
                  onclick="showView('original')">Original</button>
          <button class="toggle-btn" id="btn-overlay"
                  onclick="showView('overlay')">Attention</button>
          <button class="toggle-btn" id="btn-gradcam"
                  onclick="showView('gradcam')">GradCAM</button>
        </div>
      </div>
      <div class="card-body" style="padding:12px">
        <div class="slide-container">
          <img id="slide-img" src="" alt="Slide thumbnail">
        </div>
      </div>
    </div>
  </div>

  <!-- RIGHT COLUMN -->
  <div>
    <!-- Results -->
    <div id="results-section">
      <div class="card">
        <div class="card-header">
          <span class="card-title">Classification Result</span>
        </div>
        <div class="card-body">
          <!-- Prediction banner -->
          <div class="prediction-banner" id="pred-banner">
            <div class="pred-label">Predicted Diagnosis</div>
            <div class="pred-class" id="pred-class">—</div>
            <div class="pred-abbr" id="pred-abbr">—</div>
          </div>

          <!-- Confidence -->
          <div class="confidence-row">
            <div>
              <div class="confidence-label">Model Confidence</div>
            </div>
            <div class="confidence-value" id="conf-value">—</div>
          </div>

          <!-- Probability bars -->
          <div class="card-title" style="margin-bottom:10px">
            Class Probabilities
          </div>
          <div class="prob-list" id="prob-list"></div>

          <!-- Stats -->
          <div class="stats-grid">
            <div class="stat-box">
              <div class="stat-label">Patches</div>
              <div class="stat-value" id="stat-patches">—</div>
            </div>
            <div class="stat-box">
              <div class="stat-label">Time</div>
              <div class="stat-value" id="stat-time">—</div>
            </div>
          </div>

          <!-- GradCAM Info -->
          <div style="margin-top:16px;padding:12px;background:rgba(74,158,255,0.05);border:1px solid rgba(74,158,255,0.15);border-radius:8px;font-size:11px;color:var(--muted);line-height:1.6">
            <strong style="color:var(--accent)">XAI:</strong>
            <strong>Attention</strong> shows which tissue regions the model weighted most.
            <strong>GradCAM</strong> shows which patches most influenced the predicted class specifically — red = highest contribution.
          </div>

          <!-- Disclaimer -->
          <div class="disclaimer">
            <strong>Research Use Only.</strong>
            This tool is not validated for clinical diagnosis.
            Results must be interpreted by a qualified pathologist
            in conjunction with clinical data.
          </div>

          <button class="reset-btn" onclick="resetApp()">
            ↺ Analyse another slide
          </button>
        </div>
      </div>
    </div>

    <!-- Empty state -->
    <div id="empty-state" class="card">
      <div class="card-body" style="padding:40px;text-align:center">
        <div style="font-size:48px;margin-bottom:16px;opacity:0.3">📊</div>
        <div style="color:var(--muted);font-size:13px;line-height:1.7">
          Upload a kidney biopsy WSI to receive an AI-assisted
          classification with attention heatmap visualization.
        </div>
      </div>
    </div>
  </div>
</main>

<script>
const COLORS = {
  'Acute Interstitial Nephritis': '#E74C3C',
  'Acute Tubular Injury':         '#E67E22',
  'Diabetic Kidney Disease':      '#4A9EFF',
  'Hypertensive Kidney Disease':  '#27AE60',
};
const ABBR = {
  'Acute Interstitial Nephritis': 'AIN — Acute Interstitial Nephritis',
  'Acute Tubular Injury':         'ATI — Acute Tubular Injury',
  'Diabetic Kidney Disease':      'DKD — Diabetic Kidney Disease',
  'Hypertensive Kidney Disease':  'HTN — Hypertensive Kidney Disease',
};

let thumbnailB64 = null;
let overlayB64   = null;
let gradcamB64   = null;

// ── Drag & Drop ──
const dropzone  = document.getElementById('dropzone');
const fileInput = document.getElementById('file-input');

dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('dragover', e => {
  e.preventDefault(); dropzone.classList.add('drag-over'); });
dropzone.addEventListener('dragleave', () =>
  dropzone.classList.remove('drag-over'));
dropzone.addEventListener('drop', e => {
  e.preventDefault(); dropzone.classList.remove('drag-over');
  if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', e => {
  if (e.target.files[0]) handleFile(e.target.files[0]);
});

function handleFile(file) {
  document.getElementById('slide-filename').textContent = file.name;
  uploadAndProcess(file);
}

// ── Upload ──
async function uploadAndProcess(file) {
  showProgress();
  const formData = new FormData();
  formData.append('file', file);

  try {
    const uploadResp = await fetch('/upload', {
      method: 'POST', body: formData });
    const uploadData = await uploadResp.json();
    if (uploadData.error) { showError(uploadData.error); return; }
    listenProgress(uploadData.job_id);
  } catch (e) { showError(e.toString()); }
}

// ── Server-Sent Events ──
function listenProgress(jobId) {
  const es = new EventSource(`/progress/${jobId}`);
  es.onmessage = e => {
    const data = JSON.parse(e.data);
    if (data.done) {
      es.close();
      if (data.error) { showError(data.error); return; }
      showResults(data.result);
    } else {
      updateProgress(data.message, data.percent);
    }
  };
  es.onerror = () => { es.close(); showError('Connection lost.'); };
}

// ── UI State ──
function showProgress() {
  document.getElementById('upload-card').style.display = 'none';
  document.getElementById('progress-section').style.display = 'block';
  document.getElementById('empty-state').style.display = 'none';
}

function updateProgress(msg, pct) {
  document.getElementById('prog-bar').style.width = pct + '%';
  document.getElementById('prog-msg').textContent = msg;
  document.getElementById('pct-label').textContent = pct + '%';
}

function showResults(result) {
  document.getElementById('progress-section').style.display = 'none';
  document.getElementById('viewer-section').style.display = 'block';
  document.getElementById('results-section').style.display = 'block';

  const cls   = result.predicted_class;
  const color = COLORS[cls] || '#4A9EFF';
  const conf  = (result.confidence * 100).toFixed(1);

  // Prediction banner
  const banner = document.getElementById('pred-banner');
  banner.style.color       = color;
  banner.style.borderColor = color;
  document.getElementById('pred-class').textContent = cls;
  document.getElementById('pred-abbr').textContent  = ABBR[cls] || cls;

  // Confidence
  document.getElementById('conf-value').textContent = conf + '%';
  document.getElementById('conf-value').style.color = color;

  // Probability bars
  const probList = document.getElementById('prob-list');
  probList.innerHTML = '';
  const sorted = Object.entries(result.probabilities)
    .sort((a, b) => b[1] - a[1]);
  sorted.forEach(([name, prob]) => {
    const pct  = (prob * 100).toFixed(1);
    const c    = COLORS[name] || '#888';
    const bold = name === cls ? 'font-weight:600' : '';
    probList.innerHTML += `
      <div class="prob-row">
        <div class="prob-header">
          <span class="prob-name" style="${bold}">${name}</span>
          <span class="prob-pct" style="color:${c}">${pct}%</span>
        </div>
        <div class="prob-bar-bg">
          <div class="prob-bar-fill"
               style="width:${pct}%;background:${c}"></div>
        </div>
      </div>`;
  });

  // Stats
  document.getElementById('stat-patches').textContent =
    result.n_patches.toLocaleString();
  document.getElementById('stat-time').textContent =
    result.processing_time.toFixed(1) + 's';

  // Images
  thumbnailB64 = result.thumbnail_b64;
  overlayB64   = result.overlay_b64;
  gradcamB64   = result.gradcam_b64;
  showView('original');
}

function showView(mode) {
  const img  = document.getElementById('slide-img');
  const btnO = document.getElementById('btn-original');
  const btnA = document.getElementById('btn-overlay');
  const btnG = document.getElementById('btn-gradcam');
  [btnO, btnA, btnG].forEach(b => b && b.classList.remove('active'));
  if (mode === 'original') {
    img.src = 'data:image/png;base64,' + thumbnailB64;
    btnO.classList.add('active');
  } else if (mode === 'overlay') {
    img.src = 'data:image/png;base64,' + overlayB64;
    btnA.classList.add('active');
  } else {
    img.src = 'data:image/png;base64,' + gradcamB64;
    btnG.classList.add('active');
  }
}

function showError(msg) {
  document.getElementById('progress-section').style.display = 'none';
  document.getElementById('upload-card').style.display = 'block';
  document.getElementById('empty-state').style.display = 'block';
  alert('Error: ' + msg);
}

function resetApp() {
  document.getElementById('upload-card').style.display = 'block';
  document.getElementById('progress-section').style.display = 'none';
  document.getElementById('viewer-section').style.display = 'none';
  document.getElementById('results-section').style.display = 'none';
  document.getElementById('empty-state').style.display = 'block';
  document.getElementById('file-input').value = '';
}
</script>
</body>
</html>
"""

def make_gradcam_overlay(thumbnail_np, gradcam_map, alpha=0.50):
    """Blend GradCAM heatmap (jet colormap) over thumbnail."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.cm as cm
    h, w = thumbnail_np.shape[:2]
    heatmap_img = Image.fromarray(
        (cm.jet(gradcam_map)[:, :, :3] * 255).astype(np.uint8))
    heatmap_img = heatmap_img.resize((w, h), Image.LANCZOS)
    base  = Image.fromarray(thumbnail_np)
    blend = Image.blend(base, heatmap_img, alpha=alpha)
    return np.array(blend)


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
jobs = {}   # job_id → queue


@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'})
    f = request.files['file']
    if not f.filename:
        return jsonify({'error': 'No filename'})

    # Save to temp
    suffix = Path(f.filename).suffix.lower()
    tmp    = tempfile.NamedTemporaryFile(
        delete=False, suffix=suffix, dir=UPLOAD_DIR)
    f.save(tmp.name)
    tmp.close()

    # Create job
    import uuid
    job_id = str(uuid.uuid4())
    q      = queue.Queue()
    jobs[job_id] = q

    # Run in background thread
    def run():
        def progress(msg, pct):
            q.put({'done': False, 'message': msg, 'percent': pct})

        try:
            eng    = get_engine()
            result = eng.predict(tmp.name, progress_callback=progress)
            os.unlink(tmp.name)

            if result.get('error'):
                q.put({'done': True, 'error': result['error']})
                return

            # Build overlays
            overlay  = make_overlay(
                result['thumbnail'], result['attention_map'])
            gradcam_overlay = make_gradcam_overlay(
                result['thumbnail'], result['gradcam_map'])

            # Encode images to base64
            result['thumbnail_b64'] = array_to_b64(result['thumbnail'])
            result['overlay_b64']   = array_to_b64(overlay)
            result['gradcam_b64']   = array_to_b64(gradcam_overlay)

            # Remove numpy arrays (not JSON serializable)
            del result['thumbnail']
            del result['attention_map']
            del result['gradcam_map']
            del result['centroids']
            del result['attn_weights']
            del result['gradcam_weights']

            q.put({'done': True, 'result': result})

        except Exception as e:
            import traceback
            traceback.print_exc()
            q.put({'done': True, 'error': str(e)})
            try: os.unlink(tmp.name)
            except: pass

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return jsonify({'job_id': job_id})


@app.route('/progress/<job_id>')
def progress(job_id):
    q = jobs.get(job_id)
    if not q:
        return Response('data: {"done":true,"error":"Job not found"}\n\n',
                        mimetype='text/event-stream')

    def generate():
        while True:
            try:
                msg = q.get(timeout=60)
                yield f"data: {json.dumps(msg)}\n\n"
                if msg.get('done'):
                    jobs.pop(job_id, None)
                    break
            except queue.Empty:
                yield "data: {\"done\":true,\"error\":\"Timeout\"}\n\n"
                break

    return Response(generate(), mimetype='text/event-stream')


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print(f"\n{'='*55}")
    print(f"  KidneyAI — Biopsy Classification App")
    print(f"{'='*55}")
    print(f"  Model : {MODEL_PATH}")
    print(f"  Device: {DEVICE}")
    print(f"  URL   : http://localhost:5000")
    print(f"{'='*55}\n")
    print("  Pre-loading inference engine...")
    get_engine()
    print("  Ready!\n")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)