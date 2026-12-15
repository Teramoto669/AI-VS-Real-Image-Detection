import warnings
warnings.filterwarnings('ignore', message='.*Palette images with Transparency.*')
import io
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageOps
import streamlit as st
import streamlit.components.v1 as components

from model_custom import AnomalyForensicNet

# Konfigurasi Halaman
st.set_page_config(
    page_title="AI vs Real Image Detector — AI Forensics",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling: Minimalis, utilitarian, enhanced dropzone & paste support
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Container constraints */
    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Header styling */
    .app-header {
        margin-bottom: 1.75rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        padding-bottom: 1.25rem;
    }

    .app-title {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        margin: 0;
    }

    .app-desc {
        color: #94A3B8;
        font-size: 0.95rem;
        margin-top: 0.35rem;
    }

    /* Drag & Drop Target Area - Rata Kiri & Tinggi Presisi */
    [data-testid="stFileUploaderDropzone"] {
        border: 2px dashed rgba(255, 255, 255, 0.2) !important;
        border-radius: 10px !important;
        background-color: #121826 !important;
        padding: 0.85rem 1.25rem !important;
        text-align: left !important;
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        transition: all 0.2s ease-in-out !important;
        cursor: pointer !important;
        min-height: 82px !important;
        height: 82px !important;
        box-sizing: border-box !important;
    }

    [data-testid="stFileUploaderDropzone"]:hover,
    [data-testid="stFileUploaderDropzone"]:focus-within {
        border-color: #3B82F6 !important;
        background-color: #162035 !important;
    }

    [data-testid="stFileUploaderDropzone"] > div {
        text-align: left !important;
        display: flex !important;
        flex-direction: row !important;
        align-items: center !important;
        justify-content: flex-start !important;
        gap: 1rem !important;
        width: 100% !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] {
        text-align: left !important;
        align-items: flex-start !important;
        justify-content: center !important;
        display: flex !important;
        flex-direction: column !important;
        color: #94A3B8 !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small,
    [data-testid="stFileUploaderDropzoneInstructions"] div {
        text-align: left !important;
        display: block !important;
    }

    /* Result Panel */
    .verdict-card {
        padding: 1.25rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }

    .verdict-ai {
        background: rgba(244, 63, 94, 0.08);
        border: 1px solid rgba(244, 63, 94, 0.3);
    }

    .verdict-real {
        background: rgba(16, 185, 129, 0.08);
        border: 1px solid rgba(16, 185, 129, 0.3);
    }

    .verdict-uncertain {
        background: rgba(245, 158, 11, 0.09);
        border: 1px solid rgba(245, 158, 11, 0.38);
    }

    .verdict-tag {
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #94A3B8;
        margin-bottom: 0.35rem;
    }

    .verdict-label {
        font-size: 1.45rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        line-height: 1.35;
        margin: 0;
    }

    .label-ai {
        color: #FB7185;
    }

    .label-real {
        color: #34D399;
    }

    .label-uncertain {
        color: #FBBF24;
        font-size: 1.2rem;
    }

    /* Stat Box */
    .stat-container {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.75rem;
        margin-bottom: 1.25rem;
    }

    .stat-card {
        background: #121826;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        padding: 0.85rem 1rem;
    }

    .stat-title {
        font-size: 0.75rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.2rem;
    }

    .stat-num {
        font-size: 1.35rem;
        font-weight: 700;
        color: #F1F5F9;
        font-variant-numeric: tabular-nums;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }

    /* Metadata strip under image */
    .image-meta-bar {
        font-size: 0.8rem;
        color: #64748B;
        margin-top: 0.5rem;
        padding: 0.4rem 0.6rem;
        background: #121826;
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 6px;
        display: flex;
        justify-content: space-between;
    }

    /* Sidebar styling */
    .sidebar-spec-card {
        background: #111827;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        padding: 0.5rem 0.85rem;
        margin-top: 0.75rem;
        margin-bottom: 0.75rem;
    }

    .spec-row {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.75rem;
        padding: 0.45rem 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        font-size: 0.82rem;
        line-height: 1.35;
    }

    .spec-row:last-child {
        border-bottom: none;
    }

    .spec-key {
        color: #94A3B8;
        font-weight: 500;
        flex-shrink: 0;
        min-width: 76px;
    }

    .spec-val {
        color: #F1F5F9;
        font-weight: 600;
        text-align: right;
        flex-grow: 1;
        word-break: normal;
        overflow-wrap: break-word;
    }

    .spec-val-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        color: #34D399;
        font-weight: 600;
    }

    .spec-val-badge-wait {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        color: #F87171;
        font-weight: 600;
    }

    .status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background-color: #10B981;
        display: inline-block;
        box-shadow: 0 0 6px rgba(16, 185, 129, 0.5);
    }

    .status-dot-wait {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background-color: #EF4444;
        display: inline-block;
        box-shadow: 0 0 6px rgba(239, 68, 68, 0.5);
    }

    .spec-desc-box {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 8px;
        padding: 0.75rem 0.85rem;
        font-size: 0.8rem;
        color: #94A3B8;
        line-height: 1.5;
    }

    .spec-desc-label {
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B;
        margin-bottom: 0.3rem;
    }
</style>
""", unsafe_allow_html=True)

MAX_FILE_SIZE_MB = 10.0
MAX_FILE_SIZE_BYTES = int(MAX_FILE_SIZE_MB * 1024 * 1024)
CROP_SIZE = 224

MODEL_CONFIG = {
    "paths": [
        "best_anomaly_forensicnet_cf_2.pth",
        "backup/best_anomaly_forensicnet_cf_2.pth",
    ],
    "name": "AI Forensics",
    "arch_name": "Mix-Kernel Forensic CNN (From Scratch)",
    "dataset": "OwensLab/CommunityForensics (CVPR 2025)",
    "desc": (
        "Arsitektur AI Forensics (From Scratch) khusus CommunityForensics: "
        "Filter Bank 15-ch (Lap3, Lap5, DoG, Sobel, NPR) + Zero-Mean Conv + "
        "Phase/Mag 2D-FFT + 4-Stage Mix-Kernel (3x3 + 7x7) + Top-K Anomaly Pooling."
    ),
}

NORM_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def resolve_checkpoint_path() -> str | None:
    for p in MODEL_CONFIG["paths"]:
        if os.path.exists(p):
            return p
    return None


@st.cache_resource(show_spinner=False)
def load_anomaly_forensicnet(model_path: str):
    """Memuat model Simplified AnomalyForensicNet dengan validasi state_dict ketat."""
    if not model_path or not os.path.exists(model_path):
        return None, None, 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        raw_ckpt = torch.load(model_path, map_location=device, weights_only=True)
    except Exception:
        raw_ckpt = torch.load(model_path, map_location=device, weights_only=False)

    state_dict = (
        raw_ckpt["model_state_dict"]
        if isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt
        else raw_ckpt
    )

    has_inconsistency = any(k.startswith("inconsistency_attn.") for k in state_dict.keys())
    model = AnomalyForensicNet(num_classes=2, use_inconsistency_attn=has_inconsistency)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    return model, device, total_params


def prepare_native_image(image: Image.Image) -> Image.Image:
    """Normalisasi orientasi EXIF, mode RGB, dan pastikan dimensi minimal >= 224 px."""
    img = ImageOps.exif_transpose(image)
    if img.mode == "P" and "transparency" in img.info:
        img = img.convert("RGBA")
    rgb_img = img.convert("RGB")

    w, h = rgb_img.size
    if min(w, h) < CROP_SIZE:
        scale = float(CROP_SIZE) / float(min(w, h))
        rgb_img = rgb_img.resize(
            (int(round(w * scale)), int(round(h * scale))),
            Image.Resampling.BILINEAR,
        )
    return rgb_img


def create_full_saliency_overlay(
    image: Image.Image,
    model: AnomalyForensicNet,
    device: torch.device,
    max_side: int = 512,
) -> Image.Image:
    """Membuat Anomaly Saliency Overlay pada GAMBAR UTUH (tanpa crop) dari feature map Stage 4."""
    orig_w, orig_h = image.size
    scale = min(1.0, float(max_side) / float(max(orig_w, orig_h)))
    # Pastikan dimensi kelipatan 16 (total stride 4-stage = 16) dan minimal 224
    feat_w = max(CROP_SIZE, int(round((orig_w * scale) / 16.0)) * 16)
    feat_h = max(CROP_SIZE, int(round((orig_h * scale) / 16.0)) * 16)

    resized = image.resize((feat_w, feat_h), Image.Resampling.BILINEAR)
    x = NORM_TRANSFORM(resized).unsqueeze(0).to(device)

    with torch.no_grad():
        _, _, _, _, s4 = model.forward_features(x)
        cam = s4[0].abs().mean(dim=0, keepdim=True).unsqueeze(0)
        cam_up = F.interpolate(cam, size=(orig_h, orig_w), mode="bilinear", align_corners=False)[0, 0]
        cam_np = cam_up.detach().cpu().numpy()

    cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-6)

    # Jet-like RGB colormap tanpa ketergantungan matplotlib
    r = np.clip(1.5 - np.abs(4.0 * cam_np - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * cam_np - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * cam_np - 1.0), 0.0, 1.0)
    heat = np.stack([r, g, b], axis=-1)

    base = np.asarray(image, dtype=np.float32) / 255.0
    blended = np.clip(0.58 * base + 0.42 * heat, 0.0, 1.0)
    return Image.fromarray((blended * 255.0).astype(np.uint8))


def run_inference(
    image: Image.Image,
    model: AnomalyForensicNet,
    device: torch.device,
    tta_mode: str = "5-Crop Native TTA",
    return_saliency: bool = False,
):
    """
    Inferensi AnomalyForensicNet pada resolusi asli (1:1 tanpa downsampling):
    - Center-Crop Native TTA: identik dengan protokol evaluasi notebook (Center + Horizontal Flip).
    - 5-Crop Native TTA: Center (bobot 40%) + 4 sudut (masing-masing 15%) beserta Horizontal Flip.
    """
    proc_img = prepare_native_image(image)
    pw, ph = proc_img.size
    cx, cy = (pw - CROP_SIZE) // 2, (ph - CROP_SIZE) // 2
    center_patch = proc_img.crop((cx, cy, cx + CROP_SIZE, cy + CROP_SIZE))

    if tta_mode == "Center-Crop Native TTA":
        patches = [center_patch]
        weights = torch.tensor([1.0], device=device)
    else:
        patches = [
            center_patch,                                                      # Center
            proc_img.crop((0, 0, CROP_SIZE, CROP_SIZE)),                       # Top-Left
            proc_img.crop((pw - CROP_SIZE, 0, pw, CROP_SIZE)),                 # Top-Right
            proc_img.crop((0, ph - CROP_SIZE, CROP_SIZE, ph)),                 # Bottom-Left
            proc_img.crop((pw - CROP_SIZE, ph - CROP_SIZE, pw, ph)),           # Bottom-Right
        ]
        # Bobot lebih tinggi pada Center agar latar polos/bokeh di sudut tidak mendominasi
        weights = torch.tensor([0.40, 0.15, 0.15, 0.15, 0.15], device=device)

    tensor_list = []
    for p in patches:
        t = NORM_TRANSFORM(p)
        tensor_list.append(t)
        tensor_list.append(torch.flip(t, dims=[2]))  # Horizontal Flip TTA

    batch_tensors = torch.stack(tensor_list).to(device)

    saliency_img = None
    with torch.no_grad():
        logits = model(batch_tensors)
        probs = torch.softmax(logits, dim=1)
        patch_probs = probs.view(len(patches), 2, 2).mean(dim=1)  # (N_patches, 2)
        mean_probs = (patch_probs * weights.unsqueeze(1)).sum(dim=0)
        confidence, predicted_idx = torch.max(mean_probs, 0)

    if return_saliency:
        saliency_img = create_full_saliency_overlay(proc_img, model, device)

    ai_prob = float(mean_probs[0].item() * 100.0)
    real_prob = float(mean_probs[1].item() * 100.0)
    return int(predicted_idx.item()), float(confidence.item() * 100.0), ai_prob, real_prob, saliency_img


# ==========================================
# SIDEBAR
# ==========================================
active_ckpt_path = resolve_checkpoint_path()
model, device, total_params = load_anomaly_forensicnet(active_ckpt_path) if active_ckpt_path else (None, None, 0)

with st.sidebar:
    st.markdown("""
    <div style="font-size: 1.15rem; font-weight: 700; color: #F8FAFC; margin-bottom: 0.25rem;">
        Spesifikasi Model
    </div>
    <div style="font-size: 0.8rem; color: #64748B; margin-bottom: 0.85rem;">
        Konfigurasi & status inferensi
    </div>
    """, unsafe_allow_html=True)

    tta_mode = st.radio(
        "Mode Evaluasi TTA",
        options=["5-Crop Native TTA", "Center-Crop Native TTA"],
        index=0,
        help="Center-Crop identik dengan evaluasi notebook; 5-Crop memindai tengah (40%) dan 4 sudut (60%).",
    )

    show_saliency = st.toggle(
        "Anomaly Saliency Map",
        value=False,
        help="Menampilkan peta fokus aktivasi Stage-4 pada gambar utuh (tanpa crop) untuk interpretabilitas forensik.",
    )

    device_label = "CUDA" if (device and device.type == "cuda") else "CPU"
    params_label = f"{total_params / 1e6:.2f} Juta (From Scratch)" if total_params > 0 else "2.38 Juta (From Scratch)"
    status_html = (
        '<span class="spec-val-badge"><span class="status-dot"></span>Siap</span>'
        if model is not None else
        '<span class="spec-val-badge-wait"><span class="status-dot-wait"></span>Menunggu</span>'
    )

    st.markdown(f"""
    <div class="sidebar-spec-card">
        <div class="spec-row"><span class="spec-key">Status</span><span class="spec-val">{status_html}</span></div>
        <div class="spec-row"><span class="spec-key">Model</span><span class="spec-val">{MODEL_CONFIG['name']}</span></div>
        <div class="spec-row"><span class="spec-key">Arsitektur</span><span class="spec-val">{MODEL_CONFIG['arch_name']}</span></div>
        <div class="spec-row"><span class="spec-key">Parameter</span><span class="spec-val">{params_label}</span></div>
        <div class="spec-row"><span class="spec-key">Dataset</span><span class="spec-val">{MODEL_CONFIG['dataset']}</span></div>
        <div class="spec-row"><span class="spec-key">Perangkat</span><span class="spec-val">{device_label}</span></div>
        <div class="spec-row"><span class="spec-key">Mode TTA</span><span class="spec-val">{tta_mode}</span></div>
        <div class="spec-row"><span class="spec-key">Input Res</span><span class="spec-val">224 × 224 px (Native)</span></div>
        <div class="spec-row"><span class="spec-key">Batas File</span><span class="spec-val">Maks. {int(MAX_FILE_SIZE_MB)} MB</span></div>
    </div>
    <div class="spec-desc-box">
        <div class="spec-desc-label">Keterangan Model</div>
        {MODEL_CONFIG['desc']}
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# MAIN INTERFACE
# ==========================================
st.markdown("""
<div class="app-header">
    <h1 class="app-title">AI vs Real Image Detector</h1>
    <div class="app-desc">Deteksi forensik citra sintetis (AI-Generated) vs foto asli (Real Image) menggunakan <strong>AI Forensics</strong>.</div>
</div>
""", unsafe_allow_html=True)

# Area Input: File Uploader (Drag & Drop) dan Tombol Paste Clipboard
col_upload, col_paste = st.columns([6, 1], gap="small")

with col_upload:
    uploaded_file = st.file_uploader(
        "Pilih file gambar",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
        help=f"Batas ukuran maksimal {int(MAX_FILE_SIZE_MB)} MB (format JPG, PNG, WEBP)"
    )

with col_paste:
    components.html("""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      * { margin: 0; padding: 0; box-sizing: border-box; }
      body {
        background: transparent;
        overflow: hidden;
        height: 82px;
        display: flex;
        align-items: center;
        justify-content: center;
      }
      .paste-btn {
        width: 100%;
        height: 82px;
        background-color: #121826;
        border: 2px dashed rgba(255, 255, 255, 0.2);
        border-radius: 10px;
        color: #94A3B8;
        display: flex;
        align-items: center;
        justify-content: center;
        cursor: pointer;
        transition: all 0.2s ease-in-out;
        outline: none;
      }
      .paste-btn:hover {
        border-color: #3B82F6;
        background-color: #162035;
        color: #F8FAFC;
      }
      .paste-btn:active {
        transform: scale(0.96);
      }
      .paste-btn svg {
        width: 25px;
        height: 25px;
        stroke: currentColor;
        stroke-width: 1.9;
        fill: none;
        stroke-linecap: round;
        stroke-linejoin: round;
      }
    </style>
    </head>
    <body>
      <button class="paste-btn" id="pasteActionBtn" title="Paste dari clipboard (atau tekan Ctrl + V)">
        <svg viewBox="0 0 24 24">
          <rect x="8" y="2" width="8" height="4" rx="1" ry="1"></rect>
          <path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"></path>
          <path d="M9 12h6"></path>
          <path d="M9 16h6"></path>
        </svg>
      </button>
      <script>
        (function() {
          function setupListeners() {
            try {
              const parentDoc = window.parent.document;
              if (!parentDoc) return;

              function getFileInput() {
                return parentDoc.querySelector('section[data-testid="stFileUploaderDropzone"] input[type="file"]') ||
                       parentDoc.querySelector('input[type="file"]');
              }

              if (!parentDoc._imageListenersAttached) {
                parentDoc._imageListenersAttached = true;

                // Global Ctrl+V handler
                parentDoc.addEventListener('paste', function(e) {
                  const items = (e.clipboardData || window.clipboardData)?.items;
                  if (!items) return;
                  for (let i = 0; i < items.length; i++) {
                    if (items[i].type.indexOf('image') !== -1) {
                      const file = items[i].getAsFile();
                      if (file) {
                        const input = getFileInput();
                        if (input) {
                          const dt = new DataTransfer();
                          dt.items.add(file);
                          input.files = dt.files;
                          input.dispatchEvent(new Event('change', { bubbles: true }));
                        }
                      }
                      break;
                    }
                  }
                });

                // Global Drag & Drop handler
                parentDoc.addEventListener('dragover', function(e) { e.preventDefault(); });
                parentDoc.addEventListener('drop', function(e) {
                  const dt = e.dataTransfer;
                  if (dt && dt.files && dt.files.length > 0) {
                    const file = dt.files[0];
                    if (file.type && file.type.startsWith('image/')) {
                      const input = getFileInput();
                      if (input && e.target !== input) {
                        e.preventDefault();
                        const newDt = new DataTransfer();
                        newDt.items.add(file);
                        input.files = newDt.files;
                        input.dispatchEvent(new Event('change', { bubbles: true }));
                      }
                    }
                  }
                });
              }

              // Click handler untuk tombol Paste
              const btn = document.getElementById('pasteActionBtn');
              if (btn && !btn._hasClick) {
                btn._hasClick = true;
                btn.addEventListener('click', async function() {
                  try {
                    const nav = window.parent.navigator || navigator;
                    const items = await nav.clipboard.read();
                    for (let i = 0; i < items.length; i++) {
                      const item = items[i];
                      for (let j = 0; j < item.types.length; j++) {
                        const type = item.types[j];
                        if (type.startsWith('image/')) {
                          const blob = await item.getType(type);
                          const ext = type.split('/')[1] || 'png';
                          const file = new File([blob], 'clipboard_image.' + ext, { type: type });
                          const input = getFileInput();
                          if (input) {
                            const dt = new DataTransfer();
                            dt.items.add(file);
                            input.files = dt.files;
                            input.dispatchEvent(new Event('change', { bubbles: true }));
                          }
                          return;
                        }
                      }
                    }
                  } catch (err) {
                    console.warn('Clipboard read error:', err);
                  }
                });
              }
            } catch (e) {
              console.debug('Listener setup error:', e);
            }
          }

          setupListeners();
          setTimeout(setupListeners, 400);
          setTimeout(setupListeners, 1000);
        })();
      </script>
    </body>
    </html>
    """, height=82)

# Evaluasi Sumber Citra
active_image = None
active_meta = {}

if uploaded_file is not None:
    file_bytes = uploaded_file.size
    file_mb = file_bytes / (1024 * 1024)

    if file_bytes > MAX_FILE_SIZE_BYTES:
        st.error(
            f"Ukuran file melebihi batas {int(MAX_FILE_SIZE_MB)} MB "
            f"(terdeteksi: {file_mb:.2f} MB). Silakan unggah gambar yang lebih kecil."
        )
    else:
        try:
            raw_img = Image.open(io.BytesIO(uploaded_file.getvalue()))
            img_format = raw_img.format or uploaded_file.name.split(".")[-1].upper()
            active_image = ImageOps.exif_transpose(raw_img)
            active_meta = {
                "format": img_format,
                "size_mb": file_mb,
            }
        except Exception as err:
            st.error(f"Gagal memproses file citra: {err}")

# Tampilkan Hasil Jika Citra Tersedia
if active_image is not None:
    saliency_img = None
    if model is not None:
        pred_class, confidence, ai_prob, real_prob, saliency_img = run_inference(
            active_image,
            model,
            device,
            tta_mode=tta_mode,
            return_saliency=show_saliency,
        )

    col_img, col_pred = st.columns([1, 1], gap="medium")

    with col_img:
        st.image(active_image, width="stretch")
        st.markdown(f"""
        <div class="image-meta-bar">
            <span>{active_image.width} × {active_image.height} px</span>
            <span>{active_meta['format']}</span>
            <span>{active_meta['size_mb']:.2f} MB</span>
        </div>
        """, unsafe_allow_html=True)

    with col_pred:
        if model is None:
            st.error(
                "File bobot model `best_anomaly_forensicnet_cf.pth` belum ditemukan. "
                "Letakkan file checkpoint di direktori proyek terlebih dahulu."
            )
        else:
            # Logika threshold berdasarkan Confidence:
            # - AI > 70%             : AI-Generated
            # - Real > 57% (AI < 43%): Real Image
            # - AI 43% s/d 70%       : Sebagian Diedit AI
            if ai_prob > 70.0:
                verdict_class = "verdict-ai"
                label_color = "label-ai"
                verdict_title = "AI-Generated Image"
                sub_status = f"Confidence AI > 70% (AI: {ai_prob:.1f}%)"
                badge_status = "AI-Generated"
            elif real_prob > 57.0:
                verdict_class = "verdict-real"
                label_color = "label-real"
                verdict_title = "Real Image"
                sub_status = f"Confidence Real > 57% (Real: {real_prob:.1f}% • AI: {ai_prob:.1f}%)"
                badge_status = "Real Image"
            else:
                verdict_class = "verdict-uncertain"
                label_color = "label-uncertain"
                verdict_title = "Sebagian Diedit AI"
                sub_status = f"Confidence AI 43%–70% (AI: {ai_prob:.1f}% vs Real: {real_prob:.1f}%)"
                badge_status = "Sebagian Diedit AI"

            st.markdown(f"""
            <div class="verdict-card {verdict_class}">
                <div class="verdict-tag">Hasil Klasifikasi ({MODEL_CONFIG['name']}) • {sub_status}</div>
                <div class="verdict-label {label_color}">{verdict_title}</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="stat-container">
                <div class="stat-card">
                    <div class="stat-title">Tingkat Keyakinan</div>
                    <div class="stat-num">{confidence:.1f}%</div>
                </div>
                <div class="stat-card">
                    <div class="stat-title">Status Deteksi</div>
                    <div class="stat-num" style="font-size: 1.0rem; padding-top: 0.25rem;">{badge_status}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.caption("Distribusi Probabilitas")

            st.write(f"AI-Generated: **{ai_prob:.1f}%**")
            st.progress(min(max(ai_prob / 100.0, 0.0), 1.0))

            st.write(f"Real Image: **{real_prob:.1f}%**")
            st.progress(min(max(real_prob / 100.0, 0.0), 1.0))

    if saliency_img is not None:
        st.divider()
        col_sal_img, col_sal_desc = st.columns([1, 1], gap="medium")
        with col_sal_img:
            st.caption("Anomaly Saliency Overlay (Stage-4 Forensic Focus — Full Image)")
            st.image(saliency_img, width="stretch")
        with col_sal_desc:
            st.caption("Panduan Membaca Saliency Map")
            st.markdown("""
            <div style="padding: 0.85rem 1rem; background: #121826; border: 1px solid rgba(255,255,255,0.06); border-radius: 8px; font-size: 0.84rem; color: #94A3B8; line-height: 1.55;">
                <div style="height: 10px; border-radius: 5px; background: linear-gradient(90deg, #0000B3 0%, #00BFFF 28%, #22C55E 52%, #FACC15 76%, #EF4444 100%); margin-bottom: 0.45rem;"></div>
                <div style="display: flex; justify-content: space-between; font-size: 0.75rem; color: #CBD5E1; margin-bottom: 0.75rem;">
                    <span>Biru (Rendah)</span>
                    <span>Hijau (Sedang)</span>
                    <span>Kuning–Merah (Fokus Utama)</span>
                </div>
                <div>
                    <strong style="color: #E2E8F0;">Cara membaca:</strong>
                    Area <strong style="color: #FB7185;">kuning hingga merah</strong> menunjukkan bagian gambar dengan aktivasi fitur forensik Stage-4 tertinggi (area yang paling memengaruhi keputusan model, seperti tekstur, tepi, atau jejak residu/artefak).
                    Area <strong style="color: #60A5FA;">biru</strong> menunjukkan wilayah dengan pengaruh rendah (latar polos/seragam).
                </div>
            </div>
            """, unsafe_allow_html=True)
else:
    st.caption("Unggah gambar via drag and drop, file explorer, atau paste langsung dari clipboard.")
