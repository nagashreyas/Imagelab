"""Interactive visual studio canvas: draggable before/after slider & zoomable side-by-side viewport."""

from __future__ import annotations

import base64
import io

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from core.image_io import ensure_rgb


def _encode_png_b64(image: np.ndarray, max_dim: int = 1200) -> str:
    rgb = ensure_rgb(image)
    h, w = rgb.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_interactive_before_after_slider(
    before_img: np.ndarray,
    after_img: np.ndarray,
    before_label: str = "ORIGINAL",
    after_label: str = "PROCESSED",
    zoom_pct: int = 100,
    height_px: int = 440,
) -> None:
    """
    Render a smooth, zero-rerun draggable before-and-after comparison slider
    with zoom support inside an isolated HTML/CSS/JS component.
    """
    b = ensure_rgb(before_img)
    a = ensure_rgb(after_img)
    if b.shape != a.shape:
        a = cv2.resize(a, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_LINEAR)

    b64_before = _encode_png_b64(b)
    b64_after = _encode_png_b64(a)
    uid = f"cmp_{abs(hash((b.shape, zoom_pct, before_label, after_label))) % 100000}"

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      * {{ box-sizing: border-box; user-select: none; -webkit-user-select: none; }}
      body {{
        margin: 0;
        padding: 0;
        background: #090c10;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        display: flex;
        justify-content: center;
        align-items: center;
        min-height: {height_px}px;
        overflow: auto;
      }}
      .frame-wrap {{
        position: relative;
        width: min(100%, {int(720 * (zoom_pct / 100.0))}px);
        border-radius: 6px;
        overflow: hidden;
        border: 1px solid #30363d;
        cursor: ew-resize;
        background: #0d1117;
      }}
      .frame-wrap img.base {{
        display: block;
        width: 100%;
        height: auto;
      }}
      .overlay-before {{
        position: absolute;
        inset: 0;
        overflow: hidden;
        clip-path: inset(0 50% 0 0);
      }}
      .overlay-before img {{
        display: block;
        width: 100%;
        height: 100%;
        object-fit: cover;
      }}
      .divider {{
        position: absolute;
        top: 0;
        bottom: 0;
        left: 50%;
        width: 2px;
        background: #ffffff;
        box-shadow: 0 0 10px rgba(0,0,0,0.6);
        transform: translateX(-50%);
        pointer-events: none;
      }}
      .handle {{
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        width: 30px;
        height: 30px;
        border-radius: 50%;
        background: #161b22;
        border: 1.5px solid #e6edf3;
        color: #f0f6fc;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 12px;
        font-weight: 600;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.5);
        pointer-events: none;
      }}
      .pill {{
        position: absolute;
        top: 10px;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 10px;
        font-weight: 600;
        letter-spacing: 0.05em;
        background: rgba(13, 17, 23, 0.82);
        border: 1px solid #30363d;
        color: #e6edf3;
        pointer-events: none;
      }}
      .pill-left {{ left: 10px; }}
      .pill-right {{ right: 10px; color: #f0f6fc; }}
    </style>
    </head>
    <body>
      <div class="frame-wrap" id="{uid}">
        <img class="base" src="data:image/png;base64,{b64_after}" alt="Processed" draggable="false" />
        <div class="overlay-before" id="{uid}_ov">
          <img src="data:image/png;base64,{b64_before}" alt="Original" draggable="false" />
        </div>
        <div class="divider" id="{uid}_div"></div>
        <div class="handle" id="{uid}_hnd">&#8596;</div>
        <div class="pill pill-left">{before_label}</div>
        <div class="pill pill-right">{after_label}</div>
      </div>
      <script>
        (function() {{
          const wrap = document.getElementById("{uid}");
          const ov = document.getElementById("{uid}_ov");
          const div = document.getElementById("{uid}_div");
          const hnd = document.getElementById("{uid}_hnd");
          let active = false;

          function setPos(clientX) {{
            const rect = wrap.getBoundingClientRect();
            let pct = ((clientX - rect.left) / rect.width) * 100;
            pct = Math.max(2, Math.min(98, pct));
            ov.style.clipPath = `inset(0 ${{100 - pct}}% 0 0)`;
            div.style.left = pct + "%";
            hnd.style.left = pct + "%";
          }}

          wrap.addEventListener("pointerdown", (e) => {{
            active = true;
            wrap.setPointerCapture(e.pointerId);
            setPos(e.clientX);
          }});
          wrap.addEventListener("pointermove", (e) => {{
            if (active) setPos(e.clientX);
          }});
          wrap.addEventListener("pointerup", () => {{ active = false; }});
          wrap.addEventListener("pointercancel", () => {{ active = false; }});
        }})();
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=height_px + 12, scrolling=True)


def render_zoomable_image_panel(
    image: np.ndarray,
    label: str,
    badge_class: str = "canvas-badge-orig",
    zoom_pct: int = 100,
) -> None:
    """Render an image inside a dark studio frame respecting the current zoom percentage."""
    rgb = ensure_rgb(image)
    b64 = _encode_png_b64(rgb, max_dim=1400)
    h, w = rgb.shape[:2]
    max_w_css = "100%" if zoom_pct <= 100 else "none"
    st.markdown(
        f"""
        <div class="canvas-label-bar">
            <span class="{badge_class}">{label}</span>
            <span style="color:#64748b;">{w}×{h} · {zoom_pct}%</span>
        </div>
        <div class="canvas-viewport">
            <img src="data:image/png;base64,{b64}" style="width:{zoom_pct}%; max-width:{max_w_css}; border-radius:6px; display:inline-block;" />
        </div>
        """,
        unsafe_allow_html=True,
    )
