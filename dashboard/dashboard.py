"""
GreenCorridor dashboard (Streamlit)
===================================

    python -m streamlit run dashboard/dashboard.py

1. Choose the four approach videos (upload, or use the project videos).
2. Start: the dashboard launches main.py in the background. Its terminal
   output goes to output/logs/dashboard_console.txt, so the terminal
   stays clean.
3. "System Status" shows the live workflow, the four cameras, the
   emergency, the ESP32 traffic lights and a clean event timeline, read
   from output/live_status.json (written by main.py twice per second).

The dashboard never makes traffic decisions itself.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st  # noqa: E402

from config import config as cfg  # noqa: E402
from utils.file_manager import FileManager  # noqa: E402

STATUS_FILE = ROOT_DIR / cfg.LIVE_STATUS_FILE
STOP_FILE = ROOT_DIR / cfg.STOP_REQUEST_FILE
LIVE_VIEW = ROOT_DIR / cfg.LIVE_VIEW_FILE
CONSOLE_FILE = ROOT_DIR / cfg.LOG_DIR / "dashboard_console.txt"

st.set_page_config(page_title="GreenCorridor", page_icon="🚑", layout="wide")

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
st.markdown("""
<style>
.hero {background: linear-gradient(135deg,#0f2027 0%,#203a43 50%,#2c5364 100%);
       border-radius:16px;padding:1.6rem 1.8rem;margin-bottom:1.2rem;}
.hero h1 {font-size:1.9rem;font-weight:800;margin:0;color:#fff;}
.hero p {color:#b8c2cc;margin:.35rem 0 0 0;}
.card {border:1px solid rgba(128,128,128,.25);border-radius:12px;padding:.8rem 1rem;
       margin-bottom:.6rem;background:rgba(128,128,128,.06);}
.card h4 {margin:0 0 .35rem 0;font-size:1rem;}
.muted {color:#8a939c;font-size:.85rem;}
.pill {display:inline-block;padding:.15rem .6rem;border-radius:999px;font-size:.8rem;
       font-weight:600;margin-right:.35rem;border:1px solid transparent;}
.p-ok {background:rgba(55,201,119,.15);color:#1f9d5a;border-color:rgba(55,201,119,.4);}
.p-warn {background:rgba(255,193,7,.15);color:#b8860b;border-color:rgba(255,193,7,.45);}
.p-bad {background:rgba(255,75,75,.15);color:#d33;border-color:rgba(255,75,75,.45);}
.p-info {background:rgba(75,159,255,.15);color:#2a78d6;border-color:rgba(75,159,255,.45);}
.step {border-radius:10px;padding:.55rem .7rem;margin-bottom:.4rem;border-left:5px solid #999;
       background:rgba(128,128,128,.06);}
.step b {font-size:.92rem;}
.step .d {font-size:.8rem;color:#8a939c;}
.s-done {border-left-color:#37c977;} .s-active {border-left-color:#4b9fff;background:rgba(75,159,255,.10);}
.s-warn {border-left-color:#ffc107;} .s-pending {border-left-color:#aaa;opacity:.65;}
.s-skipped {border-left-color:#37c977;opacity:.85;}
.signal {display:inline-flex;flex-direction:column;align-items:center;gap:6px;background:#1d1d1d;
         border-radius:12px;padding:10px 12px;}
.lamp {width:26px;height:26px;border-radius:50%;background:#3a3a3a;}
.lamp.R {background:#ff3b30;box-shadow:0 0 12px #ff3b30;}
.lamp.Y {background:#ffcc00;box-shadow:0 0 12px #ffcc00;}
.lamp.G {background:#34c759;box-shadow:0 0 12px #34c759;}
.sig-name {color:#ddd;font-size:.8rem;font-weight:700;margin-top:4px;}
.ev {font-size:.86rem;padding:.25rem 0;border-bottom:1px solid rgba(128,128,128,.15);}
.ev .t {color:#8a939c;font-family:monospace;margin-right:.5rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>🚑 GreenCorridor — Emergency Vehicle Priority</h1>
<p>Four approach cameras → YOLOv8 + beacon lights + YAMNet siren → USB → ESP32 traffic lights + OLED</p>
</div>
""", unsafe_allow_html=True)

DIRECTIONS = list(cfg.DIRECTIONS)          # NORTH SOUTH EAST WEST
ICONS = {"NORTH": "⬆️", "SOUTH": "⬇️", "EAST": "➡️", "WEST": "⬅️"}


# ---------------------------------------------------------------------------
# Process helpers
# ---------------------------------------------------------------------------
def process_running():
    proc = st.session_state.get("proc")
    return proc is not None and proc.poll() is None


def start_pipeline(video_paths, port, show_window, use_audio):
    STOP_FILE.unlink(missing_ok=True)
    STATUS_FILE.unlink(missing_ok=True)
    LIVE_VIEW.unlink(missing_ok=True)
    command = [sys.executable, str(ROOT_DIR / "main.py"), "--quiet"]
    for direction, path in video_paths.items():
        command += [f"--{direction.lower()}", str(path)]
    if port:
        command += ["--port", port]
    if not show_window:
        command.append("--no-display")
    if not use_audio:
        command.append("--no-audio")
    CONSOLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    console = open(CONSOLE_FILE, "w", encoding="utf-8")
    st.session_state["proc"] = subprocess.Popen(
        command, cwd=str(ROOT_DIR), stdout=console, stderr=subprocess.STDOUT)
    st.session_state["started"] = time.time()


def request_stop():
    STOP_FILE.parent.mkdir(parents=True, exist_ok=True)
    STOP_FILE.write_text("stop")


def read_status():
    try:
        return json.loads(STATUS_FILE.read_text())
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 1. Inputs
# ---------------------------------------------------------------------------
st.markdown("#### 📹 Approach camera videos")
use_project = st.toggle(
    "Use the project videos from config (input/north.mp4, south.mp4, east.mp4, west.mp4)",
    value=False)

video_paths, missing = {}, []
if use_project:
    cols = st.columns(4)
    for col, d in zip(cols, DIRECTIONS):
        src = cfg.CAMERA_STREAMS[d]
        path = ROOT_DIR / src if isinstance(src, str) else src
        with col:
            ok = isinstance(path, Path) and path.exists()
            st.markdown(f"**{ICONS[d]} {d}**  \n`{src}`  \n"
                        + ("✅ found" if ok else "❌ not found"))
            if ok:
                st.video(str(path))
        if ok:
            video_paths[d] = path
        else:
            missing.append(d)
else:
    cols = st.columns(4)
    for col, d in zip(cols, DIRECTIONS):
        with col:
            up = st.file_uploader(f"{ICONS[d]} {d}", type=["mp4", "avi", "mov"], key=f"up_{d}")
            if up is not None:
                st.video(up)                       # preview of the uploaded video
                key = f"saved_{d}_{up.name}_{up.size}"
                if key not in st.session_state:
                    st.session_state[key] = FileManager.save_uploaded_file(up)
                video_paths[d] = st.session_state[key]
            else:
                missing.append(d)

st.caption("Each video only says which approach it is. Put the ambulance in any of them — "
           "the system finds the direction by itself.")

c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.2])
with c1:
    default_port = "" if str(cfg.ESP32_PORT).upper() == "AUTO" else str(cfg.ESP32_PORT)
    port = st.text_input("ESP32 COM port", value=default_port, placeholder="COM3 (empty = AUTO)")
with c2:
    show_window = st.checkbox("Show video window", value=True)
with c3:
    use_audio = st.checkbox("YAMNet siren (audio)", value=True)
with c4:
    st.write("")
    running = process_running()
    if running:
        if st.button("⏹ Stop", use_container_width=True):
            request_stop()
            st.toast("Stop requested - finishing safely ...")
    else:
        if st.button("🚀 Start analysis", use_container_width=True, type="primary"):
            if missing:
                st.error(f"Missing videos: {', '.join(missing)}")
            else:
                start_pipeline(video_paths, port.strip(), show_window, use_audio)
                st.toast("GreenCorridor started")
                st.rerun()

st.info("Close the Arduino Serial Monitor before starting — only one program can use the COM port.",
        icon="ℹ️")

# ---------------------------------------------------------------------------
# 2. System status (auto refresh)
# ---------------------------------------------------------------------------
STEP_TITLES = [
    ("model", "1. Load YOLOv8 vehicle model"),
    ("audio", "2. Load YAMNet siren model"),
    ("esp32", "3. Connect ESP32 (USB serial)"),
    ("monitoring", "4. Monitor all 4 cameras"),
    ("confirmed", "5. Ambulance confirmed (0.70 × 3 frames)"),
    ("transition", "6. Current green → YELLOW 12 s → ALL RED"),
    ("green", "7. Ambulance direction GREEN"),
    ("clearance", "8. Clearance: out of view + siren quiet 3 s"),
    ("normal", "9. Back to NORMAL traffic"),
]
STATE_ICON = {"done": "✅", "active": "🔄", "warn": "⚠️", "pending": "⏳", "skipped": "⏭️"}
EVENT_ICON = {"setup": "⚙️", "audio": "🎧", "warn": "⚠️", "error": "❌", "command": "📤",
              "siren": "🔊", "emergency": "🚑", "done": "✅", "queue": "🕒", "clearance": "🔍",
              "esp32": "🚦", "stream": "🎞️", "run": "▶️"}


def pill(text, kind):
    return f'<span class="pill p-{kind}">{text}</span>'


def signal_html(name, colour):
    lamps = ""
    for c, code in (("RED", "R"), ("YELLOW", "Y"), ("GREEN", "G")):
        lamps += f'<div class="lamp {code if colour == c else ""}"></div>'
    return f'<div class="signal">{lamps}<div class="sig-name">{name}</div></div>'


def render_status():
    s = read_status()
    running_now = process_running()
    if s is None:
        st.markdown('<div class="card muted">Not started yet. Choose the videos and press '
                    '<b>Start analysis</b>.</div>', unsafe_allow_html=True)
        return

    # --- header pills --------------------------------------------------
    rs = s.get("run_state", "?")
    rs_kind = {"running": "info", "finishing": "info", "finished": "ok", "error": "bad"}.get(rs, "warn")
    esp = s.get("esp32", {})
    esp_pill = pill(f"ESP32 {esp.get('port')}", "ok") if esp.get("connected") else pill("ESP32 DRY-RUN", "warn")
    audio_state = s["steps"].get("audio")
    audio_pill = pill("YAMNet ON", "ok") if audio_state == "done" else pill("YAMNet OFF", "warn")
    emergency = s.get("emergency")
    em_pill = pill(f"🚑 EMERGENCY {emergency['direction']}", "bad") if emergency else pill("Normal traffic", "ok")
    st.markdown(pill(rs.upper(), rs_kind) + esp_pill + audio_pill + em_pill
                + f'<span class="muted"> &nbsp; run time {s.get("elapsed_s", 0):.0f}s · '
                  f'video time {s.get("stream_time_s", 0):.1f}s</span>',
                unsafe_allow_html=True)
    st.write("")

    # --- live annotated camera view --------------------------------------
    st.markdown("##### Live camera view (detections)")
    if LIVE_VIEW.exists():
        try:
            st.image(LIVE_VIEW.read_bytes(),
                     caption="red box = emergency vehicle · yellow = beacon evidence · "
                             "green = normal vehicle · header: confirmation x/3 and siren score")
        except OSError:
            pass
    else:
        st.caption("The live view appears here once the analysis is running.")

    left, right = st.columns([1, 1.35])

    # --- workflow ------------------------------------------------------
    with left:
        st.markdown("##### Workflow")
        for key, title in STEP_TITLES:
            state = s["steps"].get(key, "pending")
            detail = s.get("details", {}).get(key, "")
            st.markdown(f'<div class="step s-{state}">{STATE_ICON.get(state, "")} <b>{title}</b>'
                        f'<div class="d">{detail}</div></div>', unsafe_allow_html=True)

    with right:
        # --- traffic lights ---------------------------------------------
        st.markdown("##### Traffic lights (reported by ESP32)")
        lights = s.get("lights", {})
        order = ["NORTH", "EAST", "SOUTH", "WEST"]
        html = '<div style="display:flex;gap:14px;flex-wrap:wrap">'
        html += "".join(signal_html(d, lights.get(d)) for d in order) + "</div>"
        st.markdown(html, unsafe_allow_html=True)
        state = esp.get("state")
        if state:
            st.caption(f"ESP32 state: **{state}** {esp.get('state_dir') or ''}")
        elif not esp.get("connected"):
            st.caption("No ESP32 connected — lights are not reported in dry-run.")

        # --- emergency --------------------------------------------------
        st.markdown("##### Emergency")
        if emergency:
            siren = "n/a" if emergency.get("siren") is None else f"{emergency['siren']:.2f}"
            hold = " · green held by siren" if emergency.get("siren_hold") else ""
            green = "" if emergency.get("green_for_s") is None else f" · green for {emergency['green_for_s']:.0f}s"
            st.markdown(
                f'<div class="card"><h4>🚑 {emergency["direction"]} — {emergency["stage"]}</h4>'
                f'confidence <b>{emergency["confidence"]:.2f}</b> = vehicle {emergency["vehicle"]:.2f} · '
                f'lights {emergency["lights"]:.2f} · siren {siren}'
                f'<div class="muted">confirmed at video time {emergency["confirmed_at"]:.1f}s{green}{hold}</div></div>',
                unsafe_allow_html=True)
        else:
            st.markdown('<div class="card muted">No active emergency.</div>', unsafe_allow_html=True)
        if s.get("pending"):
            st.markdown(f'<div class="card">🕒 Waiting (first-detected-first-served): '
                        f'<b>{", ".join(s["pending"])}</b></div>', unsafe_allow_html=True)
        for c in s.get("completed", []):
            green = "" if c.get("green_s") is None else f", green {c['green_s']:.1f}s"
            st.markdown(f'<div class="card">✅ {c["direction"]} served — {c["reason"]}'
                        f' (confidence {c["confidence"]:.2f}{green})</div>', unsafe_allow_html=True)

    # --- cameras ------------------------------------------------------------
    st.markdown("##### Cameras")
    cols = st.columns(4)
    streams = s.get("streams", {})
    sources = s.get("sources", {})
    for col, d in zip(cols, DIRECTIONS):
        info = streams.get(d)
        with col:
            is_em = emergency and emergency["direction"] == d
            head = f"{ICONS[d]} **{d}**" + ("  🚑" if is_em else "")
            st.markdown(head)
            st.caption(sources.get(d, ""))
            if not info:
                st.caption("waiting ...")
                continue
            st.progress(info["confirm"] / info["required"],
                        text=f"confirmation {info['confirm']}/{info['required']}")
            if info["siren"] is None:
                st.caption("🔇 no audio in this video")
            else:
                label = f" ({info['siren_label']})" if info.get("siren_on") and info.get("siren_label") else ""
                st.progress(min(1.0, info["siren"]),
                            text=f"{'🔊' if info['siren_on'] else '🔈'} siren {info['siren']:.2f}{label}")
            st.caption(f"{'⏹ ended' if info['ended'] else '▶ monitoring'} · "
                       f"{info['frames']} frames analysed · best score {info['best_emergency']:.2f}")

    # --- timeline -------------------------------------------------------------
    st.markdown("##### Event timeline")
    events = list(reversed(s.get("events", [])))[:25]
    if not events:
        st.caption("No events yet.")
    html = ""
    for e in events:
        html += (f'<div class="ev"><span class="t">{e["t"]:7.1f}s</span>'
                 f'{EVENT_ICON.get(e["kind"], "•")} {e["text"]}</div>')
    st.markdown(html, unsafe_allow_html=True)

    with st.expander("Full log file"):
        log_file = s.get("log_file")
        if log_file and Path(log_file).exists():
            st.code("\n".join(Path(log_file).read_text(encoding="utf-8", errors="replace")
                               .splitlines()[-80:]), language=None)
        else:
            st.caption("log not available")
        if CONSOLE_FILE.exists():
            st.caption(f"Raw console output (TensorFlow messages etc.): {CONSOLE_FILE}")

    if not running_now and rs in ("running", "finishing", "starting"):
        st.warning("The analysis process is not running any more. Check the full log.")


st.markdown("#### 📊 System Status")
if hasattr(st, "fragment"):
    @st.fragment(run_every=1.0)
    def live_status():
        render_status()
    live_status()
else:                                      # very old Streamlit: manual refresh
    render_status()
    if process_running():
        time.sleep(1.0)
        st.rerun()
