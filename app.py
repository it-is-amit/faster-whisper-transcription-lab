import gc, os, re, shutil, subprocess, sys
from pathlib import Path
import gradio as gr
from lyricsearch import LyricIndex, fmt
from srtalign import split_lines, build_srt

# Chalane ka tareeka:   start.bat par double-click   (ya:  python app.py)
# Folder: index\<part>.npy  aur  audio\<part>.mp3  ka naam EK JAISA hona chahiye.
BASE = Path(__file__).resolve().parent
INDEX_DIR = BASE / "index"
AUDIO_DIR = BASE / "audio"
CLIPS_DIR = BASE / "clips"
MAX_CLIP_SEC = 90

_state = {"part": None, "idx": None}


# ---------------------------------------------------------------- helpers
def list_parts():
    return sorted(p.stem for p in INDEX_DIR.glob("*.npy"))


def find_audio(part):
    for ext in (".mp3", ".MP3", ".wav", ".m4a", ".flac"):
        p = AUDIO_DIR / (part + ext)
        if p.exists():
            return p
    return None


def get_index(part):
    # ek samay mein ek hi part GPU mein rakhte hain
    if _state["part"] != part:
        _state["idx"] = None
        _state["part"] = None
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        _state["idx"] = LyricIndex(str(INDEX_DIR / (part + ".npy")))
        _state["part"] = part
    return _state["idx"]


def verdict(score):
    if score >= -2.0:
        return "✅ **Pakka mila**"
    if score >= -3.5:
        return "⚠️ **Mila, par sun ke check karo**"
    return "❌ **Shayad ye lyric is part mein hai hi nahi**"


def cut(audio, start, end, out):
    CLIPS_DIR.mkdir(exist_ok=True)
    try:
        subprocess.run(["ffmpeg", "-y", "-i", str(audio), "-ss", f"{start:.2f}", "-to", f"{end:.2f}",
                        "-c:a", "libmp3lame", "-q:a", "2", str(out)],
                       check=True, capture_output=True)
    except FileNotFoundError:
        raise RuntimeError("ffmpeg nahi mila (PATH mein nahi hai).")
    except subprocess.CalledProcessError as e:
        raise RuntimeError("ffmpeg error: " + e.stderr.decode(errors="ignore")[-300:])


def span_text(start, end):
    dur = end - start
    warn = "  ⚠️ 90 sec se zyada!" if dur > MAX_CLIP_SEC else ""
    return f"Clip: **{fmt(start)} - {fmt(end)}**  ({dur:.1f} sec){warn}"


def clip_base(part, start, name):
    """mp3 aur srt dono ka ek hi naam (bina extension)."""
    name = (name or "").strip()
    if not name:
        short = re.sub(r"[^\w\-]+", "_", part).strip("_")
        name = f"{short}_{int(start // 60)}m{int(start % 60):02d}s"
    name = re.sub(r'[\\/:*?"<>|]+', "_", name)
    for ext in (".mp3", ".srt"):
        if name.lower().endswith(ext):
            name = name[:-len(ext)]
    return name


def valid_range(start, end):
    return start is not None and end is not None and end > start


# ---------------------------------------------------------------- actions
def parse_time(txt):
    """'1:08:53' ya '68:53' ya '4133' -> seconds. Khaali ho to None."""
    txt = (txt or "").strip()
    if not txt:
        return None
    try:
        sec = 0.0
        for p in txt.split(":"):
            sec = sec * 60 + float(p)
        return sec
    except ValueError:
        return -1


def do_search(part, lyric, lead_in, tail, near=""):
    # outputs: result, start, end, player, info, win(state), srt_box, srt_info, srt_meta(state)
    empty = (None, None, None, "", None, "", "", None)
    if not part:
        return ("❗ Pehle part chuno.",) + empty
    if not lyric or not lyric.strip():
        return ("❗ Lyric paste karo.",) + empty
    center = parse_time(near)
    if center == -1:
        return ("❗ Time aise likho: 1:08:53 ya 68:53",) + empty
    if center is None:
        res = get_index(part).search(lyric)
    else:
        res = get_index(part).search_near(lyric, center)
    if res is None:
        return ("❗ Lyric samajh nahi aaya (akshar nahi mile).",) + empty
    score, s, e = res
    start = float(round(max(s - lead_in, 0), 1))   # numpy nahi, seedha Python float
    end = float(round(e + tail, 1))
    if center is None:
        msg = f"{verdict(score)}  \nGaana: {fmt(s)} - {fmt(e)}   |   score {score:.2f}"
    else:
        msg = (f"🕒 **Tere diye time ke aas-paas ka sabse achha match, sun ke check karo**  \n"
               f"Gaana: {fmt(s)} - {fmt(e)}   |   score {score:.2f}")
    return msg, start, end, None, "", {"s": float(s), "e": float(e)}, "", "", None


def do_preview(part, start, end):
    # outputs: player, info
    if start is None and end is None:
        return None, ""                              # abhi search hua hi nahi
    audio = find_audio(part) if part else None
    if audio is None:
        return None, f"❗ `audio\\{part}.mp3` nahi mili. Audio file ko audio folder mein isi naam se rakho."
    if not valid_range(start, end):
        return None, "❗ Start aur End sahi daalo (End, Start se bada hona chahiye)."
    out = CLIPS_DIR / "_preview.mp3"
    try:
        cut(audio, start, end, out)
    except RuntimeError as e:
        return None, f"❗ {e}"
    return str(out), span_text(start, end)


def do_srt(part, lyric, start, end, win):
    # outputs: srt_box, srt_info, srt_meta(state)
    if start is None and end is None:
        return "", "", None
    if not part or not lyric or not lyric.strip():
        return "", "❗ Part aur lyric chahiye.", None
    if not valid_range(start, end):
        return "", "❗ Start aur End sahi daalo.", None
    lines = split_lines(lyric)
    if not lines:
        return "", "❗ Lyric mein koi line nahi mili.", None
    ws, we = (win["s"], win["e"]) if win else (start, end)
    times = get_index(part).align_lines(lines, ws, we)
    if times is None:
        return "", "❗ Lines ka samay nahi nikal paya (window bahut chhoti hai ya lyric nahi mila).", None
    srt = build_srt(lines, times, start, end - start)
    info = (f"{len(lines)} lines mein se {srt.count('-->')} subtitle bane. "
            f"Samay clip ke shuru se naapa hua hai. Yahan edit kar sakte ho.")
    return srt, info, {"clip_start": float(start)}


def do_save_all(part, lyric, start, end, name, win, srt_text, srt_meta):
    # outputs: saved, srt_box, srt_meta(state)
    audio = find_audio(part) if part else None
    if audio is None:
        return f"❗ `audio\\{part}.mp3` nahi mili.", srt_text, srt_meta
    if not valid_range(start, end):
        return "❗ Pehle lyric dhundho (Start aur End sahi hone chahiye).", srt_text, srt_meta
    base = clip_base(part, start, name)
    try:
        cut(audio, start, end, CLIPS_DIR / (base + ".mp3"))
    except RuntimeError as e:
        return f"❗ {e}", srt_text, srt_meta
    msgs = [f"✅ Clip save hua: `clips\\{base}.mp3`  ({end - start:.1f} sec)"]

    fresh = bool(srt_text and srt_text.strip() and srt_meta and abs(srt_meta["clip_start"] - start) <= 0.05)
    if not fresh:                                    # SRT nahi bani thi, ya Start badal gaya
        srt_text, info, srt_meta = do_srt(part, lyric, start, end, win)
        if not srt_text:
            msgs.append(f"⚠️ SRT nahi ban paya. {info}")
            return "\n\n".join(msgs), srt_text, srt_meta
        msgs.append("(SRT clip ke naye Start ke hisaab se dobara banayi gayi)")
    (CLIPS_DIR / (base + ".srt")).write_text(srt_text.strip() + "\n", encoding="utf-8")
    msgs.append(f"✅ SRT save hui: `clips\\{base}.srt`")
    return "\n\n".join(msgs), srt_text, srt_meta


def free_gpu():
    _state["idx"] = None
    _state["part"] = None
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def do_add_part(file):
    """Naya part add karo: mp3 -> audio folder + index banao (index_audio2.py chalata hai).
    outputs: log, part dropdown"""
    if not file:
        yield "❗ Pehle mp3 file chuno.", gr.update()
        return
    src = Path(file if isinstance(file, str) else file.name)
    name = re.sub(r'[\\/:*?"<>|]+', "_", src.stem).strip()
    script = BASE / "index_audio2.py"
    if not name:
        yield "❗ File ka naam sahi nahi hai.", gr.update()
        return
    if not script.exists():
        yield "❗ index_audio2.py is folder mein nahi mili (app.py ke saath rakho).", gr.update()
        return
    if (INDEX_DIR / (name + ".npy")).exists():
        yield f"❗ `{name}` ka index pehle se bana hua hai. Naya part hai to file ka naam badal do.", gr.update()
        return
    AUDIO_DIR.mkdir(exist_ok=True)
    dest = AUDIO_DIR / (name + src.suffix.lower())
    shutil.copy2(src, dest)
    free_gpu()                                   # model ke liye GPU khaali karo
    log = [f"audio copy hua: audio\\{dest.name}", "index ban raha hai, isme kai minute lagenge. Is page ko band mat karna."]
    yield "\n".join(log), gr.update()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    try:
        proc = subprocess.Popen([sys.executable, "-u", str(script), str(dest)], cwd=str(BASE), env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")
    except Exception as e:
        yield f"❗ Index script chala nahi paya: {e}", gr.update()
        return
    for line in proc.stdout:
        line = line.strip()
        if line:
            log.append(line)
            yield "\n".join(log[-14:]), gr.update()
    proc.wait()
    if proc.returncode != 0 or not (INDEX_DIR / (name + ".npy")).exists():
        yield "❗ Index nahi ban paya. Neeche ka error dekho:\n" + "\n".join(log[-14:]), gr.update()
        return
    yield (f"✅ Part `{name}` add ho gaya. Ab upar Part list mein chun sakte ho.\n" + "\n".join(log[-3:]),
           gr.update(choices=list_parts(), value=name))


def nudge(val, delta):
    return round((val or 0) + delta, 1)


# ---------------------------------------------------------------- screen
import inspect

# Hamesha light look (browser dark mode ho tab bhi): ek baar ?__theme=light ke saath reload
FORCE_LIGHT_JS = """
() => {
  const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'light') {
    u.searchParams.set('__theme', 'light');
    window.location.replace(u);
  }
}
"""

try:
    THEME = gr.themes.Soft(primary_hue="blue", secondary_hue="sky", neutral_hue="slate").set(
        body_background_fill="#f3f8ff",
        block_background_fill="#ffffff",
        block_border_color="#d9e6fb",
        button_primary_background_fill="linear-gradient(90deg, #2563eb, #3b82f6)",
        button_primary_background_fill_hover="linear-gradient(90deg, #1d4ed8, #2563eb)",
        button_primary_text_color="#ffffff",
        input_background_fill="#f8fbff",
    )
except Exception:
    THEME = None

CSS = """
.gradio-container { max-width: 760px !important; margin: 0 auto !important; background: #f3f8ff !important; }
footer { display: none !important; }
.hero { text-align: center; padding: 6px 0 2px 0; }
.hero h2 { margin: 0 !important; color: #1e3a8a; font-size: 1.6em; }
.hero p { margin: 4px 0 0 0 !important; color: #64748b; font-size: 0.95em; }
.card { background: #ffffff !important; border: 1px solid #d9e6fb !important; border-radius: 16px !important;
        padding: 16px 20px !important; gap: 12px !important; box-shadow: 0 2px 10px rgba(37, 99, 235, 0.07); }
.card h4 { margin: 0 !important; color: #1e3a8a; font-size: 1.05em; }
.step { display: inline-block; background: #2563eb; color: #fff; width: 24px; height: 24px; line-height: 24px;
        text-align: center; border-radius: 50%; margin-right: 8px; font-size: 0.85em; }
.nudge-row, .save-row, .search-row { align-items: flex-end !important; gap: 8px !important; }
.hint p { margin: 0 !important; color: #64748b; font-size: 0.85em; }
.banner p { margin: 0 !important; font-size: 1.05em; color: #0f172a; }
.banner { background: #eff6ff; border-radius: 10px; padding: 2px 10px; }
button.primary { font-weight: 600 !important; border-radius: 10px !important; }
.tab-nav button { font-weight: 600 !important; }
"""

# Gradio ke naye version mein theme/css launch() mein jaate hain, purane mein Blocks() mein
try:
    _css_in_launch = "css" in inspect.signature(gr.Blocks.launch).parameters
except Exception:
    _css_in_launch = False
_style = {"css": CSS}
if THEME is not None:
    _style["theme"] = THEME

parts = list_parts()

try:
    _js_kw = {"js": FORCE_LIGHT_JS} if "js" in inspect.signature(gr.Blocks.__init__).parameters else {}
except Exception:
    _js_kw = {}

with gr.Blocks(title="Ramayan Lyric Finder", **_js_kw,
               **({} if _css_in_launch else _style)) as demo:
    gr.Markdown("## 🎵 Ramayan Lyric Finder\nLyric daalo, gaana dhundho, clip aur subtitle save karo",
                elem_classes="hero")
    win = gr.State(None)
    srt_meta = gr.State(None)

    with gr.Tabs():
        # ======================= TAB 1: lyric dhundho
        with gr.Tab("🔍 Lyric dhundho"):

            with gr.Column(elem_classes="card"):
                gr.Markdown('#### <span class="step">1</span> Part chuno aur lyric daalo')
                part = gr.Dropdown(choices=parts, value=parts[0] if parts else None, label="Part")
                lyric = gr.Textbox(
                    lines=4, label="Lyric",
                    placeholder="Lyric yahan paste karo.\nSubtitle ki har line alag banani ho to lyric alag-alag line mein likho.")
                near = gr.Textbox(label="Time pata hai? (zaroori nahi)",
                                  placeholder="jaise 1:08:53",
                                  info="Time likhoge to sirf uske aas-paas (±2 min) dhoondhega. Lyric na mile to ye try karo.")
                search_btn = gr.Button("🔍  Dhundho", variant="primary", size="lg")
                result = gr.Markdown(elem_classes="banner")

            with gr.Column(elem_classes="card"):
                gr.Markdown('#### <span class="step">2</span> Sun ke check karo')
                player = gr.Audio(label="Clip", type="filepath", interactive=False)
                with gr.Row(elem_classes="search-row"):
                    info = gr.Markdown(scale=3)
                    replay_btn = gr.Button("▶ Dobara sunao", size="sm", scale=1, min_width=110)
                gr.Markdown("Clip kam ya zyada kat gayi ho to Start / End ko ±0.5 sec se badlo. Clip apne aap dobara banegi.",
                            elem_classes="hint")
                with gr.Row(elem_classes="nudge-row"):
                    with gr.Column(scale=1, min_width=250):
                        with gr.Row(elem_classes="nudge-row"):
                            s_minus = gr.Button("−0.5", size="sm", min_width=50)
                            start = gr.Number(label="Start (sec)", precision=1, min_width=90)
                            s_plus = gr.Button("+0.5", size="sm", min_width=50)
                    with gr.Column(scale=1, min_width=250):
                        with gr.Row(elem_classes="nudge-row"):
                            e_minus = gr.Button("−0.5", size="sm", min_width=50)
                            end = gr.Number(label="End (sec)", precision=1, min_width=90)
                            e_plus = gr.Button("+0.5", size="sm", min_width=50)

            with gr.Column(elem_classes="card"):
                gr.Markdown('#### <span class="step">3</span> Save karo')
                with gr.Row(elem_classes="save-row"):
                    name = gr.Textbox(label="File ka naam (khaali chhodo to apne aap ban jayega)", scale=3, min_width=200)
                    save_btn = gr.Button("💾  Clip + SRT save karo", variant="primary", scale=2, min_width=170)
                saved = gr.Markdown(elem_classes="banner")

            with gr.Accordion("📝 Subtitles (SRT) dekho / edit karo", open=False):
                srt_box = gr.Textbox(lines=12, label="SRT", interactive=True)
                srt_info = gr.Markdown(elem_classes="hint")
                srt_btn = gr.Button("SRT dobara banao", size="sm")
            with gr.Accordion("⚙️ Settings", open=False):
                lead_in = gr.Slider(0, 5, value=2, step=0.5, label="Gaane se pehle kitna extra (sec)")
                tail = gr.Slider(0, 5, value=1, step=0.5, label="Gaane ke baad kitna extra (sec)")

        # ======================= TAB 2: naya part
        with gr.Tab("➕ Naya part add karo"):
            with gr.Column(elem_classes="card"):
                gr.Markdown('#### <span class="step">1</span> Naye part ki mp3 chuno')
                gr.Markdown("File ka naam hi part ka naam banega (jaise `Part 5.mp3` se **Part 5**).",
                            elem_classes="hint")
                new_file = gr.File(label="Part ki mp3", file_types=[".mp3", ".wav", ".m4a", ".flac"],
                                   type="filepath")
            with gr.Column(elem_classes="card"):
                gr.Markdown('#### <span class="step">2</span> Index banao')
                gr.Markdown("GPU pe kai minute lagte hain. Tab band mat karna.", elem_classes="hint")
                add_btn = gr.Button("➕  Part add karo aur index banao", variant="primary", size="lg")
                add_log = gr.Textbox(label="Progress", lines=8, interactive=False)

    # ---- wiring
    search_btn.click(do_search, [part, lyric, lead_in, tail, near],
                     [result, start, end, player, info, win, srt_box, srt_info, srt_meta]
                     ).then(do_preview, [part, start, end], [player, info]
                            ).then(do_srt, [part, lyric, start, end, win], [srt_box, srt_info, srt_meta])
    replay_btn.click(do_preview, [part, start, end], [player, info])
    srt_btn.click(do_srt, [part, lyric, start, end, win], [srt_box, srt_info, srt_meta])
    save_btn.click(do_save_all, [part, lyric, start, end, name, win, srt_box, srt_meta],
                   [saved, srt_box, srt_meta])
    for btn, field, delta in ((s_minus, start, -0.5), (s_plus, start, 0.5),
                              (e_minus, end, -0.5), (e_plus, end, 0.5)):
        btn.click(lambda v, d=delta: nudge(v, d), field, field
                  ).then(do_preview, [part, start, end], [player, info])
    add_btn.click(do_add_part, [new_file], [add_log, part])

if __name__ == "__main__":
    try:
        demo.queue()
    except Exception:
        pass
    demo.launch(inbrowser=True, **(_style if _css_in_launch else {}))