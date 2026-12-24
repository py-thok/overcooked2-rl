"""Build README demo highlight reel, per-level clips, and GIF preview.

Usage:
    python tools/video/build_demo_reel.py

Reads raw HUD evaluation videos under runs/video/ (untracked) and writes:
    assets/clips/<slug>.mp4      per-level highlight clips (title header + fades)
    assets/demo_highlights.mp4   concatenated reel of all clips
    assets/demo_highlights.gif   short GIF teaser for GitHub README
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
CLIPS_DIR = ASSETS / "clips"

W, H = 960, 798
BAR = 40
OUT_W, OUT_H = W, H + BAR
FPS = 30
FONT_BOLD = "C\\:/Windows/Fonts/arialbd.ttf"
FONT_REG = "C\\:/Windows/Fonts/arial.ttf"

# slug, source, start(s), duration(s), header label, preview start(s) within clip
CLIPS = [
    dict(
        slug="sushi_1_2",
        src=ASSETS / "demo_sushi_1_2.mp4",
        ss=0.0,
        dur=None,  # full clip
        label="Sushi 1-2   ·   Final +1216   ·   14 orders",
        preview=13.0,
        save=False,  # canonical file already lives at assets/demo_sushi_1_2.mp4
    ),
    dict(
        slug="sushi_1_1",
        src=ROOT / "runs/video/v414_refactored_15m/v414_r15m_t0_s_sushi_1_1_hud.mp4",
        ss=37.0,
        dur=11.0,
        label="Sushi 1-1   ·   Final +1296   ·   34 orders",
        preview=1.6,
        save=True,
    ),
    dict(
        slug="wizard_5_5",
        src=ROOT / "runs/video/v414_refactored_15m/v414_r15m_t2_s_wizard_5_5_hud.mp4",
        ss=73.0,
        dur=12.0,
        label="Wizard 5-5   ·   Final +345   ·   6 orders",
        preview=6.6,
        save=True,
    ),
    dict(
        slug="city_h2",
        src=ROOT / "runs/video/v414_refactored_15m/v414_r15m_t3_s_city_h2_hud.mp4",
        ss=86.0,
        dur=12.0,
        label="City H2   ·   Final +443   ·   6 orders",
        preview=7.4,
        save=True,
    ),
    dict(
        slug="mine_2_4",
        src=ROOT / "runs/video/v414_refactored_15m/v414_r15m_t1_s_mine_2_4_hud.mp4",
        ss=86.0,
        dur=12.0,
        label="Mine 2-4   ·   Final +251   ·   3 orders",
        preview=4.0,
        save=True,
    ),
    dict(
        slug="balloon_6_4",
        src=ROOT / "runs/video/v414_40m/v414_40m_s_balloon_6_4_hud.mp4",
        ss=46.0,
        dur=10.0,
        label="Balloon 6-4   ·   Final +340   ·   3 orders",
        preview=3.2,
        save=True,
    ),
    dict(
        slug="wizard_school_3_4",
        src=ROOT / "runs/video/v414_40m/v414_40m_s_wizard_school_3_4_hud.mp4",
        ss=25.0,
        dur=11.0,
        label="Wizard School 3-4   ·   Final +279   ·   3 orders",
        preview=6.6,
        save=True,
    ),
    dict(
        slug="city_h5",
        src=ROOT / "runs/video/v414_new1_60m/v414_new1_60m_s_city_h5_hud.mp4",
        ss=32.0,
        dur=12.0,
        label="City H5   ·   Final +257   ·   4 orders",
        preview=10.2,
        save=True,
    ),
    dict(
        slug="wizard_3_2",
        src=ROOT / "runs/video/v414_new1_60m/v414_new1_60m_s_wizard_3_2_hud.mp4",
        ss=68.0,
        dur=11.0,
        label="Wizard 3-2   ·   Final +193   ·   2 orders",
        preview=4.8,
        save=True,
    ),
]

PREVIEW_LEN = 1.8
GIF_WIDTH = 520
GIF_FPS = 8


def probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "csv=p=0", str(path),
        ],
        text=True,
    )
    return float(out.strip())


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def title_filter(label: str, width: int = OUT_W, fade: float = 0.3,
                 dur: float | None = None, scale: bool = True) -> str:
    """Scale/pad the HUD video, add a 40px title bar, and optional fades."""
    parts = []
    if scale:
        parts.append(f"scale={W}:{H}:flags=lanczos")
    parts.append(f"fps={FPS}")
    parts.append(f"pad={width}:{OUT_H}:0:{BAR}:color=0x0f1720")
    fs_title = 22 if width == OUT_W else round(22 * width / OUT_W)
    fs_right = 15 if width == OUT_W else round(15 * width / OUT_W)
    y_title = 9 if width == OUT_W else round(9 * width / OUT_W)
    y_right = 14 if width == OUT_W else round(14 * width / OUT_W)
    parts.append(
        f"drawtext=fontfile='{FONT_BOLD}':text='{label}':"
        f"fontcolor=white:fontsize={fs_title}:x=18:y={y_title}"
    )
    parts.append(
        f"drawtext=fontfile='{FONT_REG}':text='Overcooked! 2 Real-Game RL':"
        f"fontcolor=0x7dd3fc:fontsize={fs_right}:x=w-tw-18:y={y_right}"
    )
    if fade > 0 and dur is not None:
        parts.append(f"fade=t=in:st=0:d={fade}")
        parts.append(f"fade=t=out:st={max(dur - fade, 0):.3f}:d={fade}")
    return ",".join(parts)


def render_clip(src: Path, ss: float, dur: float, label: str, out: Path,
                crf: int = 24, preset: str = "slow") -> None:
    vf = title_filter(label, dur=dur, fade=0.3)
    run([
        "ffmpeg", "-v", "error", "-y",
        "-ss", f"{ss:.3f}", "-t", f"{dur:.3f}", "-i", str(src),
        "-vf", vf, "-an",
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-r", str(FPS),
        "-g", "60", "-keyint_min", "30", "-sc_threshold", "0",
        "-movflags", "+faststart", str(out),
    ])


def render_preview_snippet(src: Path, ss: float, dur: float, label: str,
                           out: Path) -> None:
    vf = title_filter(label, width=OUT_W, dur=dur, fade=0.12)
    # Render full quality first; downscale happens once in the GIF pass.
    run([
        "ffmpeg", "-v", "error", "-y",
        "-ss", f"{ss:.3f}", "-t", f"{dur:.3f}", "-i", str(src),
        "-vf", vf, "-an",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-r", str(FPS), str(out),
    ])


def concat_copy(parts: list[Path], out: Path, workdir: Path) -> None:
    lst = workdir / f"{out.stem}_list.txt"
    with open(lst, "w", encoding="utf-8") as f:
        for p in parts:
            f.write(f"file '{p.resolve().as_posix()}'\n")
    run([
        "ffmpeg", "-v", "error", "-y",
        "-f", "concat", "-safe", "0", "-i", str(lst),
        "-c", "copy", "-movflags", "+faststart", str(out),
    ])


def main() -> int:
    for c in CLIPS:
        if not c["src"].exists():
            print(f"[skip] missing source for {c['slug']}: {c['src']}", file=sys.stderr)
            return 1

    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="oc2_reel_"))
    try:
        reel_parts: list[Path] = []
        preview_parts: list[Path] = []

        for c in CLIPS:
            ss = float(c["ss"])
            dur = c["dur"] if c["dur"] is not None else probe_duration(c["src"]) - ss
            tmp_clip = tmp / f"{c['slug']}.mp4"
            render_clip(c["src"], ss, dur, c["label"], tmp_clip)
            reel_parts.append(tmp_clip)
            if c["save"]:
                shutil.copyfile(tmp_clip, CLIPS_DIR / f"{c['slug']}.mp4")

            pv_ss = ss + float(c["preview"])
            pv_dur = min(PREVIEW_LEN, dur - float(c["preview"]))
            pv = tmp / f"pv_{c['slug']}.mp4"
            render_preview_snippet(c["src"], pv_ss, pv_dur, c["label"], pv)
            preview_parts.append(pv)
            print(f"[clip] {c['slug']}: {dur:.2f}s  (preview @ {pv_ss:.1f}s)")

        reel = ASSETS / "demo_highlights.mp4"
        concat_copy(reel_parts, reel, tmp)
        print(f"[reel] {reel}  {probe_duration(reel):.2f}s  {reel.stat().st_size/1e6:.2f} MB")

        teaser = tmp / "teaser.mp4"
        concat_copy(preview_parts, teaser, tmp)
        gif = ASSETS / "demo_highlights.gif"
        gif_vf = (
            f"fps={GIF_FPS},scale={GIF_WIDTH}:-1:flags=lanczos,split[a][b];"
            "[a]palettegen=max_colors=128:stats_mode=diff[p];"
            "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
        )
        run(["ffmpeg", "-v", "error", "-y", "-i", str(teaser), "-vf", gif_vf,
             "-loop", "0", str(gif)])
        print(f"[gif ] {gif}  {gif.stat().st_size/1e6:.2f} MB")

        for p in sorted(CLIPS_DIR.glob("*.mp4")):
            print(f"[saved] {p.relative_to(ROOT)}  {p.stat().st_size/1e6:.2f} MB")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
