#!/usr/bin/env python3
"""Overlay the hand-drawn white dancing doodle person (#我的脑袋住着一座游乐园)
onto any user-supplied photo or video.

Supports both static images and arbitrary-duration/FPS videos, with optional
full-width white ground line, adaptive contrast shadow, color customization,
and reference/original/mixed/muted audio modes.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

SKILL_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = SKILL_DIR / "assets"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".jfif"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".flv", ".wmv", ".ts", ".mts", ".gif"}


def find_ffmpeg() -> str:
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass

    env_ff = os.environ.get("FFMPEG_BINARY") or os.environ.get("IMAGEIO_FFMPEG_EXE")
    if env_ff and os.path.isfile(env_ff):
        return env_ff

    which_ff = shutil.which("ffmpeg")
    if which_ff:
        return which_ff

    # Fallback: look for sibling project virtualenvs containing imageio_ffmpeg
    repo_root = SKILL_DIR.parent.parent.parent
    for pattern in (
        str(repo_root / ".venv*" / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries" / "ffmpeg*"),
        str(repo_root / ".venv*" / "lib" / "python*" / "site-packages" / "imageio_ffmpeg" / "binaries" / "ffmpeg*"),
    ):
        matches = sorted(glob.glob(pattern))
        for m in matches:
            if os.path.isfile(m):
                return m

    raise FileNotFoundError(
        "FFmpeg binary not found. Install imageio-ffmpeg (`pip install imageio-ffmpeg`) or ffmpeg on PATH."
    )


def detect_media_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        # Check if GIF is static (1 frame) or animated
        if ext == ".gif":
            try:
                with Image.open(path) as im:
                    if getattr(im, "n_frames", 1) <= 1:
                        return "image"
            except Exception:
                pass
        return "video"
    # Fallback: try opening as PIL image
    try:
        with Image.open(path) as im:
            im.verify()
        return "image"
    except Exception:
        return "video"


def parse_hex_color(color_str: str) -> Tuple[int, int, int]:
    s = color_str.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"Invalid hex color: {color_str!r}. Expected #RRGGBB.")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def parse_aspect(aspect: str) -> Optional[Tuple[int, int]]:
    a = aspect.strip().lower()
    if a in ("", "original", "auto", "keep"):
        return None
    m = re.match(r"^(\d+)\s*[:x/]\s*(\d+)$", a)
    if not m:
        raise ValueError(f"Invalid --aspect value: {aspect!r}. Use original, 9:16, 3:4, 1:1, or 16:9.")
    return int(m.group(1)), int(m.group(2))


def compute_target_geometry(
    src_w: int,
    src_h: int,
    aspect: Optional[Tuple[int, int]],
    max_size: int,
) -> Tuple[int, int, int, int, int, int]:
    """Return (crop_x, crop_y, crop_w, crop_h, out_w, out_h) with even out_w/out_h."""
    crop_x, crop_y, crop_w, crop_h = 0, 0, src_w, src_h
    if aspect is not None:
        aw, ah = aspect
        target_ratio = aw / ah
        src_ratio = src_w / src_h
        if src_ratio > target_ratio:
            crop_w = int(round(src_h * target_ratio))
            crop_x = max(0, (src_w - crop_w) // 2)
        else:
            crop_h = int(round(src_w / target_ratio))
            crop_y = max(0, (src_h - crop_h) // 2)

    out_w, out_h = crop_w, crop_h
    if max_size and max_size > 0 and max(out_w, out_h) > max_size:
        scale = max_size / float(max(out_w, out_h))
        out_w = int(round(out_w * scale))
        out_h = int(round(out_h * scale))

    # Enforce even dimensions >= 64 for H.264 yuv420p
    out_w = max(64, (out_w // 2) * 2)
    out_h = max(64, (out_h // 2) * 2)
    return crop_x, crop_y, crop_w, crop_h, out_w, out_h


def probe_media_with_ffmpeg(ffmpeg: str, path: Path) -> dict:
    """Probe video dimensions (post-autorotation), fps, duration, and audio presence using ffmpeg only."""
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-i",
        str(path),
        "-vframes",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stderr_text = proc.stderr.decode("utf-8", errors="replace")

    w, h = 0, 0
    if proc.stdout:
        with Image.open(io.BytesIO(proc.stdout)) as im:
            w, h = im.size
    if w == 0 or h == 0:
        # Parse from stderr fallback
        m_dim = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})", stderr_text)
        if m_dim:
            w, h = int(m_dim.group(1)), int(m_dim.group(2))
        else:
            raise RuntimeError(f"Could not read video dimensions from {path}.\n{stderr_text[-800:]}")

    dur = 0.0
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr_text)
    if m_dur:
        dur = int(m_dur.group(1)) * 3600.0 + int(m_dur.group(2)) * 60.0 + float(m_dur.group(3))

    fps = 30.0
    m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", stderr_text)
    if m_fps:
        fps = float(m_fps.group(1))
    else:
        m_tbr = re.search(r"(\d+(?:\.\d+)?)\s*tbr", stderr_text)
        if m_tbr:
            fps = float(m_tbr.group(1))
    fps = max(1.0, min(120.0, fps))

    has_audio = bool(re.search(r"Stream #\d+:\d+.*?Audio:", stderr_text))
    return {"width": w, "height": h, "duration": dur, "fps": fps, "has_audio": has_audio}


def probe_audio_duration(ffmpeg: str, path: Path) -> float:
    proc = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    text = proc.stderr.decode("utf-8", errors="replace")
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if m_dur:
        return int(m_dur.group(1)) * 3600.0 + int(m_dur.group(2)) * 60.0 + float(m_dur.group(3))
    return 0.0


def resize_alpha_sharp(alpha_u8: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize single-channel uint8 alpha with edge-preserving sharpness for upscaling."""
    src_h, src_w = alpha_u8.shape
    scale_ratio = target_h / float(src_h)
    interp = cv2.INTER_AREA if scale_ratio < 0.95 else cv2.INTER_CUBIC
    resized = cv2.resize(alpha_u8.astype(np.float32) / 255.0, (target_w, target_h), interpolation=interp)
    resized = np.clip(resized, 0.0, 1.0)
    if scale_ratio > 1.12:
        # Gentle edge slope restoration keeps hand-drawn white strokes razor-sharp at 1080p/4K
        k = 1.0 + 0.62 * min(scale_ratio - 1.0, 2.2)
        resized = np.clip((resized - 0.5) * k + 0.5, 0.0, 1.0)
    return resized


def compute_placement(
    frame_w: int,
    frame_h: int,
    sprite_w: int,
    sprite_h: int,
    x_norm: float,
    y_norm: float,
    anchor: str,
) -> Tuple[int, int, int]:
    """Return (left_x, top_y, feet_y) in pixel coordinates."""
    cx = int(round(x_norm * frame_w))
    ay = int(round(y_norm * frame_h))
    left_x = cx - sprite_w // 2
    if anchor == "bottom-center":
        top_y = ay - sprite_h
        feet_y = ay
    elif anchor == "top-center":
        top_y = ay
        feet_y = ay + sprite_h
    else:  # center
        top_y = ay - sprite_h // 2
        feet_y = top_y + sprite_h
    return left_x, top_y, feet_y


def sample_region_luma(rgb_frame: np.ndarray, left_x: int, top_y: int, w: int, h: int) -> float:
    fh, fw = rgb_frame.shape[:2]
    x0 = max(0, left_x)
    y0 = max(0, top_y)
    x1 = min(fw, left_x + w)
    y1 = min(fh, top_y + h)
    if x1 <= x0 or y1 <= y0:
        return 128.0
    patch = rgb_frame[y0:y1, x0:x1].astype(np.float32)
    luma = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
    return float(np.mean(luma))


def draw_ground_line(
    frame: np.ndarray,
    feet_y: int,
    center_x: int,
    line_width_norm: float,
    thickness_px: float,
    color_rgb: Tuple[int, int, int],
    opacity: float,
    shadow_strength: float,
) -> None:
    """Blend a crisp subpixel-antialiased horizontal white stage line right under the dancer's feet."""
    fh, fw = frame.shape[:2]
    if feet_y < -4 or feet_y > fh + 4 or thickness_px <= 0.0 or opacity <= 0.0:
        return

    half_t = thickness_px / 2.0
    # Center line right at feet_y + half_t so top of line meets bottom of feet cleanly
    cy = float(feet_y) + half_t * 0.55
    pad = int(math.ceil(half_t + (6 if shadow_strength > 0 else 2)))
    y0 = max(0, int(math.floor(cy - pad)))
    y1 = min(fh, int(math.ceil(cy + pad)) + 1)
    if y1 <= y0:
        return

    ys = np.arange(y0, y1, dtype=np.float32)
    # Anti-aliased 1D vertical profile matching the 2px white line in reference video
    dist = np.abs(ys - cy)
    line_a_y = np.clip(half_t + 0.5 - dist, 0.0, 1.0) * opacity

    # Horizontal span with optional soft taper when line_width_norm < 1.0
    if line_width_norm >= 0.999:
        x0, x1 = 0, fw
        line_a_x = np.ones((fw,), dtype=np.float32)
    else:
        span = max(8.0, line_width_norm * fw)
        x0 = max(0, int(math.floor(center_x - span / 2.0)))
        x1 = min(fw, int(math.ceil(center_x + span / 2.0)))
        if x1 <= x0:
            return
        xs = np.arange(x0, x1, dtype=np.float32)
        taper = min(24.0, (x1 - x0) * 0.12)
        edge_d = np.minimum(xs - x0, (x1 - 1) - xs)
        line_a_x = np.clip(edge_d / max(1.0, taper), 0.0, 1.0)

    roi = frame[y0:y1, x0:x1].astype(np.float32)

    if shadow_strength > 0.001:
        sh_y = np.exp(-0.5 * ((ys - (cy + 1.2)) / max(1.5, thickness_px * 0.95)) ** 2) * shadow_strength * opacity
        sh_mask = (sh_y[:, None] * line_a_x[None, :])[:, :, None]
        roi *= 1.0 - sh_mask

    mask = (line_a_y[:, None] * line_a_x[None, :])[:, :, None]
    col = np.array(color_rgb, dtype=np.float32)[None, None, :]
    roi = roi * (1.0 - mask) + col * mask
    frame[y0:y1, x0:x1] = np.clip(np.round(roi), 0, 255).astype(np.uint8)


def blend_sprite(
    frame: np.ndarray,
    alpha_f: np.ndarray,
    shadow_f: Optional[np.ndarray],
    left_x: int,
    top_y: int,
    color_rgb: Tuple[int, int, int],
    opacity: float,
    shadow_strength: float,
) -> None:
    """In-place fast ROI alpha composite of a doodle frame onto an RGB uint8 frame."""
    fh, fw = frame.shape[:2]
    sh, sw = alpha_f.shape

    dst_x0 = max(0, left_x)
    dst_y0 = max(0, top_y)
    dst_x1 = min(fw, left_x + sw)
    dst_y1 = min(fh, top_y + sh)
    if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
        return

    src_x0 = dst_x0 - left_x
    src_y0 = dst_y0 - top_y
    src_x1 = src_x0 + (dst_x1 - dst_x0)
    src_y1 = src_y0 + (dst_y1 - dst_y0)

    roi = frame[dst_y0:dst_y1, dst_x0:dst_x1].astype(np.float32)

    if shadow_f is not None and shadow_strength > 0.001:
        sh_patch = shadow_f[src_y0:src_y1, src_x0:src_x1]
        sh_a = (sh_patch * (shadow_strength * opacity))[:, :, None]
        roi *= 1.0 - sh_a

    a_patch = (alpha_f[src_y0:src_y1, src_x0:src_x1] * opacity)[:, :, None]
    col = np.array(color_rgb, dtype=np.float32)[None, None, :]
    roi = roi * (1.0 - a_patch) + col * a_patch
    frame[dst_y0:dst_y1, dst_x0:dst_x1] = np.clip(np.round(roi), 0, 255).astype(np.uint8)


def mux_audio(
    ffmpeg: str,
    video_only_mp4: Path,
    final_mp4: Path,
    actual_duration: float,
    audio_mode: str,
    input_path: Path,
    input_has_audio: bool,
    ref_audio_path: Path,
    soundtrack_override: Optional[Path],
    bgm_volume: float,
) -> str:
    """Mux audio onto video_only_mp4 and return the resolved audio mode string."""
    chosen_bgm = soundtrack_override if soundtrack_override is not None else ref_audio_path
    mode = audio_mode.lower()
    if soundtrack_override is not None and mode == "reference":
        mode = "soundtrack"

    if mode == "mute":
        shutil.move(str(video_only_mp4), str(final_mp4))
        return "mute"

    if mode == "original":
        if not input_has_audio:
            shutil.move(str(video_only_mp4), str(final_mp4))
            return "mute (input has no audio)"
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_only_mp4),
            "-i",
            str(input_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            f"{actual_duration:.4f}",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ]
        subprocess.run(cmd, check=True)
        video_only_mp4.unlink(missing_ok=True)
        return "original"

    if mode == "mix" and input_has_audio and chosen_bgm.is_file():
        fade_st = max(0.0, actual_duration - 0.35)
        fc = (
            f"[1:a]aresample=44100,volume=1.0[a0];"
            f"[2:a]aresample=44100,volume={bgm_volume:.3f},atrim=0:{actual_duration:.4f},"
            f"afade=t=out:st={fade_st:.4f}:d=0.35[a1];"
            f"[a0][a1]amix=inputs=2:duration=first:dropout_transition=2[aout]"
        )
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_only_mp4),
            "-i",
            str(input_path),
            "-stream_loop",
            "-1",
            "-i",
            str(chosen_bgm),
            "-filter_complex",
            fc,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            f"{actual_duration:.4f}",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ]
        subprocess.run(cmd, check=True)
        video_only_mp4.unlink(missing_ok=True)
        return "mix"

    # Default: reference / soundtrack (also fallback if mix requested on image/silent video)
    if not chosen_bgm.is_file():
        shutil.move(str(video_only_mp4), str(final_mp4))
        return "mute (missing audio asset)"

    bgm_dur = probe_audio_duration(ffmpeg, chosen_bgm)
    use_stream_copy = (
        soundtrack_override is None
        and chosen_bgm.suffix.lower() == ".m4a"
        and abs(bgm_volume - 1.0) < 0.01
        and bgm_dur > 0
        and abs(actual_duration - bgm_dur) <= 0.25
    )

    if use_stream_copy:
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_only_mp4),
            "-i",
            str(chosen_bgm),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ]
    else:
        need_loop = bgm_dur > 0 and actual_duration > bgm_dur + 0.15
        fade_st = max(0.0, actual_duration - 0.35)
        af = f"volume={bgm_volume:.3f},atrim=0:{actual_duration:.4f}"
        if actual_duration < bgm_dur - 0.25 or need_loop:
            af += f",afade=t=out:st={fade_st:.4f}:d=0.35"
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_only_mp4),
        ]
        if need_loop:
            cmd += ["-stream_loop", "-1"]
        cmd += [
            "-i",
            str(chosen_bgm),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-af",
            af,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            f"{actual_duration:.4f}",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ]

    subprocess.run(cmd, check=True)
    video_only_mp4.unlink(missing_ok=True)
    return "soundtrack" if soundtrack_override is not None else "reference"


def save_qa_contact_sheet(frames_with_ts: list, out_path: Path) -> None:
    if not frames_with_ts:
        return
    cols, rows = 3, 2
    sample = frames_with_ts[: cols * rows]
    h0, w0 = sample[0][1].shape[:2]
    tw = 420
    th = max(120, int(round(tw * h0 / float(w0))))
    grid = Image.new("RGB", (tw * cols, th * rows), (12, 14, 20))
    draw = ImageDraw.Draw(grid)
    for i, (ts, rgb) in enumerate(sample):
        im = Image.fromarray(rgb).resize((tw, th), Image.Resampling.LANCZOS)
        gx, gy = (i % cols) * tw, (i // cols) * th
        grid.paste(im, (gx, gy))
        label = f"{ts:05.2f}s"
        draw.rectangle([gx + 8, gy + 8, gx + 76, gy + 30], fill=(0, 0, 0))
        draw.text((gx + 14, gy + 13), label, fill=(255, 255, 255))
    grid.save(out_path, quality=92)


def main() -> int:
    with open(ASSETS_DIR / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    parser = argparse.ArgumentParser(
        description="Overlay the dancing white doodle person (#我的脑袋住着一座游乐园) onto a photo or video."
    )
    parser.add_argument("--input", "-i", required=True, help="Input image or video path.")
    parser.add_argument("--out", "-o", required=True, help="Output directory OR direct .mp4 file path.")
    parser.add_argument("--x", type=float, default=meta["default_x"], help="Normalized X position 0..1 (default 0.50).")
    parser.add_argument("--y", type=float, default=meta["default_y"], help="Normalized Y position 0..1 (default 0.50).")
    parser.add_argument(
        "--anchor",
        choices=["bottom-center", "center", "top-center"],
        default=meta["default_anchor"],
        help="Anchor point of the dancer (default bottom-center = feet stand on y).",
    )
    parser.add_argument("--scale", type=float, default=1.0, help="Size multiplier relative to reference (default 1.0).")
    parser.add_argument("--flip", action="store_true", help="Horizontally mirror the dancer.")
    parser.add_argument(
        "--ground-line",
        choices=["on", "off"],
        default="on",
        help="Draw the signature white horizontal stage line under the dancer's feet (default on).",
    )
    parser.add_argument("--no-ground-line", action="store_true", help="Alias for --ground-line off.")
    parser.add_argument("--line-width", type=float, default=1.0, help="Normalized ground-line width 0..1 (default 1.0).")
    parser.add_argument("--line-thickness", type=float, default=1.0, help="Ground-line thickness multiplier (default 1.0).")
    parser.add_argument("--color", default="#FFFFFF", help="Stroke color as #RRGGBB or 'auto' (default #FFFFFF).")
    parser.add_argument("--opacity", type=float, default=1.0, help="Overlay opacity 0..1 (default 1.0).")
    parser.add_argument(
        "--shadow",
        default="auto",
        help="Soft dark drop shadow behind white strokes: 'auto' (only on bright areas) or float 0..1.",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Dance playback speed multiplier (default 1.0).")
    parser.add_argument("--offset", type=float, default=0.0, help="Start offset in seconds into the 10.1s dance (default 0.0).")
    parser.add_argument("--duration", type=float, default=0.0, help="Output duration in seconds (default: 10.1s for image, full length for video).")
    parser.add_argument("--fps", type=float, default=0.0, help="Output FPS (default: 30 for image, source FPS for video).")
    parser.add_argument("--max-size", type=int, default=1920, help="Cap long edge in pixels, 0 for native (default 1920).")
    parser.add_argument("--aspect", default="original", help="Output aspect ratio: original, 9:16, 3:4, 1:1, 16:9.")
    parser.add_argument(
        "--audio",
        choices=["reference", "original", "mix", "mute"],
        default="reference",
        help="Audio mode: reference (Douyin BGM), original (input video audio), mix, or mute.",
    )
    parser.add_argument("--soundtrack", default="", help="Optional custom audio/video file to use as soundtrack.")
    parser.add_argument("--bgm-volume", type=float, default=1.0, help="BGM volume multiplier (default 1.0; e.g. 0.75 for mix).")
    parser.add_argument("--crf", type=int, default=17, help="H.264 CRF quality (lower=sharper, default 17).")
    parser.add_argument("--no-qa", action="store_true", help="Skip generating qa_keyframes.jpg and cover.png.")

    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    out_arg = Path(args.out).expanduser().resolve()
    if out_arg.suffix.lower() == ".mp4":
        final_mp4 = out_arg
        out_dir = out_arg.parent
    else:
        out_dir = out_arg
        final_mp4 = out_dir / "output.mp4"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_video = out_dir / f"._{final_mp4.stem}_video_only.mp4"

    ffmpeg = find_ffmpeg()
    media_type = detect_media_type(input_path)
    aspect_tuple = parse_aspect(args.aspect)
    draw_line = (args.ground_line == "on") and (not args.no_ground_line)
    opacity = float(np.clip(args.opacity, 0.0, 1.0))
    speed = max(0.1, float(args.speed))

    # Load dancer alpha pack
    alpha_pack = np.load(ASSETS_DIR / "dancer_alpha.npz")["alpha"]  # (303, H, W) uint8
    if args.flip:
        alpha_pack = alpha_pack[:, :, ::-1].copy()
    anim_fps = float(meta["fps"])
    anim_n = int(alpha_pack.shape[0])
    sprite_src_h, sprite_src_w = alpha_pack.shape[1], alpha_pack.shape[2]

    # Prepare source geometry & sample frame for auto-contrast checks
    input_has_audio = False
    base_image_rgb: Optional[np.ndarray] = None

    if media_type == "image":
        with Image.open(input_path) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                bg = Image.new("RGB", im.size, (16, 20, 30))
                rgba = im.convert("RGBA")
                bg.paste(rgba, mask=rgba.split()[3])
                im = bg
            else:
                im = im.convert("RGB")
            src_w, src_h = im.size
            cx, cy, cw, ch, out_w, out_h = compute_target_geometry(src_w, src_h, aspect_tuple, args.max_size)
            if (cx, cy, cw, ch) != (0, 0, src_w, src_h):
                im = im.crop((cx, cy, cx + cw, cy + ch))
            if (out_w, out_h) != im.size:
                im = im.resize((out_w, out_h), Image.Resampling.LANCZOS)
            base_image_rgb = np.array(im, dtype=np.uint8)

        out_fps = float(args.fps) if args.fps > 0 else anim_fps
        target_dur = float(args.duration) if args.duration > 0 else float(meta["duration_sec"])
        total_frames = max(1, int(round(target_dur * out_fps)))
        sample_rgb = base_image_rgb
        crop_filter = ""
    else:
        vinfo = probe_media_with_ffmpeg(ffmpeg, input_path)
        src_w, src_h = vinfo["width"], vinfo["height"]
        input_has_audio = vinfo["has_audio"]
        cx, cy, cw, ch, out_w, out_h = compute_target_geometry(src_w, src_h, aspect_tuple, args.max_size)
        out_fps = float(args.fps) if args.fps > 0 else float(vinfo["fps"])
        src_dur = float(vinfo["duration"])
        target_dur = float(args.duration) if args.duration > 0 else src_dur
        total_frames = max(1, int(round(target_dur * out_fps))) if target_dur > 0 else 0

        vf_parts = []
        if (cx, cy, cw, ch) != (0, 0, src_w, src_h):
            vf_parts.append(f"crop={cw}:{ch}:{cx}:{cy}")
        if (out_w, out_h) != (cw, ch):
            vf_parts.append(f"scale={out_w}:{out_h}:flags=lanczos")
        if args.fps > 0:
            vf_parts.append(f"fps={out_fps:.6f}")
        crop_filter = ",".join(vf_parts)

        # Decode one sample frame (at ~25% of video) for auto color/shadow estimation
        seek_t = min(max(0.0, src_dur * 0.25), max(0.0, src_dur - 0.1))
        sample_cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", f"{seek_t:.3f}", "-i", str(input_path)]
        if crop_filter:
            sample_cmd += ["-vf", crop_filter]
        sample_cmd += ["-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        sproc = subprocess.run(sample_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if len(sproc.stdout) == out_w * out_h * 3:
            sample_rgb = np.frombuffer(sproc.stdout, dtype=np.uint8).reshape(out_h, out_w, 3)
        else:
            sample_rgb = np.full((out_h, out_w, 3), 80, dtype=np.uint8)

    # Compute sprite pixel size matching Douyin reference proportion
    min_dim = float(min(out_w, out_h))
    target_sprite_h = max(24, int(round(float(meta["height_ratio_min_dim"]) * min_dim * float(args.scale))))
    target_sprite_w = max(24, int(round(target_sprite_h * (sprite_src_w / float(sprite_src_h)))))
    left_x, top_y, feet_y = compute_placement(out_w, out_h, target_sprite_w, target_sprite_h, args.x, args.y, args.anchor)
    line_thickness_px = max(2.0, float(meta["ground_line_thickness_ratio"]) * min_dim * float(args.line_thickness))

    # Resolve ink color & adaptive shadow
    bg_luma = sample_region_luma(sample_rgb, left_x, top_y, target_sprite_w, target_sprite_h)
    if args.color.strip().lower() == "auto":
        color_rgb = (28, 28, 32) if bg_luma > 220.0 else (255, 255, 255)
    else:
        color_rgb = parse_hex_color(args.color)

    is_light_ink = (0.299 * color_rgb[0] + 0.587 * color_rgb[1] + 0.114 * color_rgb[2]) > 140.0
    if str(args.shadow).strip().lower() == "auto":
        if is_light_ink and bg_luma > 175.0:
            shadow_strength = float(np.clip((bg_luma - 175.0) / 65.0 * 0.42, 0.0, 0.42))
        else:
            shadow_strength = 0.0
    else:
        shadow_strength = float(np.clip(float(args.shadow), 0.0, 1.0))

    # Lazy cache resized alpha (and optional soft shadow) per animation frame index
    alpha_cache: dict[int, Tuple[np.ndarray, Optional[np.ndarray]]] = {}
    shadow_sigma = max(1.6, target_sprite_h * 0.016)
    shadow_offset = max(1, int(round(target_sprite_h * 0.008)))

    def get_sprite_frame(anim_idx: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        cached = alpha_cache.get(anim_idx)
        if cached is not None:
            return cached
        a_f = resize_alpha_sharp(alpha_pack[anim_idx], target_sprite_w, target_sprite_h)
        sh_f: Optional[np.ndarray] = None
        if shadow_strength > 0.001:
            blurred = cv2.GaussianBlur(a_f, (0, 0), sigmaX=shadow_sigma, sigmaY=shadow_sigma)
            sh_f = np.zeros_like(blurred)
            sh_f[shadow_offset:, :] = blurred[:-shadow_offset, :]
        alpha_cache[anim_idx] = (a_f, sh_f)
        return a_f, sh_f

    # Spawn FFmpeg H.264 encoder
    enc_cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{out_fps:.6f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(int(args.crf)),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_video),
    ]
    enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert enc_proc.stdin is not None

    # Track 6 QA keyframes evenly spaced across the output (keep last target safely inside actual video frame count)
    qa_targets: set[int] = set()
    cover_target = 0
    if total_frames > 0:
        end_idx = max(0, total_frames - 1) if media_type == "image" else max(0, int(math.floor(total_frames * 0.96)))
        qa_targets = set(int(round(x)) for x in np.linspace(0, end_idx, 6))
        cover_target = min(end_idx, max(0, int(round(1.5 * out_fps))))
    qa_captured: list[Tuple[float, np.ndarray]] = []
    cover_rgb: Optional[np.ndarray] = None
    last_frame_item: Optional[Tuple[float, np.ndarray]] = None

    frames_written = 0
    center_x_px = int(round(args.x * out_w))

    try:
        if media_type == "image":
            assert base_image_rgb is not None
            # Pre-bake static ground line onto a copy of the base image for extra speed!
            baked_bg = base_image_rgb.copy()
            if draw_line:
                draw_ground_line(
                    baked_bg,
                    feet_y=feet_y,
                    center_x=center_x_px,
                    line_width_norm=float(args.line_width),
                    thickness_px=line_thickness_px,
                    color_rgb=color_rgb,
                    opacity=opacity,
                    shadow_strength=shadow_strength,
                )

            for i in range(total_frames):
                t_sec = i / out_fps
                anim_idx = int(math.floor((t_sec * speed + float(args.offset)) * anim_fps)) % anim_n
                a_f, sh_f = get_sprite_frame(anim_idx)
                frame = baked_bg.copy()
                blend_sprite(frame, a_f, sh_f, left_x, top_y, color_rgb, opacity, shadow_strength)
                enc_proc.stdin.write(frame.tobytes())
                if i in qa_targets:
                    qa_captured.append((t_sec, frame.copy()))
                if i == cover_target:
                    cover_rgb = frame.copy()
                frames_written += 1
        else:
            dec_cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(input_path)]
            if crop_filter:
                dec_cmd += ["-vf", crop_filter]
            if args.duration > 0:
                dec_cmd += ["-t", f"{target_dur:.6f}"]
            dec_cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
            dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            assert dec_proc.stdout is not None
            frame_bytes = out_w * out_h * 3
            try:
                while True:
                    if args.duration > 0 and total_frames > 0 and frames_written >= total_frames:
                        break
                    raw = dec_proc.stdout.read(frame_bytes)
                    if len(raw) < frame_bytes:
                        break
                    t_sec = frames_written / out_fps
                    anim_idx = int(math.floor((t_sec * speed + float(args.offset)) * anim_fps)) % anim_n
                    a_f, sh_f = get_sprite_frame(anim_idx)
                    frame = np.frombuffer(raw, dtype=np.uint8).reshape(out_h, out_w, 3).copy()
                    if draw_line:
                        draw_ground_line(
                            frame,
                            feet_y=feet_y,
                            center_x=center_x_px,
                            line_width_norm=float(args.line_width),
                            thickness_px=line_thickness_px,
                            color_rgb=color_rgb,
                            opacity=opacity,
                            shadow_strength=shadow_strength,
                        )
                    blend_sprite(frame, a_f, sh_f, left_x, top_y, color_rgb, opacity, shadow_strength)
                    enc_proc.stdin.write(frame.tobytes())
                    if frames_written in qa_targets or (not qa_targets and frames_written % max(1, int(out_fps)) == 0 and len(qa_captured) < 6):
                        qa_captured.append((t_sec, frame.copy()))
                    if frames_written == cover_target or cover_rgb is None:
                        cover_rgb = frame.copy()
                    last_frame_item = (t_sec, frame)
                    frames_written += 1
            finally:
                dec_proc.stdout.close()
                dec_proc.wait()
            if len(qa_captured) < 6 and last_frame_item is not None:
                qa_captured.append((last_frame_item[0], last_frame_item[1].copy()))
    finally:
        enc_proc.stdin.close()
        enc_err = enc_proc.stderr.read().decode("utf-8", errors="replace") if enc_proc.stderr else ""
        ret = enc_proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg encoding failed (code {ret}):\n{enc_err}")

    if frames_written == 0:
        raise RuntimeError("No frames were rendered from the input media.")

    actual_dur = frames_written / out_fps
    soundtrack_path = Path(args.soundtrack).expanduser().resolve() if args.soundtrack else None
    resolved_audio = mux_audio(
        ffmpeg=ffmpeg,
        video_only_mp4=tmp_video,
        final_mp4=final_mp4,
        actual_duration=actual_dur,
        audio_mode=args.audio,
        input_path=input_path,
        input_has_audio=input_has_audio,
        ref_audio_path=ASSETS_DIR / "reference.m4a",
        soundtrack_override=soundtrack_path,
        bgm_volume=float(args.bgm_volume),
    )

    qa_path = out_dir / "qa_keyframes.jpg"
    cover_path = out_dir / "cover.png"
    if not args.no_qa:
        if qa_captured:
            save_qa_contact_sheet(qa_captured, qa_path)
        if cover_rgb is not None:
            Image.fromarray(cover_rgb).save(cover_path)

    report = {
        "status": "success",
        "skill": "doodle-dancer-overlay",
        "input_type": media_type,
        "output_mp4": str(final_mp4),
        "qa_keyframes": str(qa_path) if (not args.no_qa and qa_path.is_file()) else None,
        "cover": str(cover_path) if (not args.no_qa and cover_path.is_file()) else None,
        "width": out_w,
        "height": out_h,
        "fps": round(out_fps, 3),
        "frames": frames_written,
        "duration_sec": round(actual_dur, 3),
        "audio_mode": resolved_audio,
        "placement": {
            "x": args.x,
            "y": args.y,
            "anchor": args.anchor,
            "scale": args.scale,
            "sprite_px": [target_sprite_w, target_sprite_h],
            "feet_y_px": feet_y,
            "ground_line": draw_line,
            "color_rgb": list(color_rgb),
            "shadow_strength": round(shadow_strength, 3),
            "local_bg_luma": round(bg_luma, 1),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
