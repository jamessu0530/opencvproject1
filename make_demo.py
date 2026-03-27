#!/usr/bin/env python3
"""
趙老師方法版本：
- 每一句台詞各自生成音檔（pyttsx3）
- 讀每句 duration 計算字幕起訖時間
- SubtitlesClip + TextClip 逐句同步字幕
- concatenate_audioclips 串接旁白
- CompositeAudioClip 混音（旁白 + 可選背景音樂 + 可選原始音軌）
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import subprocess

import pyttsx3
from moviepy import (
    AudioFileClip,
    ColorClip,
    CompositeAudioClip,
    CompositeVideoClip,
    TextClip,
    VideoFileClip,
    concatenate_audioclips,
    concatenate_videoclips,
)
from moviepy.video.tools.subtitles import SubtitlesClip


ROOT = Path(__file__).resolve().parent
VOICE_DIR = ROOT / "voice_lines"
CN_FONT_CANDIDATES = [
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
]


@dataclass
class Segment:
    label: str
    highlight_cell: str  # ORIG | GRAY | HIST | BLUR | EDGE
    narration: str


def segments() -> List[Segment]:
    return [
        Segment("原始影像", "ORIG", "左上是原始影像，作為後續四種濾鏡的比較基準。"),
        Segment("灰階轉換", "GRAY", "上排中間是灰階轉換，把彩色轉成灰階，做的是亮度的灰階映射。"),
        Segment("直方圖均衡（HSV）", "HIST", "上排右邊是直方圖均衡，先把 B G R 轉到 H S V，對 V 做均衡再轉回。"),
        Segment("高斯模糊（PyTorch）", "BLUR", "下排左邊是高斯模糊，屬於低通濾波，使用 PyTorch 卷積實作高斯核。"),
        Segment("拉普拉斯邊緣", "EDGE", "下排中間是拉普拉斯邊緣，屬於高通濾波，用來強調輪廓與細節。"),
    ]


def ensure_inputs_exist() -> None:
    required = [ROOT / "video.mp4", ROOT / "gray.mp4", ROOT / "hist.mp4", ROOT / "blur.mp4", ROOT / "edge.mp4"]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("缺少輸入影片檔：" + ", ".join(missing))


def pick_font_path() -> str | None:
    for p in CN_FONT_CANDIDATES:
        if Path(p).exists():
            return p
    return None


def ffprobe_duration_seconds(path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.strip()
    if not out or out.upper() == "N/A":
        return 0.0
    try:
        return float(out)
    except ValueError:
        return 0.0


def tts_engine_with_meijia(rate: int = 175):
    engine = pyttsx3.init()
    engine.setProperty("rate", rate)

    voice_id = None
    for v in engine.getProperty("voices"):
        name = (getattr(v, "name", "") or "").lower()
        vid = (getattr(v, "id", "") or "").lower()
        if "meijia" in name or "meijia" in vid:
            voice_id = v.id
            break
    if voice_id is None:
        raise RuntimeError("找不到 Meijia 語音，請先在系統安裝該 voice。")
    engine.setProperty("voice", voice_id)
    return engine


def generate_line_audio_files(lines: List[str]) -> Tuple[List[Path], List[AudioFileClip], List[float]]:
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    for old in VOICE_DIR.glob("voice-msg-*.wav"):
        old.unlink()

    engine = tts_engine_with_meijia(rate=175)
    out_paths: List[Path] = []
    for i, text in enumerate(lines):
        p = VOICE_DIR / f"voice-msg-{i}.wav"
        out_paths.append(p)
        engine.save_to_file(text, str(p))
    engine.runAndWait()

    clips: List[AudioFileClip] = []
    durations: List[float] = []
    for p in out_paths:
        d = ffprobe_duration_seconds(p)
        if d <= 0.05:
            raise RuntimeError(f"pyttsx3 音檔無效：{p.name}")
        c = AudioFileClip(str(p))
        clips.append(c)
        durations.append(c.duration)
    return out_paths, clips, durations


def build_grid_clip(duration_s: float, highlight_cell: str) -> CompositeVideoClip:
    """
    5 區塊（2x3，第二排置中）：
    上排：原始 / 灰階 / 直方圖均衡
    下排：高斯 / 拉普拉斯
    """
    base = VideoFileClip(str(ROOT / "video.mp4"))
    w, h = base.w, base.h
    base.close()

    cell_w, cell_h = w // 3, h // 2

    def load(path: Path, x: int, y: int):
        clip = VideoFileClip(str(path)).without_audio().subclipped(0, min(9.0, duration_s)).resized(new_size=(cell_w, cell_h))
        if duration_s > clip.duration:
            clip = clip.with_duration(duration_s)
        return clip.with_position((x, y))

    orig = load(ROOT / "video.mp4", 0, 0)
    gray = load(ROOT / "gray.mp4", cell_w, 0)
    hist = load(ROOT / "hist.mp4", cell_w * 2, 0)
    blur = load(ROOT / "blur.mp4", w // 6, cell_h)
    edge = load(ROOT / "edge.mp4", w // 2, cell_h)

    layers = [orig, gray, hist, blur, edge]

    # 高亮框
    if highlight_cell in {"ORIG", "GRAY", "HIST", "BLUR", "EDGE"}:
        pad = 6
        b = max(3, int(min(w, h) * 0.008))
        if highlight_cell == "ORIG":
            x1, y1, x2, y2 = 0, 0, cell_w, cell_h
        elif highlight_cell == "GRAY":
            x1, y1, x2, y2 = cell_w, 0, cell_w * 2, cell_h
        elif highlight_cell == "HIST":
            x1, y1, x2, y2 = cell_w * 2, 0, w, cell_h
        elif highlight_cell == "BLUR":
            x1, y1, x2, y2 = w // 6, cell_h, w // 6 + cell_w, h
        else:
            x1, y1, x2, y2 = w // 2, cell_h, w // 2 + cell_w, h
        x1 += pad
        y1 += pad
        x2 -= pad
        y2 -= pad
        c = (255, 214, 10)
        layers.extend(
            [
                ColorClip((x2 - x1, b), c).with_duration(duration_s).with_position((x1, y1)),
                ColorClip((x2 - x1, b), c).with_duration(duration_s).with_position((x1, y2 - b)),
                ColorClip((b, y2 - y1), c).with_duration(duration_s).with_position((x1, y1)),
                ColorClip((b, y2 - y1), c).with_duration(duration_s).with_position((x2 - b, y1)),
            ]
        )

    return CompositeVideoClip(layers, size=(w, h)).with_duration(duration_s)


def main():
    ensure_inputs_exist()
    segs = segments()

    # 每句旁白文字（逐句音檔）
    lines = [f"{s.label}。{s.narration}" for s in segs]
    _, speech_clips, speech_durations = generate_line_audio_files(lines)

    # 依每句 duration 建立視訊片段，計算字幕時間軸
    visual_clips = []
    subtitle_data = []
    t = 0.0
    for s, d in zip(segs, speech_durations):
        dur = max(1.0, d)
        visual_clips.append(build_grid_clip(dur, s.highlight_cell))
        subtitle_data.append(((t, t + dur), f"{s.label}\n{s.narration}"))
        t += dur
    total_duration = t

    visual = concatenate_videoclips(visual_clips, method="compose")
    font_path = pick_font_path()
    subtitle_h = int(visual.h * 0.24)

    def make_textclip(txt: str):
        return TextClip(
            text=txt,
            font=font_path,
            font_size=max(20, int(visual.h * 0.04)),
            color="white",
            bg_color=(10, 10, 10),
            method="caption",
            size=(visual.w - 40, subtitle_h - 16),
            text_align="left",
            stroke_color="black",
            stroke_width=1,
        )

    subtitles = SubtitlesClip(subtitle_data, make_textclip=make_textclip).with_position(("center", visual.h + 6))
    bg = ColorClip(size=(visual.w, visual.h + subtitle_h), color=(15, 15, 15)).with_duration(total_duration)
    final_video = CompositeVideoClip(
        [
            bg,
            visual.with_position((0, 0)),
            subtitles,
        ],
        size=(visual.w, visual.h + subtitle_h),
    )

    # 按老師流程：串接旁白 + CompositeAudioClip 混音
    voiceover = concatenate_audioclips(speech_clips)
    audio_layers = [voiceover]

    src_audio = AudioFileClip(str(ROOT / "video.mp4"))
    audio_layers.append(src_audio.subclipped(0, min(src_audio.duration, total_duration)).with_volume_scaled(0.15))

    for candidate in ["inspired-ambient-141686.mp3", "calm-background-for-video-121519.mp3", "background_music.mp3"]:
        p = ROOT / candidate
        if p.exists():
            bg_clip = AudioFileClip(str(p))
            bg = bg_clip.subclipped(0, min(bg_clip.duration, total_duration)).with_volume_scaled(0.08)
            audio_layers.append(bg)
            break

    final_audio = CompositeAudioClip(audio_layers)
    final = final_video.with_audio(final_audio)

    out_path = ROOT / "demo.mp4"
    final.write_videofile(
        str(out_path),
        codec="libx264",
        audio_codec="aac",
        fps=30,
        threads=4,
    )

    print(f"已輸出 demo: {out_path.name}")
    print(f"總長度: {total_duration:.2f} 秒")
    print("音訊模式: pyttsx3（Meijia）")


if __name__ == "__main__":
    main()

