#!/usr/bin/env python3
"""
影像處理作業：逐幀處理影片，輸出四種處理結果。
- 灰階轉換（Gray-level mapping）
- 直方圖均衡（HSV 色彩空間）
- 高斯模糊（PyTorch 實作，低通濾波）
- Laplacian 邊緣偵測（高通濾波）
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

# 影片路徑（專案根目錄）
VIDEO_PATH = Path(__file__).resolve().parent / "video.mp4"
OUTPUT_DIR = Path(__file__).resolve().parent


def get_video_properties(cap: cv2.VideoCapture):
    """取得影片 fps、寬、高"""
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return fps, w, h


def process_grayscale(frame: np.ndarray) -> np.ndarray:
    """灰階轉換（Gray-level mapping）。輸出為 BGR 三通道以便寫入影片。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def process_histogram_equalization(frame: np.ndarray) -> np.ndarray:
    """直方圖均衡 + 色彩空間轉換：BGR → HSV，對 V 做均衡後轉回 BGR。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v_eq = cv2.equalizeHist(v)
    hsv_eq = cv2.merge([h, s, v_eq])
    return cv2.cvtColor(hsv_eq, cv2.COLOR_HSV2BGR)


def gaussian_kernel_2d(size: int, sigma: float, device: torch.device) -> torch.Tensor:
    """產生 2D 高斯 kernel（PyTorch）。"""
    ax = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel_1d = g.unsqueeze(0)  # (1, size)
    kernel_2d = kernel_1d.t() @ kernel_1d  # (size, size)
    return kernel_2d


def process_gaussian_blur_pytorch(frame: np.ndarray, kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """高斯模糊（低通濾波），使用 PyTorch Conv2d 實作。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    # BGR (H, W, 3) → (1, 3, H, W), float [0,1]
    x = torch.from_numpy(frame).to(device).permute(2, 0, 1).float() / 255.0
    x = x.unsqueeze(0)  # (1, 3, H, W)

    kernel_2d = gaussian_kernel_2d(kernel_size, sigma, device)  # (k, k)
    # 每個 channel 用同一個 kernel：groups=3, weight (3, 1, k, k)
    weight = kernel_2d.unsqueeze(0).unsqueeze(0).repeat(3, 1, 1, 1)  # (3, 1, k, k)
    pad = kernel_size // 2
    out = F.conv2d(x, weight, padding=pad, groups=3)
    out = (out.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).byte().cpu().numpy()
    return out


def process_laplacian_edge(frame: np.ndarray) -> np.ndarray:
    """Laplacian 邊緣偵測（高通濾波）。輸出 BGR 三通道。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    lap_uint8 = np.uint8(np.clip(np.abs(lap), 0, 255))
    return cv2.cvtColor(lap_uint8, cv2.COLOR_GRAY2BGR)


def create_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    """建立 VideoWriter，使用 macOS 相容的 codec。"""
    fourcc = cv2.VideoWriter_fourcc("m", "p", "4", "v")
    return cv2.VideoWriter(str(path), fourcc, fps, (width, height))


def main():
    if not VIDEO_PATH.exists():
        print(f"錯誤：找不到影片 {VIDEO_PATH}")
        print("請將影片檔命名為 video.mp4 並放在專案根目錄。")
        return

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        print("無法開啟影片")
        return

    fps, width, height = get_video_properties(cap)
    print(f"影片: {width}x{height}, {fps} fps")

    outputs = [
        (OUTPUT_DIR / "gray.mp4", process_grayscale, "灰階"),
        (OUTPUT_DIR / "hist.mp4", process_histogram_equalization, "直方圖均衡(HSV)"),
        (OUTPUT_DIR / "blur.mp4", process_gaussian_blur_pytorch, "高斯模糊(PyTorch)"),
        (OUTPUT_DIR / "edge.mp4", process_laplacian_edge, "Laplacian 邊緣"),
    ]

    writers = []
    for path, _, name in outputs:
        w = create_writer(path, fps, width, height)
        writers.append((path, w, name))

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        for (path, writer, name), (_, process_fn, _) in zip(writers, outputs):
            out_frame = process_fn(frame)
            writer.write(out_frame)
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"已處理 {frame_count} 幀...")

    cap.release()
    for path, writer, name in writers:
        writer.release()
        print(f"已輸出: {path.name} ({name})")
    print(f"完成，共 {frame_count} 幀。")


if __name__ == "__main__":
    main()
