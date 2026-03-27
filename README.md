# Machine Vision Homework (OpenCV + PyTorch + MoviePy + pyttsx3)

## 執行順序（重點）

是的，`make_demo.py` 會用到 `process_video.py` 產生的結果影片。  
建議流程一定是：

1. 先跑 `process_video.py`
2. 再跑 `make_demo.py`

---

## 專案檔案

- `video.mp4`：輸入影片（前 9 秒）
- `process_video.py`：逐幀影像處理（灰階、直方圖均衡、Gaussian、Laplacian）
- `make_demo.py`：生成旁白、字幕，合成 demo 影片

---

## 環境需求

- Python 3.10+
- macOS
- 套件：
  - `opencv-python`
  - `numpy`
  - `torch`
  - `pyttsx3`
  - `moviepy`

若使用 `TextClip`，建議安裝 ImageMagick：

```bash
brew install imagemagick
```

---

## 安裝

```bash
cd "/Users/jamessu/Desktop/大三下/opencvproject1"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Step 1: 先做影像處理

```bash
cd "/Users/jamessu/Desktop/大三下/opencvproject1"
source .venv/bin/activate
python process_video.py
```

執行後會產生：

- `gray.mp4`
- `hist.mp4`
- `blur.mp4`
- `edge.mp4`

---

## Step 2: 再做字幕與旁白 demo

```bash
cd "/Users/jamessu/Desktop/大三下/opencvproject1"
source .venv/bin/activate
python make_demo.py
```

執行後會產生：

- `demo.mp4`（最終展示影片）
- `voice_lines/voice-msg-*.wav`（逐句旁白中間檔）

---

## 常見問題

### Q1: 可以只跑 `make_demo.py` 嗎？

不建議。  
`make_demo.py` 會讀 `gray.mp4`、`hist.mp4`、`blur.mp4`、`edge.mp4`，所以必須先跑 `process_video.py`。

### Q2: 沒有聲音怎麼辦？

- 先確認 `pyttsx3` 可正常使用
- 再確認系統有對應語音（目前程式固定找 `Meijia`）
- 重新執行 `python make_demo.py`

### Q3: 字幕亂碼或排版異常怎麼辦？

- 確認系統有中文字體（如 `PingFang`）
- 確認 ImageMagick 安裝正常

