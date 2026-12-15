---
name: doodle-dancer-overlay
description: 将抖音爆款「#我的脑袋住着一座游乐园」白色手绘跳舞小人动画（含三段式魔性舞蹈、可选白色水平舞台线及原声配乐）精准叠加到用户上传的任意图片或视频上，本地离线直出高清 H.264 MP4 与 6 帧质检图。当用户想把“游乐园跳舞小人 / 白色简笔画小人 / 头顶或风景里跳舞的小人”加到自己的照片或视频上时触发本 Skill。
---

# 脑袋游乐园 · 跳舞小人动画叠加

将源自抖音参考视频（`7718965905599153083`，`#我的脑袋住着一座游乐园`）的 **303 帧（10.10 秒 @ 30fps）纯白手绘简笔画小人三段式魔性舞蹈**（张臂高抬腿踢踏 → 扭胯甩手摇摆 → 叉腰点头左右晃）精准叠加到用户上传的**任意照片或视频**上。全程纯本地离线合成，保留原图/原视频 100% 真实画质，不重绘、不换脸、不联网。

## 工作流

1. **确认素材与意图**：需要用户提供至少 1 张照片（JPG/PNG/WebP 等）或 1 段视频（MP4/MOV/MKV/WebM 等）。若用户未上传素材，先请用户发图或视频。
2. **先看画面，再定位置与线条**（图片直接看图，视频可看首帧）：
   - **默认同款效果**：小人居中站立在画面中线（`--x 0.50 --y 0.50 --anchor bottom-center`），脚下自动绘制与原视频一致的白色水平舞台线（`--ground-line on`），尺寸比例完全复刻抖音原片（`--scale 1.0`）。
   - **顺着画面实景借位（进阶更好看）**：若画面里本身有清晰的地平线、海平面、栏杆、屋顶、桌沿、咖啡杯口、山顶或人物头顶/肩膀，可以把 `--x`、`--y` 精准放到该边缘上，并传 `--ground-line off`，让小人直接踩在实景物体上跳舞。
   - **防遮挡**：避开画面中的人脸五官或核心文字；背景特别亮（如纯白云层、雪地）时，默认的 `--shadow auto` 会自动补一层柔和暗影保证白色线条清晰，也可指定 `--color "#1E1E1E"` 切换深色线条。
3. **选择声音模式 (`--audio`)**：
   - **用户上传图片**：默认 `--audio reference`，直接无损复用随包内置的抖音原版配乐 `assets/reference.m4a`（10.10 秒，与三段舞蹈节拍严丝合缝）。
   - **用户上传视频**：默认 `--audio reference`（做成原汁原味抖音同款配乐）；若用户希望保留原视频声音，传 `--audio original`；若想保留海浪/环境声并叠加配乐，传 `--audio mix --bgm-volume 0.75`；静音传 `--audio mute`。
4. **单命令本地渲染**：
   在当前项目 Windows 工作区可用 `.\.venv-3d\Scripts\python.exe` 或已安装 `requirements.txt` 的 Python 3.11/3.12 运行：

```text
python .agents/skills/doodle-dancer-overlay/scripts/render.py --input "<用户图片或视频路径>" --out "<输出目录或.mp4路径>"
```

常用参数示例：

```text
# 1. 照片一键复刻原视频同款（居中 + 白色水平线 + 10.10s 原声）
python .agents/skills/doodle-dancer-overlay/scripts/render.py --input "photo.jpg" --out "out/dancer_photo"

# 2. 让小人踩在照片里的栏杆/山脊/头顶上跳舞（关闭额外白线）
python .agents/skills/doodle-dancer-overlay/scripts/render.py --input "photo.jpg" --out "out/dancer_custom" --x 0.52 --y 0.44 --scale 1.15 --ground-line off

# 3. 叠加到用户上传的视频上（自动保持原视频时长与帧率，保留原视频声音或混音）
python .agents/skills/doodle-dancer-overlay/scripts/render.py --input "clip.mp4" --out "out/dancer_video" --audio mix --bgm-volume 0.75
```

## 完整参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--input`, `-i` | 必填 | 用户上传的图片或视频路径（自动识别类型、自动校正手机 EXIF 与视频旋转） |
| `--out`, `-o` | 必填 | 输出目录（生成 `output.mp4`、`qa_keyframes.jpg`、`cover.png`）或直接指定 `.mp4` 文件路径 |
| `--x`, `--y` | `0.50`, `0.50` | 归一化位置坐标 `0.0~1.0` |
| `--anchor` | `bottom-center` | 锚点：`bottom-center`（双脚踩在 `y`）、`center`、`top-center` |
| `--scale` | `1.0` | 小人缩放倍率（`1.0` 严格复刻参考视频比例） |
| `--flip` | 关 | 水平镜像翻转小人 |
| `--ground-line` | `on` | `on` 绘制原片同款白色水平舞台线；`off`（或 `--no-ground-line`）关闭 |
| `--line-width` | `1.0` | 水平白线宽度比例 `0.0~1.0`（`<1.0` 时两端自然渐隐） |
| `--line-thickness` | `1.0` | 水平白线粗细倍率 |
| `--color` | `#FFFFFF` | 线条颜色 `#RRGGBB`，或 `auto`（极白背景自动切深灰） |
| `--opacity` | `1.0` | 叠加不透明度 `0.0~1.0` |
| `--shadow` | `auto` | 亮背景柔和暗影：`auto`（正常/暗背景为 `0`，高亮背景自动开启）或 `0.0~1.0` |
| `--speed` | `1.0` | 舞蹈播放倍速 |
| `--offset` | `0.0` | 舞蹈起始偏移秒数（`0.0` 踢腿 / `2.7` 甩手扭胯 / `6.7` 叉腰摇摆） |
| `--duration` | 自动 | 输出时长（秒）；图片默认 `10.10s`，视频默认保持原视频完整时长（超长自动无缝循环舞蹈） |
| `--fps` | 自动 | 输出帧率；图片默认 `30`，视频默认保持原视频帧率 |
| `--max-size` | `1920` | 长边上限像素（`0` 表示保持原始分辨率） |
| `--aspect` | `original` | 画幅裁剪：`original`（保持原比例）、`9:16`、`3:4`、`1:1`、`16:9` |
| `--audio` | `reference` | 音频模式：`reference`（原版 BGM）、`original`（原视频声音）、`mix`（混音）、`mute`（静音） |
| `--soundtrack` | 空 | 自定义外部音频或视频作为配乐 |
| `--bgm-volume` | `1.0` | 配乐音量倍率 |

## 交付前质检

渲染完成后检查输出目录内的 `qa_keyframes.jpg`：
- 确认小人轮廓清晰锐利、五官（双点眼睛与短横嘴巴）完整、无背景杂色残边。
- 确认小人未遮挡照片或视频中的核心人脸，在亮背景上清晰可辨。
- 确认脚部位置与水平白线（或借位的实景边缘）自然贴合，三段舞蹈切换完整。
- 交付最终 `output.mp4` 成片。

## 随包资源

- `assets/dancer_alpha.npz`：从抖音视频 `7718965905599153083` 经双通道背景重建与解析抠像提取的 303 帧无损亚像素透明通道序列（`119×142 @ 30fps`）。
- `assets/reference.m4a`：从同一参考视频无损流复制提取的 AAC 原声配乐（10.10 秒）。
- `assets/meta.json`：参考几何比例与舞蹈分段元数据。
