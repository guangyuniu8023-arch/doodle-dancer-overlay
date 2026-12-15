# doodle-dancer-overlay

将抖音爆款**「#我的脑袋住着一座游乐园」**白色手绘跳舞小人动画精准叠加到任意用户上传的**图片或视频**上，本地离线直出高清 H.264 MP4 的 Agent Skill。

## 效果特点
- **完整三段式魔性舞蹈**：内置从参考视频高精度提取的 303 帧（10.10s @ 30fps）亚像素透明通道序列（张臂高抬腿踢踏 → 扭胯甩手摇摆 → 叉腰点头左右晃），无损复刻原片线条与节奏。
- **图片 & 视频双输入支持**：
  - 图片输入：自动校正 EXIF 旋转，默认输出 10.10s 原声同款成片。
  - 视频输入：自动校正手机旋转元数据，保持原视频帧率与时长（超长自动无缝循环舞蹈）。
- **原片同款白线 + 实景借位双模式**：默认在脚下绘制原片同款白色水平舞台线（`--ground-line on`）；关闭白线（`--ground-line off`）后可将小人直接踩在照片/视频里的栏杆、山脊、屋顶、头顶或桌沿上跳舞。
- **自适应清晰度与 4 种音轨模式**：支持亮背景自动补柔和暗影（`--shadow auto`）、高清放大锐边还原、自定义线条颜色，以及 `reference`（原版 BGM）/ `original`（原视频原声）/ `mix`（混音）/ `mute`（静音）。

## 目录结构
- [`SKILL.md`](./SKILL.md) — Agent 完整执行说明与参数规范
- [`scripts/render.py`](./scripts/render.py) — 纯本地离线图片/视频叠加与质检脚本
- [`assets/dancer_alpha.npz`](./assets/dancer_alpha.npz) — 303 帧无损亚像素透明通道舞蹈序列
- [`assets/reference.m4a`](./assets/reference.m4a) — 10.10s 原声 AAC 配乐
- [`assets/meta.json`](./assets/meta.json) — 参考比例与舞蹈分段元数据
- [`requirements.txt`](./requirements.txt) — Python 依赖

## 快速运行
```bash
pip install -r requirements.txt

# 1. 照片一键复刻抖音原片同款（居中 + 白色水平线 + 10.10s 原声）
python scripts/render.py --input photo.jpg --out out/dancer_photo

# 2. 叠加到用户视频（保持原视频帧率与时长，保留原声并混合配乐）
python scripts/render.py --input clip.mp4 --out out/dancer_video --audio mix --bgm-volume 0.75
```
输出 `output.mp4`（H.264 `yuv420p` + AAC）、`qa_keyframes.jpg`（6 帧质检接触表）与 `cover.png`。
