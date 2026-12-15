# doodle-dancer-overlay

将抖音爆款**「#我的脑袋住着一座游乐园」**手绘跳舞小人动画，根据画面内容动态决定唯一落位（不套固定坐标，每个素材严格只放 1 个小人）精准叠加到任意用户上传的**图片或视频**上，本地离线直出单个高清 H.264 MP4 的 Agent Skill。

## 效果特点
- **OpenCV 视觉加速 + 零装包离线运行**：在预装 OpenCV 的端内沙箱中原生启用 C++ 锐边缩放/模糊、CIE Lab 显著性、Haar 人脸与头顶轮廓识别 + HOG 人物保护、Canny+HoughLinesP 结构水平支撑线检测与视频帧间运动避让；无 OpenCV 环境自动无缝降级纯 `Pillow` + `NumPy`，100% 离线零外链。
- **内容驱动动态选位 + 自适应大小（单素材严格 1 个）**：不设固定默认位置，也不套统一死板尺寸——内置 OpenCV 距离变换、头宽与净空测量，按所处空间在 `0.55~1.45` 之间自动缩放（头顶/窄窗/紧凑角落自动袖珍精致，开阔天空/大留白自动放大舒展）；同时支持 Agent 看图通过 `--x` / `--y` / `--scale` 精准借位。
- **智能自适应水平舞台线（`--ground-line auto`）**：踩在实景水平边缘上时自动关闭额外线条；悬浮在留白区时自动避开人脸并匹配通栏或局部渐隐短舞台线（也支持 `on` / `off` 手动控制）。
- **完整三段式魔性舞蹈**：内置 303 帧（10.10s @ 30fps）亚像素透明通道序列（张臂高抬腿踢踏 → 扭胯甩手摇摆 → 叉腰点头左右晃），超长视频无缝循环。
- **自适应显色 & 4 种音轨模式**：按小人可见区域中位数亮度自动选择纯白或极亮阴天深炭灰线条（`--color auto`）及柔和暗影（`--shadow auto`）；支持 `reference` / `original` / `mix` / `mute`。
- **纯粹单文件输出**：只输出最终 1 个 `.mp4` 文件，不生成质检序列帧、封面图或报告文件。

## 目录结构
- [`SKILL.md`](./SKILL.md) — Agent 完整执行说明、看图选位规则与参数规范
- [`scripts/render.py`](./scripts/render.py) — 纯离线图片/视频内容感知选位与叠加渲染脚本
- [`assets/dancer_alpha.npz`](./assets/dancer_alpha.npz) — 303 帧无损亚像素透明通道舞蹈序列
- [`assets/reference.m4a`](./assets/reference.m4a) — 10.10s 原声 AAC 配乐
- [`assets/meta.json`](./assets/meta.json) — 参考比例与舞蹈分段元数据
- [`requirements.txt`](./requirements.txt) — 轻量 Python 依赖（`numpy`、`pillow`）

## 快速运行
```bash
# 本地运行需 Python 3.10+、Pillow、NumPy 与 ffmpeg

# 1. 自动根据画面内容决定唯一落位与舞台线，只输出 1 个 MP4
python3 scripts/render.py --input photo.jpg --out out/result.mp4

# 2. 让小人踩在照片里的帽顶/栏杆/窗框上跳舞（关闭额外舞台线）
python3 scripts/render.py --input photo.jpg --out out/dancer_perched.mp4 --x 0.52 --y 0.178 --scale 0.76 --ground-line off

# 3. 叠加到用户视频（保持原视频帧率与时长，保留原声并混合配乐）
python3 scripts/render.py --input clip.mp4 --out out/dancer_video.mp4 --audio mix --bgm-volume 0.75
```
仅输出单个高清 MP4 文件（H.264 `yuv420p` + AAC）。
