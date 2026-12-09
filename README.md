<p align="center">
  <a href="#airdraw--ar-finger-drawing-board">English</a> · <a href="#airdraw--隔空体感画板">中文</a>
</p>

# AirDraw · AR Finger Drawing Board

A minimalist, fullscreen webcam AR drawing web app powered by **MediaPipe Hands**. Open the page, point your index finger at the camera, and paint directly in mid-air over your live video feed—built for screen-sharing Pictionary games on video calls with friends, plus festive Christmas brushes!

> Live Demo (GitHub Pages): https://kellycaiintherain.github.io/air-draw/

---

## Features

- **100% Client-Side & Offline-Ready**: Pure HTML5 Canvas + locally bundled MediaPipe Tasks Vision (21-point hand landmark tracking). No backend server and no external CDN dependency.
- **Clean Fullscreen Mirrored AR**: Draws directly over the raw mirrored webcam feed with no dimming overlay and no hand-skeleton clutter—just a minimalist fingertip cursor ring.
- **7 Creative Brushes**:
  - `1` **Marker**: Crisp solid round stroke with subtle drop shadow for legibility on bright backgrounds.
  - `2` **Neon**: Vivid outer glow with a bright white-hot core.
  - `3` **Rainbow**: Seamless liquid-gradient ribbon rendered via non-overlapping normal quad strips.
  - `4` **Magic Stardust**: Soft Gaussian-feathered iridescent mist with continuously twinkling fairy dust, prism star-flares, and floating particles.
  - `5` **Christmas Pine**: Layered evergreen pine-needle brush for painting fluffy Christmas trees.
  - `6` **Crystal Christmas Ornaments**: Translucent crystal-glass baubles, golden stars, twinkling fairy lights, and snowflakes with live ambient shimmer.
  - `7` **Eraser**: Cleanly erases strokes without touching the webcam video.
- **Smooth Stabilization & Sizing**: Adaptive One-Euro filter + spring-damped nib with **4 smoothing levels** (`Off / Light / Medium / Strong`) and **5 brush sizes**.
- **Dual Control Mode**: Tap `Space` to toggle pen down/up. Select tools anytime—whether drawing or paused—by hovering your fingertip over the top floating glass toolbar, clicking with a mouse, or using keyboard shortcuts.

---

## Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `Space` | Toggle **Draw / Pause** |
| `1` – `7` | Switch brush (**Marker / Neon / Rainbow / Magic / Pine / Ornaments / Eraser**) |
| `[` / `]` | Decrease / increase brush size (5 levels) |
| `S` | Cycle smoothing level (`Off / Light / Medium / Strong`) |
| `Z` | Undo last stroke |
| `C` | Clear canvas |
| `H` | Hide / show toolbar |

---

## Run Locally

### macOS One-Click Launch
Double-click `启动隔空画板.command` in the project root to start the local server and open the app in your browser automatically.

### Command Line
```bash
python3 server.py
```
Your browser will open `http://127.0.0.1:8765/`. Grant camera permission and start drawing.

---
---

# AirDraw · 隔空体感画板

基于浏览器摄像头与 **MediaPipe Hands** 的极简全屏 AR 隔空画板。打开网页即可对着摄像头用食指在画面中隔空作画，非常适合和朋友视频通话时共享屏幕玩「你画我猜」，也内置了圣诞节限定画笔！

> 在线体验（GitHub Pages）：https://kellycaiintherain.github.io/air-draw/

---

## 核心特性

- **纯前端零后端**：基于原生 HTML5 Canvas + 本地化打包的 MediaPipe Tasks Vision（21 点手部追踪），无需服务器，不依赖外网 CDN。
- **全屏 AR 镜像原画**：直接叠加在实时镜像摄像头画面上，无遮罩、无手部骨架线干扰，仅保留极简指尖光环。
- **7 款创意画笔**：
  - `1` **实心马克笔**：清晰醒目，带轻微投影，浅色背景也清楚。
  - `2` **霓虹发光笔**：高饱和外发光 + 亮白内芯。
  - `3` **彩虹渐变笔**：无重叠法线渐变四边形带，丝滑连续液态彩虹。
  - `4` **动态魔法粒子笔**：无硬边高斯羽化虹彩光雾 + 持续闪烁飘散的星尘与棱镜星芒。
  - `5` **圣诞树松针笔**：多层深浅常青绿立体毛茸茸松针质感。
  - `6` **梦幻水晶圣诞装饰笔**：半透明水晶玻璃灯球、金色圣诞星、呼吸小彩灯与雪花，带实时微光闪烁。
  - `7` **橡皮擦**：精准擦除涂鸦层，不影响摄像头画面。
- **顺滑手感与 4 档防抖**：内置 One-Euro 滤波 + 自适应阻尼跟随，支持 `无 / 轻 / 中 / 强` 4 档平滑度与 5 档笔刷粗细。
- **双模式操控**：`Space` 一键切换落笔/停笔；落笔与停笔状态下均可随时用指尖隔空悬停选工具，或直接用鼠标点击 / 键盘快捷键操作。

---

## 快捷键速查

| 按键 | 功能 |
| --- | --- |
| `Space` | 点按切换 **落笔 / 停笔** |
| `1` – `7` | 切换 **马克 / 霓虹 / 彩虹 / 魔法 / 圣诞松 / 装饰 / 橡皮** |
| `[` / `]` | 调细 / 调粗画笔（共 5 档） |
| `S` | 切换画笔平滑度（`无 / 轻 / 中 / 强`） |
| `Z` | 撤销上一笔 |
| `C` | 一键清空画布 |
| `H` | 隐藏 / 显示工具栏 |

---

## 本地运行

### macOS 一键启动
双击项目根目录下的 `启动隔空画板.command` 即可自动启动本地服务并在浏览器打开。

### 命令行启动
```bash
python3 server.py
```
启动后浏览器会自动打开 `http://127.0.0.1:8765/`，允许摄像头权限即可开始使用。
