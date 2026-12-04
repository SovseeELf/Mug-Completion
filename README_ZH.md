# Mugcompletion

[English](README.md) | 简体中文

基于 [Mapperatorinator v32](https://github.com/OliBomby/Mapperatorinator) 底座微调的 **4K 音游谱面补全工具**（支持 Malody `.mcz` 与 osu!mania `.osz` / `.osu`）。

我自己写谱时，经常写完主要的难段就没了继续写的热情，手里也攒了一堆半成品谱。我做 Mugcompletion，就是想把这些谱里剩下的空白补上。

仓库内已附带 `v1`、`v2` 两版模型权重（可在界面中直接切换）。首次启动时会自动从 Hugging Face 下载并校验原版 `Mapperatorinator-v32` 基座模型（约 830 MB）。

---

## 功能

- **半成品谱面补全**：拖入 `.mcz` / `.osz` / `.osu`，自动识别空白段落（或手动指定区间）进行续写，保留所有原有物件与时间点。
- **实时流式预览与试听**：左侧四轨谱面支持滚轮浏览、分度线吸附、音频与打击音同步试听。
- **局部重写与版本对比**：可在全曲条拖动框选不满意的段落，在左侧谱面拖动边界线微调后重新生成，旧版本完整保留并支持随时切换。
- **停止后继续**：中途停止会保留当前已写进度，可直接继续补完剩余空段或立刻局部重写。
- **多格式导出**：一键导出 `.mcz`（Malody）、`.osz`（osu!）和 `.osu`。

---

## 快速开始（Windows）

环境要求：**Python 3.10+**、**Git**（推荐 NVIDIA 显卡，也支持 CPU 运行）。

**显存/内存**：GPU 模式需要 **2 GB 显存**。

```bash
git clone https://github.com/SovseeELf/Mugcompletion.git
cd Mugcompletion
```

然后直接双击 **`start.bat`** 即可：

1. 自动检测环境；如未安装依赖，自动在项目根目录创建 `.venv` 并安装 PyTorch（自动识别 NVIDIA GPU CUDA / CPU）与 `requirements.txt`。
2. 自动下载并校验原版 `Mapperatorinator-v32` 基座模型到 `models/`。
3. 自动选择空闲端口（默认 `5001`，被占用自动 `+1`）并在浏览器打开界面。

> 如需手动重装或指定 PyTorch 版本，可运行：
> - `install.bat`（自动检测显卡）
> - `install.bat cu124`（较旧 NVIDIA 驱动）
> - `install.bat cpu`（纯 CPU 模式）

### 网络与镜像说明

首次运行需从 Hugging Face 下载原版 v32 基座（约 830 MB）。如果直连较慢，可在启动前设置镜像源：

```bat
set HF_ENDPOINT=https://hf-mirror.com
start.bat
```

---

## 手动安装（Linux / macOS / 命令行）

```bash
git clone https://github.com/SovseeELf/Mugcompletion.git
cd Mugcompletion

python -m venv .venv
source .venv/bin/activate

# 按你的显卡/系统安装 PyTorch（参考 https://pytorch.org/get-started/locally/）
pip install torch torchaudio
pip install -r requirements.txt

# 下载并校验原版 Mapperatorinator-v32 基座
python restore_p6_base.py --checkpoint preserved_checkpoints/v1

# 启动 WebUI
python fill_webui.py --port 5001 --open-browser
```

---

## 目录结构

```text
Mugcompletion/
├── start.bat               # 一键检查依赖并启动 WebUI
├── install.bat             # 环境安装脚本（创建 .venv 并下载基座）
├── fill_webui.py           # WebUI 服务主入口
├── restore_p6_base.py      # 原版 v32 基座下载与 SHA-256 校验
├── requirements.txt        # 依赖清单
├── preserved_checkpoints/  # 内置 v1 / v2 模型权重
├── static/                 # 前端页面与打击音效
├── core/                   # 推理、谱面解析、导出与局部重写模块
├── configs/                # v32 推理配置
├── osuT5/                  # 模型架构与运行时
├── osu_diffusion/          # 上游配置与分词依赖
└── conditioning_prep/      # 原子文件与引导辅助
```

---

## 碎碎念

- 模型生成效果受随机种子影响比较大，如果刚开头写出来的段落不太满意，建议直接重试；v2模型不如v1稳定，仅作为实验性选项保留，一般来说推荐用v1。
- 第一次做深度学习相关的项目，一路下来从Mugdiffusion和Mapperatorinator获得了不少技术启发，仓库名Mugcompletion也是致敬一下Mugdiffusion。
- 作者b站 @黑前白屋

---

## 致谢与协议

- 模型底座来自 [OliBomby/Mapperatorinator](https://github.com/OliBomby/Mapperatorinator)（`Mapperatorinator-v32`）。
- 本项目遵循 [MIT License](LICENSE)。
