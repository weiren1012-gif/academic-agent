# 灵犀 · 科研助手

**浙大城市学院人工智能与文化遗产国际科研合作基地** 的科研助手，一个 Manus 风格的自助科研页面。

面向不熟悉计算机的教师与科研人员，通过网页聊天界面即可调用基地的 4 块 NVIDIA 显卡与 DeepSeek 大模型，完成学术任务。

## 功能

| 任务 | 说明 |
| --- | --- |
| ✍️ 写教案 | 生成完整教案（Word `.docx` 可下载） |
| 📊 做 PPT | 生成演示大纲，直接产出 `.pptx` 文件 |
| 💬 学术问答 | 润色、翻译、文献综述等通用对话 |
| 🎨 生成配图 | 通过 SiliconFlow 图片模型生成（需配置 Key） |
| 🎬 生成视频 | 调用本地 ComfyUI（MiniMax H3）文生视频 |

页面顶部实时显示 4 块 GPU 的利用率、显存与温度。

## 架构

- 后端：Flask（`app.py`），SSE 流式对话 + 任务流水线
- 前端：单页 `static/index.html`（原生 JS，无构建）
- 大模型：DeepSeek（OpenAI 兼容 API），可回退 SiliconFlow
- GPU：nvidia-smi 监控 + ComfyUI 视频工作流
- 外网：cloudflared 快速隧道

## 部署

1. 安装依赖：`pip install flask waitress python-pptx python-docx`
2. 复制配置：`cp config.example.json config.json`，填入 API Key
3. 启动：`./run.sh`（监听 `0.0.0.0:8200`）
4. 内网穿透：`./tunnel.sh`（cloudflared）
5. 开机自启：将 `run.sh` / `tunnel.sh` 加入 crontab `@reboot`

## 配置说明（config.json）

- `deepseek.api_key`：DeepSeek 平台 Key（对话/教案/PPT 用）
- `siliconflow.api_key`：SiliconFlow Key（生成配图用，可选）
- `comfyui.instances`：ComfyUI 实例地址列表（自动选空闲显卡）
- `comfyui.t2v_workflow`：文生视频工作流 JSON 路径
