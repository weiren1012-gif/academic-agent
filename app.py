# -*- coding: utf-8 -*-
"""
学术智能助手（Manus 风格）后端
- 调 SiliconFlow 大模型 API（OpenAI 兼容）
- 任务：通用问答 / 写教案(生成 .docx) / 做 PPT(生成 .pptx) / 生成配图 / 生成视频(本地显卡 ComfyUI)
- 4 块 GPU 状态监控
"""
import os
import re
import json
import time
import uuid
import threading
import subprocess
import urllib.request
import urllib.error
import urllib.parse
from datetime import datetime

from flask import Flask, jsonify, request, send_from_directory, Response, stream_with_context

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
STATIC_DIR = os.path.join(BASE_DIR, "static")
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")

os.makedirs(OUTPUT_DIR, exist_ok=True)

app = Flask(__name__, static_folder=None)

# ---------- 配置 ----------

def load_config():
    cfg = {
        "port": 8200,
        "siliconflow": {
            "api_key": "",
            "base_url": "https://api.siliconflow.cn/v1",
            "chat_model": "deepseek-ai/DeepSeek-V3",
            "image_model": "black-forest-labs/FLUX.1-schnell",
        },
        "deepseek": {
            "api_key": "",
            "base_url": "https://api.deepseek.com/v1",
            "chat_model": "deepseek-v4-pro",
            "fast_model": "deepseek-v4-flash",
        },
        "comfyui": {"enabled": True, "instances": [], "t2v_workflow": "", "prompt_node_id": 105, "resolution_node_id": 115, "output_dir": ""},
    }
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            saved = json.load(f)
        for k in cfg:
            if k in saved:
                if isinstance(cfg[k], dict):
                    cfg[k].update(saved[k] or {})
                else:
                    cfg[k] = saved[k]
    except Exception:
        pass
    cfg["deepseek"]["api_key"] = (
        os.environ.get("DEEPSEEK_API_KEY") or cfg["deepseek"]["api_key"]
    ).strip()
    cfg["siliconflow"]["api_key"] = (
        os.environ.get("SILICONFLOW_API_KEY") or cfg["siliconflow"]["api_key"]
    ).strip()
    return cfg


CONFIG = load_config()
SF = CONFIG["siliconflow"]
DS = CONFIG["deepseek"]
COMFY = CONFIG["comfyui"]

# 对话模型默认用 DeepSeek（用户已购账号）；若未配置再回退 SiliconFlow
if DS["api_key"]:
    LLM = {"base_url": DS["base_url"], "api_key": DS["api_key"],
           "chat_model": DS["chat_model"], "fast_model": DS["fast_model"]}
else:
    LLM = {"base_url": SF["base_url"], "api_key": SF["api_key"],
           "chat_model": SF["chat_model"], "fast_model": SF["chat_model"]}

SYSTEM_PROMPT = (
    "你是「灵犀」，浙大城市学院人工智能与文化遗产国际科研合作基地的科研助手，"
    "由基地的 4 块 NVIDIA 显卡服务器驱动，通过 DeepSeek 大模型回答。\n"
    "你的职责：帮助教师和科研人员写教案、教学设计、做 PPT 大纲、润色论文、翻译、"
    "文献综述、解答学术问题、生成配图与视频，尤其擅长人工智能与文化遗产交叉领域。\n"
    "要求：用简体中文回答，语气亲切耐心、严谨专业，条理清晰，善用标题和列表；"
    "如果用户没给全信息（如学科、年级、课时），主动追问关键信息后再动手。"
)


def sse(event):
    return "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"


def http_json(url, method="GET", payload=None, headers=None, timeout=30):
    req = urllib.request.Request(url, method=method)
    if headers:
        for k, v in headers.items():
            req.add_header(k, v)
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, data=body, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:
        return None, str(e).encode()


# ---------- SiliconFlow 大模型 ----------

def _llm_headers():
    return {
        "Authorization": "Bearer " + LLM["api_key"],
        "Content-Type": "application/json",
    }


def llm_chat(messages, model=None, temperature=0.7, max_tokens=4096):
    """同步对话，返回完整文本。"""
    url = LLM["base_url"] + "/chat/completions"
    payload = {
        "model": model or LLM["chat_model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    code, data = http_json(url, "POST", payload, _llm_headers(), timeout=300)
    if code != 200:
        raise RuntimeError("模型调用失败(%s): %s" % (code, data.decode("utf-8", "ignore")[:300]))
    return json.loads(data)["choices"][0]["message"]["content"]


def llm_chat_stream(messages, model=None, temperature=0.7, max_tokens=4096):
    """流式对话，逐段 yield 文本。"""
    url = LLM["base_url"] + "/chat/completions"
    payload = {
        "model": model or LLM["chat_model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    req = urllib.request.Request(url, method="POST")
    for k, v in _llm_headers().items():
        req.add_header(k, v)
    req.data = json.dumps(payload).encode("utf-8")
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                    delta = obj["choices"][0].get("delta", {}).get("content")
                    if delta:
                        yield delta
                except Exception:
                    continue
    except urllib.error.HTTPError as e:
        raise RuntimeError("模型调用失败(%s): %s" % (e.code, e.read().decode("utf-8", "ignore")[:300]))


def sf_image(prompt, size="1024x1024"):
    """文本生成图片，返回保存到本地的文件名。"""
    url = SF["base_url"] + "/images/generations"
    payload = {
        "model": SF["image_model"],
        "prompt": prompt,
        "image_size": size,
        "num_inference_steps": 20,
    }
    code, data = http_json(url, "POST", payload, {"Authorization": "Bearer " + SF["api_key"], "Content-Type": "application/json"}, timeout=300)
    if code != 200:
        raise RuntimeError("图片生成失败(%s): %s" % (code, data.decode("utf-8", "ignore")[:300]))
    obj = json.loads(data)
    images = obj.get("images") or obj.get("data") or []
    if not images:
        raise RuntimeError("图片生成返回为空")
    item = images[0]
    b64 = item.get("b64_json") or item.get("url")
    if b64.startswith("http"):
        code2, raw = http_json(b64, timeout=300)
        if code2 != 200:
            raise RuntimeError("图片下载失败")
        fname = "image_%s.png" % uuid.uuid4().hex[:8]
        with open(os.path.join(OUTPUT_DIR, fname), "wb") as f:
            f.write(raw)
        return fname
    import base64
    fname = "image_%s.png" % uuid.uuid4().hex[:8]
    with open(os.path.join(OUTPUT_DIR, fname), "wb") as f:
        f.write(base64.b64decode(b64))
    return fname


# ---------- 意图识别 ----------

def detect_intent(text):
    t = text or ""
    if re.search(r"教案|教学设计|备课|教案设计|说课", t):
        return "lesson"
    if re.search(r"ppt|幻灯片|演示文稿|课件|pptx", t):
        return "ppt"
    if re.search(r"视频|短片|动画|做一段|生成视频", t):
        return "video"
    if re.search(r"配图|插图|图片|画|生成一张|生成图片|封面图|海报", t):
        return "image"
    return "chat"


# ---------- 文档生成 ----------

def extract_json(text):
    text = re.sub(r"```(json)?", "", text)
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def markdown_to_docx(md_text, title="教案"):
    from docx import Document
    from docx.shared import Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Microsoft YaHei"
    style.font.size = Pt(11)

    def add_runs(p, text):
        for seg in re.split(r"(\*\*.*?\*\*)", text):
            if not seg:
                continue
            if seg.startswith("**") and seg.endswith("**"):
                r = p.add_run(seg[2:-2])
                r.bold = True
            else:
                p.add_run(seg)

    for raw in md_text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        if line.startswith("# "):
            h = doc.add_heading(line[2:].strip(), level=1)
        elif line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=2)
        elif line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=3)
        elif re.match(r"^[-*]\s+", line):
            p = doc.add_paragraph(style="List Bullet")
            add_runs(p, re.sub(r"^[-*]\s+", "", line))
        elif re.match(r"^\d+[.、]\s*", line):
            p = doc.add_paragraph(style="List Number")
            add_runs(p, re.sub(r"^\d+[.、]\s*", "", line))
        else:
            p = doc.add_paragraph()
            add_runs(p, line)
    fname = "教案_%s.docx" % uuid.uuid4().hex[:8]
    path = os.path.join(OUTPUT_DIR, fname)
    doc.save(path)
    return fname


def build_pptx(slides, title="演示文稿"):
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    accent = RGBColor(0x2D, 0x5B, 0xFF)
    dark = RGBColor(0x1F, 0x29, 0x37)
    gray = RGBColor(0x55, 0x5F, 0x70)

    # 封面
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = accent
    bg.line.fill.background()
    tb = s.shapes.add_textbox(Inches(0.9), Inches(2.4), Inches(11.5), Inches(2.2))
    tf = tb.text_frame
    tf.text = title
    tf.paragraphs[0].font.size = Pt(44)
    tf.paragraphs[0].font.bold = True
    tf.paragraphs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    sub = s.shapes.add_textbox(Inches(0.95), Inches(4.8), Inches(11), Inches(0.8))
    sp = sub.text_frame
    sp.text = "由学术智能助手生成 · " + datetime.now().strftime("%Y-%m-%d")
    sp.paragraphs[0].font.size = Pt(16)
    sp.paragraphs[0].font.color.rgb = RGBColor(0xE0, 0xE7, 0xFF)

    # 内容页
    for idx, slide in enumerate(slides):
        s = prs.slides.add_slide(blank)
        bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(1.1))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent
        bar.line.fill.background()
        ttl = s.shapes.add_textbox(Inches(0.6), Inches(0.12), Inches(12), Inches(0.9))
        tp = ttl.text_frame
        tp.text = slide.get("title", "第%d页" % (idx + 1))
        tp.paragraphs[0].font.size = Pt(28)
        tp.paragraphs[0].font.bold = True
        tp.paragraphs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        body = s.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.7), Inches(5.5))
        bf = body.text_frame
        bf.word_wrap = True
        bullets = slide.get("bullets", []) or []
        if isinstance(bullets, str):
            bullets = [bullets]
        first = True
        for b in bullets:
            p = bf.paragraphs[0] if first else bf.add_paragraph()
            first = False
            p.text = ("• " + b) if b else ""
            p.font.size = Pt(20)
            p.font.color.rgb = dark
            p.space_after = Pt(10)
        if slide.get("notes"):
            note = s.shapes.add_textbox(Inches(0.8), Inches(6.6), Inches(11.7), Inches(0.7))
            np = note.text_frame
            np.text = "备注：" + str(slide["notes"])[:120]
            np.paragraphs[0].font.size = Pt(12)
            np.paragraphs[0].font.color.rgb = gray

    fname = "演示文稿_%s.pptx" % uuid.uuid4().hex[:8]
    path = os.path.join(OUTPUT_DIR, fname)
    prs.save(path)
    return fname


# ---------- ComfyUI 视频 ----------

def comfy_queue(instance):
    code, data = http_json(instance + "/queue", timeout=5)
    if code != 200:
        return None
    return json.loads(data)


def comfy_least_busy():
    best, best_len = None, 10 ** 9
    for inst in COMFY["instances"]:
        q = comfy_queue(instance=inst)
        if q is None:
            continue
        running = len(q.get("queue_running", []))
        pending = len(q.get("queue_pending", []))
        n = running * 10 + pending
        if n < best_len:
            best, best_len = inst, n
    return best


def comfy_generate_video(prompt, aspect="16:9 (Widescreen)"):
    wf_path = COMFY.get("t2v_workflow")
    if not wf_path or not os.path.exists(wf_path):
        raise RuntimeError("未找到视频工作流: %s" % wf_path)
    with open(wf_path, encoding="utf-8") as f:
        wf = json.load(f)
    prompt_node = COFY_get_node(wf, COMFY.get("prompt_node_id", 105))
    if prompt_node is None:
        raise RuntimeError("工作流中未找到提示词节点")
    if "widgets_values" in prompt_node and prompt_node["widgets_values"]:
        prompt_node["widgets_values"][0] = prompt
    res_node = COFY_get_node(wf, COMFY.get("resolution_node_id", 115))
    if res_node is not None and "widgets_values" in res_node and res_node["widgets_values"]:
        res_node["widgets_values"][0] = aspect

    inst = comfy_least_busy()
    if not inst:
        raise RuntimeError("4 个 ComfyUI 实例均不可用")

    client_id = uuid.uuid4().hex[:16]
    payload = {"prompt": wf, "client_id": client_id}
    code, data = http_json(inst + "/prompt", "POST", payload, timeout=30)
    if code != 200:
        raise RuntimeError("提交视频任务失败(%s): %s" % (code, data.decode("utf-8", "ignore")[:300]))
    pid = json.loads(data).get("prompt_id")
    if not pid:
        raise RuntimeError("提交失败：未返回 prompt_id")

    # 轮询直到完成
    deadline = time.time() + 1800
    while time.time() < deadline:
        time.sleep(6)
        code, data = http_json(inst + "/history/" + pid, timeout=15)
        if code != 200:
            continue
        hist = json.loads(data)
        if pid not in hist:
            continue
        status = hist[pid].get("status", {})
        if status.get("completed") or hist[pid].get("outputs"):
            outputs = hist[pid].get("outputs", {})
            for node_id, out in outputs.items():
                for media in (out.get("gifs") or []) + (out.get("videos") or []) + (out.get("images") or []):
                    fname = media.get("filename") or media.get("name")
                    if not fname:
                        continue
                    return inst, fname
        if status.get("status_str") == "error":
            raise RuntimeError("视频生成出错")
    raise RuntimeError("视频生成超时")


def COFY_get_node(wf, node_id):
    for n in wf.get("nodes", []):
        if n.get("id") == node_id:
            return n
    return None


def find_video_file(fname):
    out_dir = COMFY.get("output_dir") or ""
    candidates = [os.path.join(out_dir, fname)]
    if out_dir:
        for root, _, files in os.walk(out_dir):
            for fn in files:
                if fn == fname:
                    candidates.append(os.path.join(root, fn))
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


# ---------- GPU 状态 ----------

def gpu_status():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            gpus.append({
                "index": parts[0],
                "name": parts[1],
                "mem_used": parts[2],
                "mem_total": parts[3],
                "util": parts[4],
                "temp": parts[5],
            })
        return gpus
    except Exception:
        return []


# ---------- 路由 ----------

@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/static/<path:p>")
def static_files(p):
    return send_from_directory(STATIC_DIR, p)


@app.route("/files/<path:name>")
def download(name):
    return send_from_directory(OUTPUT_DIR, name, as_attachment=False)


@app.route("/api/gpus")
def api_gpus():
    return jsonify({"gpus": gpu_status(), "time": time.time()})


@app.route("/api/comfy/status")
def api_comfy():
    result = []
    for inst in COMFY["instances"]:
        q = comfy_queue(instance=inst)
        result.append({
            "instance": inst,
            "running": len(q["queue_running"]) if q else None,
            "pending": len(q["queue_pending"]) if q else None,
            "online": q is not None,
        })
    return jsonify(result)


@app.route("/api/agent", methods=["POST"])
def api_agent():
    data = request.get_json(force=True)
    message = (data.get("message") or "").strip()
    history = data.get("history") or []
    mode = data.get("mode") or detect_intent(message)

    def gen():
        if not LLM["api_key"]:
            yield sse({"type": "error", "text": "尚未配置大模型 API Key，请在 config.json 中填写 DeepSeek 或 SiliconFlow 的 Key。"})
            return
        if mode == "chat":
            yield from run_chat(message, history)
        elif mode == "lesson":
            yield from run_lesson(message, history)
        elif mode == "ppt":
            yield from run_ppt(message, history)
        elif mode == "image":
            yield from run_image(message, history)
        elif mode == "video":
            yield from run_video(message, history)
        else:
            yield from run_chat(message, history)

    return Response(stream_with_context(gen()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def build_messages(message, history, system):
    msgs = [{"role": "system", "content": system}]
    for h in history[-10:]:
        if h.get("role") in ("user", "assistant") and h.get("content"):
            msgs.append({"role": h["role"], "content": h["content"]})
    msgs.append({"role": "user", "content": message})
    return msgs


def run_chat(message, history):
    msgs = build_messages(message, history, SYSTEM_PROMPT)
    try:
        for chunk in llm_chat_stream(msgs):
            yield sse({"type": "content", "text": chunk})
    except Exception as e:
        yield sse({"type": "error", "text": str(e)})
    yield sse({"type": "done"})


def run_lesson(message, history):
    yield sse({"type": "status", "text": "正在分析需求并构思教案框架…"})
    sys = SYSTEM_PROMPT + "\n\n用户要写教案。请产出一份完整教案，用 Markdown 格式，结构包含：课题、学科、适用年级、课时、教学目标（知识与技能/过程与方法/情感态度价值观）、教学重难点、教学准备、教学过程（导入/新授/练习/小结/作业，分步骤）、板书设计、教学反思。务必完整详实。"
    msgs = build_messages(message, history, sys)
    buf = []
    try:
        for chunk in llm_chat_stream(msgs):
            buf.append(chunk)
            yield sse({"type": "content", "text": chunk})
        md = "".join(buf)
        fname = markdown_to_docx(md, "教案")
        yield sse({"type": "artifact", "name": fname, "label": "下载教案 Word 文档", "url": "/files/" + fname})
    except Exception as e:
        yield sse({"type": "error", "text": str(e)})
    yield sse({"type": "done"})


def run_ppt(message, history):
    yield sse({"type": "status", "text": "正在规划 PPT 大纲…"})
    sys = SYSTEM_PROMPT + "\n\n用户要做 PPT。请先输出一份演示文稿大纲，随后给出严格 JSON（不要任何多余文字）格式：\n[{\"title\":\"页标题\",\"bullets\":[\"要点1\",\"要点2\"],\"notes\":\"备注\"}]。内容控制在 6-12 页，覆盖封面之后的所有内容页。先输出 Markdown 大纲，再输出 JSON。"
    msgs = build_messages(message, history, sys)
    try:
        full = llm_chat(msgs, max_tokens=8192)
        slides = extract_json(full)
        if not slides:
            yield sse({"type": "error", "text": "未能解析出 PPT 结构，请换一种说法或提供主题。"})
            yield sse({"type": "done"})
            return
        # 展示大纲
        outline = [{"title": s.get("title", ""), "bullets": s.get("bullets", [])} for s in slides]
        yield sse({"type": "outline", "slides": outline})
        fname = build_pptx(slides, "演示文稿")
        yield sse({"type": "artifact", "name": fname, "label": "下载 PPT 文件 (.pptx)", "url": "/files/" + fname})
    except Exception as e:
        yield sse({"type": "error", "text": str(e)})
    yield sse({"type": "done"})


def run_image(message, history):
    if not SF["api_key"]:
        yield sse({"type": "error", "text": "配图功能需要 SiliconFlow 图片 API Key（当前未配置）。你也可以改用「生成视频」，用本地显卡生成。"})
        yield sse({"type": "done"})
        return
    yield sse({"type": "status", "text": "正在理解画面需求并生成配图…"})
    sys = SYSTEM_PROMPT + "\n\n用户想生成一张图片。请把需求改写成一段英文图片提示词（用于 AI 绘图），只输出提示词本身，不要多余说明，描述要包含主体、风格、构图、光线。"
    msgs = build_messages(message, history, sys)
    try:
        prompt = llm_chat(msgs, max_tokens=500, model=LLM["fast_model"]).strip()
        yield sse({"type": "status", "text": "提示词：" + prompt})
        fname = sf_image(prompt)
        yield sse({"type": "artifact", "name": fname, "label": "查看/下载配图", "url": "/files/" + fname, "kind": "image"})
    except Exception as e:
        yield sse({"type": "error", "text": str(e)})
    yield sse({"type": "done"})


def run_video(message, history):
    if not COMFY.get("enabled"):
        yield sse({"type": "error", "text": "视频功能未启用。"})
        yield sse({"type": "done"})
        return
    yield sse({"type": "status", "text": "正在改写视频提示词并寻找空闲显卡…"})
    sys = SYSTEM_PROMPT + "\n\n用户想生成一段视频。请把需求改写成一段英文视频提示词（用于文生视频模型），只输出提示词本身，描述主体、动作、镜头、氛围、光影，约 40-80 词。"
    msgs = build_messages(message, history, sys)
    try:
        prompt = llm_chat(msgs, max_tokens=500, model=LLM["fast_model"]).strip()
        yield sse({"type": "status", "text": "提示词：" + prompt})
        inst = comfy_least_busy()
        if not inst:
            yield sse({"type": "error", "text": "4 块显卡当前都不可用，请稍后再试。"})
            yield sse({"type": "done"})
            return
        yield sse({"type": "status", "text": "已分配到显卡实例 %s，开始生成视频（通常需要几分钟）…" % inst})
        inst2, fname = comfy_generate_video(prompt)
        local = find_video_file(fname)
        if local:
            out_name = "视频_%s_%s" % (uuid.uuid4().hex[:6], os.path.basename(local))
            out_path = os.path.join(OUTPUT_DIR, out_name)
            import shutil
            shutil.copy(local, out_path)
            yield sse({"type": "artifact", "name": out_name, "label": "下载/播放视频", "url": "/files/" + out_name, "kind": "video"})
        else:
            url = inst2 + "/view?filename=" + urllib.parse.quote(fname)
            yield sse({"type": "artifact", "name": fname, "label": "在线查看视频", "url": url, "kind": "video"})
    except Exception as e:
        yield sse({"type": "error", "text": str(e)})
    yield sse({"type": "done"})


if __name__ == "__main__":
    port = int(CONFIG.get("port", 8200))
    try:
        from waitress import serve
        serve(app, host="0.0.0.0", port=port, threads=16)
    except Exception:
        app.run(host="0.0.0.0", port=port, threaded=True)
