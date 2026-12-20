# MyLeNet-5 交互式网页后端服务（直接调用你自己的 MyLenet.py 与 mylenet_weights.pth）
# 零额外依赖：仅使用 Python 内置 http.server + PyTorch + 你自己写的 MyLenet.py
#
# 运行方法：
#   python web_server.py
# 然后在浏览器打开：http://127.0.0.1:8000

import base64
import json
import os
import struct
import sys
import time
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import torch
from torch.nn import functional as F
from torchvision import datasets

# 确保可以从当前目录导入你写的 MyLenet.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from MyLenet import mylenet  # 直接导入你自己写的模型类！

WEIGHTS_PATH = os.path.join(BASE_DIR, "mylenet_weights.pth")
WEIGHTS_JS_PATH = os.path.join(BASE_DIR, "weights_data.js")
DATA_DIR = os.path.join(BASE_DIR, "Mylenet_data")
HTML_FILE = "lenet_visualizer.html"


def load_user_model():
    """加载你亲手编写的 mylenet 模型与训练好的权重 mylenet_weights.pth"""
    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(f"未找到权重文件 {WEIGHTS_PATH}，请先运行 MyLenet.py 完成训练！")
    model = mylenet()
    state_dict = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def center_28x28_tensor(grid_28):
    """与 MNIST 官方一致的质心居中算法：把鼠标在 28x28 画板上写的字居中，显著提升识别率"""
    mass = grid_28.sum().item()
    if mass <= 1e-6:
        return grid_28
    # 找到有效笔画边界，若太靠边或太大，等比缩放到 20x20 再按质心居中
    ys_idx, xs_idx = torch.where(grid_28 > 0.05)
    if ys_idx.numel() == 0:
        return grid_28
    y0, y1 = ys_idx.min().item(), ys_idx.max().item()
    x0, x1 = xs_idx.min().item(), xs_idx.max().item()
    crop = grid_28[y0:y1 + 1, x0:x1 + 1]
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    new_h = max(1, min(20, int(round(h * scale))))
    new_w = max(1, min(20, int(round(w * scale))))
    resized = F.interpolate(
        crop.unsqueeze(0).unsqueeze(0),
        size=(new_h, new_w),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)

    canvas = torch.zeros((28, 28), dtype=torch.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized

    # 按亮度质心平移到画布正中心 (13.5, 13.5)
    ys = torch.arange(28, dtype=torch.float32).unsqueeze(1)
    xs = torch.arange(28, dtype=torch.float32).unsqueeze(0)
    m = canvas.sum()
    cy = (canvas * ys).sum() / m
    cx = (canvas * xs).sum() / m
    shift_y = int(round(13.5 - cy.item()))
    shift_x = int(round(13.5 - cx.item()))

    shifted = torch.zeros_like(canvas)
    for r in range(28):
        nr = r + shift_y
        if 0 <= nr < 28:
            for c in range(28):
                nc = c + shift_x
                if 0 <= nc < 28:
                    shifted[nr, nc] = canvas[r, c]
    return shifted


def forward_with_internals(model, pixels_784, auto_center=True):
    """直接调用你的 mylenet 各层执行前向推理，并返回每一层的真实特征图、激活值与 10 类概率"""
    t0 = time.perf_counter()
    grid = torch.tensor(pixels_784, dtype=torch.float32).reshape(28, 28).clamp(0.0, 1.0)
    used_grid = center_28x28_tensor(grid) if auto_center else grid
    x = used_grid.unsqueeze(0).unsqueeze(0)  # (1, 1, 28, 28)

    with torch.no_grad():
        c1 = F.relu(model.conv1(x))          # (1, 6, 28, 28)
        p1 = model.pool1(c1)                 # (1, 6, 14, 14)
        c2 = F.relu(model.conv2(p1))         # (1, 16, 10, 10)
        p2 = model.pool2(c2)                 # (1, 16, 5, 5)
        flat = model.flatten(p2)             # (1, 400)
        f1 = F.relu(model.linear1(flat))     # (1, 120)
        f2 = F.relu(model.linear2(f1))       # (1, 84)
        logits = model.linear3(f2)           # (1, 10)
        probs = F.softmax(logits, dim=1)     # (1, 10)

    probs_list = probs.squeeze(0).tolist()
    logits_list = logits.squeeze(0).tolist()
    pred_digit = int(torch.argmax(probs, dim=1).item())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # 为压缩传输体积且保证可视化精度，数值保留 3 位小数
    def pack_maps(t):
        return [[[round(v, 3) for v in row] for row in ch] for ch in t.squeeze(0).tolist()]

    return {
        "engine": "pytorch",
        "elapsed_ms": round(elapsed_ms, 2),
        "pred": pred_digit,
        "confidence": round(probs_list[pred_digit] * 100.0, 2),
        "probs": [round(p, 6) for p in probs_list],
        "logits": [round(z, 3) for z in logits_list],
        "input_used": [[round(v, 3) for v in row] for row in used_grid.tolist()],
        "conv1": pack_maps(c1),
        "pool1": pack_maps(p1),
        "conv2": pack_maps(c2),
        "pool2": pack_maps(p2),
        "fc1": [round(v, 3) for v in f1.squeeze(0).tolist()],
        "fc2": [round(v, 3) for v in f2.squeeze(0).tolist()],
    }


def export_offline_weights_js(model):
    """把你的 mylenet_weights.pth + 0~9 真实 MNIST 测试样例导出为 weights_data.js，
    这样即便直接双击 lenet_visualizer.html（不开 Python 后端）也能用你的真实权重丝滑运行！"""
    sd = model.state_dict()
    encoded = {}
    for k, tensor in sd.items():
        arr = tensor.detach().cpu().contiguous().to(torch.float32).flatten().tolist()
        raw_bytes = struct.pack(f"<{len(arr)}f", *arr)
        encoded[k] = {
            "shape": list(tensor.shape),
            "b64": base64.b64encode(raw_bytes).decode("ascii"),
        }

    # 从本地测试集提取 0~9 每个数字各 1 张清晰样例，方便用户在网页一键测试
    samples = {}
    if os.path.exists(DATA_DIR):
        try:
            test_raw = datasets.MNIST(root=DATA_DIR, train=False, download=False)
            for idx in range(len(test_raw)):
                lbl = int(test_raw.targets[idx].item())
                if lbl not in samples:
                    pixels = (test_raw.data[idx].float() / 255.0).flatten().tolist()
                    samples[str(lbl)] = [round(v, 3) for v in pixels]
                if len(samples) == 10:
                    break
        except Exception:
            pass

    # 提取 conv1 的 6 个 5x5 真实学到的卷积核，供网页可视化
    conv1_kernels = [
        [[round(v, 3) for v in row] for row in ch]
        for ch in model.conv1.weight.detach().cpu().squeeze(1).tolist()
    ]

    payload = {
        "total_params": sum(p.numel() for p in model.parameters()),
        "weights": encoded,
        "conv1_kernels": conv1_kernels,
        "samples": samples,
    }
    js_content = "// 自动由 web_server.py 从你的 mylenet_weights.pth 导出，供离线双击 HTML 时无缝运行\n"
    js_content += "window.MYLENET_BUNDLE = " + json.dumps(payload, separators=(",", ":")) + ";\n"
    with open(WEIGHTS_JS_PATH, "w", encoding="utf-8") as f:
        f.write(js_content)
    print(f"[导出完成] 已同步离线权重包 -> {WEIGHTS_JS_PATH} ({os.path.getsize(WEIGHTS_JS_PATH) / 1024:.1f} KB)")


MODEL = load_user_model()


class LeNetHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=BASE_DIR, **kwargs)

    def log_message(self, format, *args):
        # 仅保留关键 API 日志，保持终端整洁
        if "/api/" in (args[0] if args else ""):
            super().log_message(format, *args)

    def do_GET(self):
        if self.path == "/" or self.path == "":
            self.path = "/" + HTML_FILE
        if self.path == "/api/health":
            self._send_json({"ok": True, "engine": "pytorch", "params": sum(p.numel() for p in MODEL.parameters())})
            return
        super().do_GET()

    def do_POST(self):
        if self.path == "/api/predict":
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            try:
                data = json.loads(body.decode("utf-8"))
                pixels = data.get("pixels", [])
                auto_center = bool(data.get("auto_center", True))
                if len(pixels) != 784:
                    self._send_json({"error": "pixels length must be 784"}, status=400)
                    return
                res = forward_with_internals(MODEL, pixels, auto_center=auto_center)
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return
        self.send_error(404)

    def _send_json(self, obj, status=200):
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)


if __name__ == "__main__":
    export_offline_weights_js(MODEL)
    if "--export-only" in sys.argv:
        sys.exit(0)

    port = 8000
    url = f"http://127.0.0.1:{port}/{HTML_FILE}"
    server = ThreadingHTTPServer(("127.0.0.1", port), LeNetHandler)
    print(f"============================================================")
    print(f"  MyLeNet-5 交互式神经网络实验室已启动！")
    print(f"  模型来源: MyLenet.py + mylenet_weights.pth (总参数: {sum(p.numel() for p in MODEL.parameters()):,})")
    print(f"  访问地址: {url}")
    print(f"  按 Ctrl+C 停止服务")
    print(f"============================================================")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
        server.server_close()
