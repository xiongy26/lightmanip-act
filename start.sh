#!/usr/bin/env bash
# LightManip ACT 一键启动：策略服务(8765) + 页面服务(8000) + 自动打开浏览器
set -u
cd "$(dirname "$0")"

# 仓库里机械臂模型以 base64 文本存放（GitHub 接口限制），首次运行自动还原
for f in app/assets/x5/*.glb.b64; do
  out="${f%.b64}"
  [ -f "$out" ] || base64 -d "$f" > "$out"
done

if [ ! -f outputs/best.pt ]; then
  echo "❌ 没找到模型文件 outputs/best.pt"
  echo "   请把训练好的 best.pt 放到本目录的 outputs/ 文件夹里，再运行 ./start.sh"
  exit 1
fi

# Find a Python with torch: this folder's .venv first, then the training
# scripts folder from the earlier package (so torch need not be reinstalled).
PY=""
for cand in "${ACT_PYTHON:-}" .venv/bin/python \
            ../lightmanip-act-scripts/.venv/bin/python \
            "$HOME/下载/lightmanip-act-scripts/.venv/bin/python" \
            "$HOME/Downloads/lightmanip-act-scripts/.venv/bin/python" \
            python3; do
  [ -n "$cand" ] || continue
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import torch" 2>/dev/null; then
    PY="$cand"; break
  fi
done

if [ -z "$PY" ]; then
  echo "❌ 没找到装了 torch 的 Python（已查本目录 .venv 和 ~/下载/lightmanip-act-scripts/.venv）。"
  echo "   首次运行请先装依赖（见 README）："
  echo "     python3 -m venv .venv && source .venv/bin/activate"
  echo "     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124"
  echo "     pip install -r requirements.txt"
  echo "   或者用 ACT_PYTHON=/path/to/python ./start.sh 指定已有环境。"
  exit 1
fi
echo "使用 Python：$PY"

echo "启动策略服务（8765）和页面服务（8000）… Ctrl+C 全部停止"
"$PY" serve_policy.py --ckpt outputs/best.pt --port 8765 &
POLICY_PID=$!
"$PY" -m http.server 8000 --bind 127.0.0.1 --directory app >/dev/null 2>&1 &
WEB_PID=$!
trap 'kill $POLICY_PID $WEB_PID 2>/dev/null; exit 0' INT TERM

sleep 2
if ! kill -0 $POLICY_PID 2>/dev/null; then
  echo "❌ 策略服务启动失败，看上面的报错（常见：best.pt 与 model.py 版本不匹配）"
  kill $WEB_PID 2>/dev/null
  exit 1
fi

URL="http://127.0.0.1:8000/"
echo "页面地址：$URL"
command -v xdg-open >/dev/null && xdg-open "$URL" >/dev/null 2>&1 &
echo "浏览器打开后，点左上角「🤖 ACT 模型控制」面板的「▶ 开始」即可。"
wait $POLICY_PID $WEB_PID
