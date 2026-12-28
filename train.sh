#!/usr/bin/env bash
# LightManip ACT 一键训练
# 用法:
#   ./train.sh              # 正式训练 150000 步（约 150 分钟 @ RTX 4060 Ti，500 条数据）
#   ./train.sh 2000         # 冒烟训练 2000 步（约 2 分钟）
#   ./train.sh 100000 data/act_apple_plate_v2.npz   # 指定步数和数据
set -u
cd "$(dirname "$0")"

STEPS="${1:-150000}"
DATA="${2:-data/act_apple_plate_v3.npz}"

if [ ! -f "$DATA" ]; then
  echo "❌ 没找到训练数据 $DATA"
  echo "   请把 act_apple_plate_v3.npz 放到本目录的 data/ 文件夹里，再运行 ./train.sh"
  exit 1
fi

# 找装了 torch 的 Python：本目录 .venv 优先，其次之前的脚本包 .venv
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
  echo "❌ 没找到装了 torch 的 Python。首次运行请先装依赖："
  echo "     python3 -m venv .venv && source .venv/bin/activate"
  echo "     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124"
  echo "     pip install -r requirements.txt"
  exit 1
fi

echo "🐍 Python: $PY"
"$PY" -c "import torch; print('🔥 torch', torch.__version__, '| CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "📦 数据: $DATA"
echo "🎯 步数: $STEPS（checkpoint 保存到 outputs/best.pt 和 outputs/last.pt）"
echo

"$PY" check_data.py "$DATA" || exit 1
echo
exec "$PY" train_act.py --data "$DATA" --steps "$STEPS"
