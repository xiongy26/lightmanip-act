# LightManip ACT 一体程序

训练、部署、页面全在一个包里。把训好的模型放到指定位置，一条命令启动，
在页面上点按钮就能让 ACT 模型闭环控制左臂抓苹果放到盘子上。

## 快速开始（Ubuntu）

1. 解压本包，进入目录。
2. **把训练好的模型放到 `outputs/best.pt`**（就是这个位置，文件名必须是 `best.pt`）。
3. 首次运行装依赖（`start.sh` 会自动找本目录 `.venv`、以及 `~/下载/lightmanip-act-scripts/.venv` 里已装好的 torch，找到就不用重装，也不要拷贝 `.venv`）：

   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   pip install -r requirements.txt
   ```

4. 一条命令启动：

   ```bash
   ./start.sh
   ```

   它会同时启动策略服务（8765）和页面服务（8000），并自动打开浏览器。
   `Ctrl+C` 全部停止。
5. 页面顶部中央有「🤖 ACT 模型控制」面板，点 **▶ 开始**：
   苹果和盘子按采集时的随机分布摆放，左臂由模型闭环控制；
   面板实时显示状态（连接中/运行中/成功/失败/超时）。点 **■ 停止** 随时停，
   再点开始就是新一局。点开始会自动切到训练数据采集时的 Studio 场景
   （页面默认的 Christmas 场景模型没见过），不用手动切换。
   面板有「释放辅助」开关（默认开）：模型夹着苹果在盘边僵持约 1 秒不松手时，
   部署端自动开夹爪放下并回位，状态会标注「释放辅助触发」；关掉则纯模型闭环。

## 目录结构

```
lightmanip-act-app/
├── start.sh            # 一键启动
├── app/                # LightManip 页面（已集成 ACT 控制面板）
│   ├── index.html
│   ├── act_deploy.js   # 页面侧闭环逻辑（已作为普通脚本集成，无需控制台）
│   └── assets/x5/      # ARX X5 模型
├── outputs/            # ★ 把 best.pt 放这里
├── data/               # 训练数据放这里（act_apple_plate_v3.npz）
├── train_act.py        # 训练
├── model.py            # ACT 模型（空间 token 版）
├── dataset.py / policy.py / check_data.py
├── serve_policy.py     # 策略服务（start.sh 自动启动，一般不用手动跑）
└── requirements.txt
```

## 正式训练（还没训完的话）

把合并好的 `act_apple_plate_v3.npz` 放进 `data/`，然后：

```bash
source .venv/bin/activate
python train_act.py --data data/act_apple_plate_v3.npz --steps 150000
```

训完 `outputs/best.pt` 自动生成，直接 `./start.sh` 即可。
（2000 步冒烟约 2 分钟；100k 步按实测约 1000 步/分钟，约 100 分钟。）

## 常见问题

- **提示没找到 outputs/best.pt**：模型没放对位置，确认路径是 `outputs/best.pt`。
- **点开始显示「失败（连不上策略服务）」**：确认 `./start.sh` 的终端还开着；
  8765 端口被占时先关掉旧的 serve_policy 进程。
- **策略服务启动时报 state_dict 不匹配**：checkpoint 是旧版 model.py 训的，
  需用本包 model.py 重新训练。
- **模型抓不准/超时**：2000 步冒烟模型大概率抓不准，先训满 100k 步；
  ACT 只会这一个任务、只认采集分布内的摆放。
- **页面原有功能**：脚本抓取、装配场景、动作选择面板都保留，
  ACT 面板只是顶部中央多了一个入口，互不影响（ACT 运行中别同时点脚本动作）。


## GitHub 更新

```bash
git pull
./start.sh
```

模型（outputs/*.pt）和数据（data/*.npz）不进仓库，pull 不会覆盖。机械臂 GLB 在仓库中以 .b64 文本存放，start.sh 首次运行自动还原。

## 一键训练

把 `act_apple_plate_v3.npz` 放到 `data/` 后：

```bash
./train.sh          # 正式训练 150000 步（500 条 v3 数据）
./train.sh 2000     # 冒烟训练 2000 步
```

脚本自动找装了 torch 的 Python（本目录 `.venv` 或之前的脚本包 `.venv`）、检查数据、显示 GPU，然后开始训练。checkpoint 在 `outputs/best.pt`。
