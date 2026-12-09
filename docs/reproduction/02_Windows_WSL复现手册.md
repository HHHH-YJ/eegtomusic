# 02 · Windows / WSL 复现手册（含每步命令 + 踩坑预警）

> 项目：`github.com/jqin4749/EEG-to-Music`
> 目标读者：在 Windows 11 上从零跑通整个 5 步流水线。
> **强烈建议走 WSL2 路线**（理由见下）。原生 Windows 路线作为备选。

---

## 📋 目录

- [0. 前置条件检查](#0-前置条件检查)
- [1. 路线选择：WSL2 vs 原生 Windows](#1-路线选择)
- [2. 环境搭建（WSL2 主路线）](#2-环境搭建)
- [3. 数据集下载与放置](#3-数据集下载与放置)
- [4. 配置文件修改清单（必改！）](#4-配置文件修改清单必改)
- [5. 跑通五步流水线](#5-跑通五步流水线)
- [6. 验证结果](#6-验证结果)
- [7. 踩坑大全（Troubleshooting）](#7-踩坑大全)

---

## 0. 前置条件检查

### 0.1 硬件

| 资源 | 最低 | 推荐 | 说明 |
|---|---|---|---|
| **GPU** | RTX 3060 12GB | RTX 4090 24GB / A100 | **必须有 NVIDIA 显卡**；预训练 batch=60 极吃显存 |
| **显存** | 12GB（batch 调小） | 24GB+ | batch_size=60 大约要 24GB+ |
| **内存** | 32GB | 64GB | 数据加载会把多个 `.mat` 读进内存 |
| **硬盘** | 50GB 空闲 | 100GB+ | 数据集 + AudioLDM 权重(~3.5GB) + 中间特征 |
| **GPU 架构** | Turing(RTX 20xx) | Ampere+(RTX 30xx) | bf16 混合精度需要 Ampere+，老卡要改 fp16 |

> ⚠️ **没有 N 卡怎么办？** 可以用 CPU 跑，但预训练 30000 步可能要好几周，不现实。可以考虑租云 GPU（AutoDL / Colab / Lambda）。

### 0.2 检查你的 GPU 驱动

```powershell
# 在 Windows PowerShell 里
nvidia-smi
```
能看到显卡型号和驱动版本即可。**Windows 侧装好 NVIDIA 驱动，WSL2 就能直接用 GPU**（不需要在 WSL 里单独装 CUDA 驱动）。

---

## 1. 路线选择

| | WSL2（推荐 ✅） | 原生 Windows |
|---|---|---|
| PyTorch CUDA 编译 | 顺 | 经常踩坑 |
| `num_workers` 多进程 | 正常 | 容易卡死/爆内存 |
| AudioLDM 依赖安装 | 顺 | 冲突多 |
| 路径分隔符 | Linux 风格 `/` | 要小心 `\` vs `/` |
| 文件 IO 速度 | 快（数据放 WSL 内） | 慢（跨文件系统更慢） |
| 学习成本 | 需要会用命令行 | 直观 |

**结论：除非你有强烈理由，否则用 WSL2。** 下面主推 WSL2，原生 Windows 的差异在每节末尾提示。

---

## 2. 环境搭建

### 2.1 安装 WSL2 + Ubuntu（如果还没装）

```powershell
# Windows PowerShell（管理员）
wsl --install -d Ubuntu-22.04
```
重启后设置 Linux 用户名密码。进入 Ubuntu：

```bash
# 在 WSL 里验证 GPU 可见
nvidia-smi    # 应该能看到你的显卡
```

### 2.2 安装 Miniconda

```bash
# WSL 里执行
cd ~
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda3
# 激活
source $HOME/miniconda3/bin/activate
conda init bash
source ~/.bashrc
# 验证
conda --version
```

### 2.3 克隆项目

```bash
mkdir -p ~/projects && cd ~/projects
git clone https://github.com/jqin4749/EEG-to-Music.git
cd EEG-to-Music
```

### 2.4 创建 conda 环境（⚠️ 改 Python 版本！）

`env.yaml` 里写的是 `python=3.13`，**但 AudioLDM 和很多依赖在 3.13 上没有预编译包**，强烈建议改成 **3.10**：

```bash
# 先备份
cp env.yaml env.yaml.bak

# 把 python=3.13 改成 3.10（用 sed 一行搞定）
sed -i 's/python=3.13/python=3.10/' env.yaml
```

然后创建环境：

```bash
conda env create -f env.yaml
conda activate eegmusic
```

> 🔴 **第一坑预警**：这一步大概率会因为依赖冲突报错。AudioLDM 的依赖和 `env.yaml` 的依赖可能打架。如果失败，见 [§7 踩坑大全](#7-踩坑大全) 的「环境装不上」一节，改用手动分步装。

### 2.5 验证 PyTorch 能用 GPU

```bash
python -c "import torch; print('torch', torch.__version__); print('CUDA OK?', torch.cuda.is_available()); print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```
必须看到 `CUDA OK? True`。如果是 False，说明 torch 装成了 CPU 版——见踩坑大全。

### 2.6 安装 AudioLDM（关键且最容易出事）

```bash
cd ~/projects
git clone https://github.com/haoheliu/AudioLDM.git
cd AudioLDM
pip install -e .
```

验证：

```bash
python -c "from audioldm import build_model; print('AudioLDM import OK')"
```

> 🔴 **第二坑预警**：AudioLDM 的 `setup.py` 会**强制覆盖 torch / transformers 版本**，可能把刚装好的环境搞坏。两个对策（二选一）：
> - **对策 A（推荐）**：装 AudioLDM 时加 `--no-deps`，手动补它缺的包：
>   ```bash
>   pip install -e . --no-deps
>   pip install pytorch-lightning omegaconf einops jinja2 soundfile audiogram-autoencoder  # 按报错补
>   ```
> - **对策 B**：先装 AudioLDM，再 `pip install -e .` 装本项目，让本项目覆盖回去。

### 2.7 配置 Weights & Biases（替换泄露的 key！）

仓库代码里硬编码了作者的 wandb key（`9de39204...`，已公开泄露）。**你必须换成自己的**：

1. 注册 [wandb.ai](https://wandb.ai)，在 [wandb.ai/authorize](https://wandb.ai/authorize) 复制你的 key。
2. 设环境变量（推荐，最干净）：
   ```bash
   echo 'export WANDB_API_KEY="你的key"' >> ~/.bashrc
   source ~/.bashrc
   ```
3. 改代码（把硬编码 key 删掉，改用环境变量）：
   ```bash
   cd ~/projects/EEG-to-Music
   sed -i "s/wandb.login(key='9de392043752f2ea0fcbb41b4242fa4388cae47f')/wandb.login()/" scripts/pretrain.py scripts/align.py
   ```
4. 验证登录：
   ```bash
   python -c "import wandb; wandb.login(); print('W&B login OK')"
   ```

### 原生 Windows 差异（2.x）

- 装 Miniconda 的 Windows 版（不要用 WSL）。
- 路径用 `C:\...`，但 conda 命令一样。
- `num_workers` 必须设为 `0` 或 `2`（Windows 多进程在 DataLoader 里非常容易卡死，见 §4）。

---

## 3. 数据集下载与放置

好消息：**NMED-T 和 NMED-H 都是公开数据集，直接下载，不需要申请**。

### 3.1 NMED-H（Hindi，48 人 × 4 首印度歌）

来源：Stanford Digital Repository
🔗 <https://purl.stanford.edu/sd922db3535>（也可经 <https://exhibits.stanford.edu/data/catalog/sd922db3535>）

下载页面里会提供 `.zip` 或分卷，包含：
- EEG 的 `.mat` 文件
- 对应的音乐 `.wav`

### 3.2 NMED-T（Tempo，20 人 × 10 首欧美歌）

来源：Blair Kaneshiro 实验室的 GitHub 仓库
🔗 <https://github.com/blairkan/NMEDT-illustrative-2017>（README 里有数据下载链接 + 说明）
论文：<https://archives.ismir.net/ismir2017/paper/000198.pdf>

### 3.3 按代码期望的目录结构摆放

代码（`src/eegmusic/datasets/nmed.py`）期望这样的结构——**严格按这个摆**：

```
NMED/                          ← data_path 指向这里
├── H/                         ← NMED-H
│   ├── music/
│   │   ├── ainvayi_ainvayi.wav
│   │   ├── daaru_desi.wav
│   │   ├── haule_haule.wav
│   │   └── malang.wav
│   └── data_processed/        ← 放 .mat 文件
│       └── *.mat
└── T/                         ← NMED-T
    ├── music/
    │   ├── first_fires.wav
    │   ├── oino.wav
    │   ├── tiptoes.wav
    │   ├── careless_love.wav
    │   ├── lebanese_blonde.wav
    │   ├── canopee.wav
    │   ├── doing_yoga.wav
    │   ├── until_the_sun_needs_to_rise.wav
    │   ├── silent_shout.wav
    │   └── the_last_thing_you_should_do.wav
    └── data_processed/
        └── *.mat
```

> 🔴 **第三坑预警（最致命）**：代码对 `.mat` 文件的**内部 key 格式**有硬性要求：
> - NMED-T：要能读出 `subs{歌曲id}` 和 `data{歌曲id}` 两个键，`data` 形状 `[125, 时间点, 被试数]`
> - NMED-H：要能读出 `subs{id}_{a|b}` 和 `data{id}_{a|b}`（a/b 是两次重复）
>
> 下载下来的原始数据**可能不是这个格式**（字段名、形状可能不同）。如果加载报错，你要写个预处理脚本把 `.mat` 转成上面这个结构。**这是复现最容易卡住的地方**，建议先单独写个小脚本测试能否成功 `scipy.io.loadmat` 并取到对应字段。

建议放数据的位置（WSL 内部，IO 最快）：

```bash
mkdir -p ~/projects/EEG-to-Music/data/NMED
# 把下载解压后的 H/ 和 T/ 移进去
mv /mnt/c/Users/admin/Downloads/NMED/H ~/projects/EEG-to-Music/data/NMED/
mv /mnt/c/Users/admin/Downloads/NMED/T ~/projects/EEG-to-Music/data/NMED/
```

---

## 4. 配置文件修改清单（必改！）

进项目目录，依次改这些配置：

```bash
cd ~/projects/EEG-to-Music
```

### 4.1 `configs/pretrain.yaml`（预训练）

至少改这几项：

```yaml
data_path: /home/<你的用户名>/projects/EEG-to-Music/data/NMED   # ← 改成你的绝对路径
working_dir: /home/<你的用户名>/projects/EEG-to-Music            # ← 改成你的
cache_dir: /home/<你的用户名>/projects/EEG-to-Music/cache

# 根据你的显存调整 batch_size（README 默认 60，太大会 OOM）
batch_size: 60        # 24GB 显存可以试 60；12GB 改成 8~16

# bf16 需要 Ampere+(RTX30xx+)；老卡改 fp16
mixed_precision: bf16

# num_workers 在 Windows 原生必须降到 0~2；WSL/Linux 可保留但建议 4~8
# （这个参数可能在 yaml 里没有，可能写死在脚本里，见 4.5）
```

### 4.2 `configs/align.yaml`（对齐）

```yaml
pretrain_model_path: <指向 Step1 输出的 pretrained/ 目录>
data_path: /home/<你的用户名>/projects/EEG-to-Music/data/NMED
working_dir: /home/<你的用户名>/projects/EEG-to-Music
cache_dir: /home/<你的用户名>/projects/EEG-to-Music/cache

batch_size: 60        # 同样按显存调
mixed_precision: bf16
```

### 4.3 脚本里的硬编码路径（README 明确警告）

`generate_eeg_features.py`、`recon_music.py`、`eval_embspace.py`、`eval_results.py` 里都有**写死的路径**。逐个打开，搜 `data_path`、`output`、`/` 开头的绝对路径，改成你的：

```bash
# 快速查看哪些脚本有硬编码路径
grep -n "\.mat\|/home\|/data\|results/" scripts/*.py
```

### 4.4 降低 DataLoader 的 num_workers（防止卡死/爆内存）

代码里 `pretrain.py` 用 `num_workers=10`、`align.py` 用 `num_workers=20`。这俩对 Windows 原生和低配机器都太高：

```bash
# WSL/Linux：建议降到 4~8
sed -i 's/num_workers=10/num_workers=4/' scripts/pretrain.py
sed -i 's/num_workers=20/num_workers=4/' scripts/align.py

# 原生 Windows：必须改成 0（否则大概率卡死）
# 手动编辑把 num_workers 改成 0
```

### 4.5 检查 `transformers` 版本

`env.yaml` 锁了 `transformers=4.49.0`。Whisper 加载需要这个版本兼容。如果报 Whisper 相关错，确认：
```bash
python -c "import transformers; print(transformers.__version__)"  # 应是 4.49.0
```

---

## 5. 跑通五步流水线

> 建议先跑 **Step 2（对齐）的一个最小子集**验证环境，再回头跑 Step 1（预训练，最耗时）。

### Step 1 · 预训练（最吃算力，可能跑几小时~一天）

```bash
cd ~/projects/EEG-to-Music
python scripts/pretrain.py --config configs/pretrain.yaml
```

- 30000 步、batch=60
- 输出：`{working_dir}/results/eeg_music_pretrain/{时间戳}/pretrained/`
- 监控：去你自己的 wandb 网页看 `train_loss` 曲线

> 💡 **省时技巧**：先把 `max_train_steps` 改成 1000 跑通验证流程，确认没报错，再改回 30000 正式跑。

### Step 2 · 对齐（CLIP 式）

```bash
python scripts/align.py --config configs/align.yaml
```
- 输出：`{working_dir}/results/eeg_music_align/{时间戳}/pretrained/`
- 把这个路径填到后续脚本的 `pretrain_model_path`

### Step 3 · 提取 EEG 嵌入 + 拟合岭回归

```bash
# 先编辑脚本里的路径（见 4.3）
python scripts/generate_eeg_features.py
```
- 拟合 `Ridge(alpha=0.1)`，几秒~几分钟
- 输出 EEG 嵌入特征文件

### Step 4 · AudioLDM 生成音乐

```bash
# 同样先改脚本里的路径
python scripts/recon_music.py
```
- AudioLDM 100 步扩散生成，每条样本几秒~十几秒
- 输出：`.wav` 音乐文件 🎧

### Step 5 · 评估

```bash
# 嵌入层指标（识别准确率）
python scripts/eval_embspace.py

# 音频层指标（CLAP分数/SSIM/PSNR/曲风分类）
python scripts/eval_results.py

# 对照组：真实音频走同一管线
python scripts/eval_embspace_upperbound.py
```

---

## 6. 验证结果

跑完后，对照论文表格看你的指标是否接近（README 主结果）：

| 指标 | 论文值 | 你复现应该接近 |
|---|---|---|
| CLAP ↑ | 0.683 | ±0.03 内算成功 |
| 50-way ID ↑ | 0.487 | — |
| 14-way ID ↑ | 0.692 | — |
| 10-way genre ↑ | 0.203 | — |

> 复现不到论文值很正常（随机种子、数据预处理细节、GPU 型号都会影响）。**第一目标是"跑通完整流程并生成 wav"，而不是追平 SOTA**。

听一下生成的 wav：能不能听出节奏/曲风和原曲有点像？即使是含糊的"音乐感"，就说明管线通了。

---

## 7. 踩坑大全

| 症状 | 原因 | 解决 |
|---|---|---|
| `torch.cuda.is_available()` = False | 装成 CPU 版 torch | `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118` |
| `conda env create` 卡住/报错 | 依赖冲突 | 手动分步装：先 `conda create -n eegmusic python=3.10`，再 `pip install` 逐个装 |
| AudioLDM 装完 torch 被降级 | AudioLDM 的 setup.py 覆盖 | `pip install -e . --no-deps`（见 §2.6） |
| DataLoader 卡死/不输出 | `num_workers` 太高 | 改成 0（Windows）或 4（WSL），见 §4.4 |
| `RuntimeError: CUDA out of memory` | batch 太大 | 调小 `batch_size`（60→16→8），或开 `gradient_accumulation_steps` |
| bf16 报错 / 不支持 | 老显卡（RTX 20xx 及更早）不支持 bf16 | 配置里 `mixed_precision: fp16` |
| wandb 登录失败 / 日志跑去别人项目 | 用了硬编码的泄露 key | 按 §2.7 换成自己的 key |
| `.mat` 加载 KeyError / 字段不存在 | 数据格式和 loader 期望不符 | 写预处理脚本转换（见 §3.3 第三坑），是最常见的拦路虎 |
| `KeyError: 'data21'` 之类 | 同上，mat 文件 key 命名不同 | 用 `scipy.io.loadmat(f).keys()` 看实际 key，写映射 |
| 音乐 wav 找不到 / `list index out of range` | 文件名和 `SONG2ID` 对不上 | 严格按 §3.3 的文件名命名 wav |
| 训练 loss 变 NaN | 学习率太大 / bf16 数值问题 | 降 `learning_rate`；`loss_fn` 里有 NaN 检测会 exit，看打印的诊断信息 |
| `WhisperForAudioClassification` 加载失败 | transformers 版本不对 | 锁定 `transformers==4.49.0` |
| 路径里有中文/空格报错 | Windows 路径 | 用 WSL，路径别带中文空格 |
| 下载 AudioLDM 权重卡住 | HuggingFace 国内访问 | 设镜像：`export HF_ENDPOINT=https://hf-mirror.com` |
| 磁盘满了 | 中间特征/checkpoint 很大 | 定期清理 `results/*/ckp/`，设 `save_every_steps` 大一点 |

### 最容易卡住的三个点（按优先级）

1. **🔴 环境依赖冲突**（Python 版本 + AudioLDM 覆盖 torch）—— 80% 的人卡在这。
2. **🔴 `.mat` 数据格式不匹配 loader**—— 拿到数据后第一件事写测试脚本验证能否读取。
3. **🟡 显存不足**—— batch_size 必须按你的卡调小。

---

## 8. 推荐的最小可行复现路径（MVP）

如果你时间/算力有限，想最快看到"生成音乐"的效果：

1. ✅ 先只跑 **NMED-T**（20 人，比 NMED-H 小）。
2. ✅ 预训练 `max_train_steps` 调到 **2000~5000**（不求最佳，只求跑通）。
3. ✅ 对齐 `max_train_steps` 调到 **2000**。
4. ✅ 跑 Step 3→4 生成 wav。
5. ✅ 听一耳朵，确认管线通。
6. 然后再回头用完整步数正式训练，追指标。

这样你能在一两天内（含环境搭建）看到第一段生成音乐，而不是卡在环境上一周。

---

## 9. 一句话总览命令

```bash
# WSL2 里，从头到尾（假设环境已建好、数据已就位、配置已改）
cd ~/projects/EEG-to-Music
conda activate eegmusic
export WANDB_API_KEY="你的key"
python scripts/pretrain.py --config configs/pretrain.yaml      # Step 1
python scripts/align.py    --config configs/align.yaml         # Step 2
python scripts/generate_eeg_features.py                        # Step 3 (先改路径)
python scripts/recon_music.py                                   # Step 4 (先改路径)
python scripts/eval_embspace.py && python scripts/eval_results.py   # Step 5
```

祝你顺利跑通！卡在哪一步，把报错贴出来我帮你定位。
