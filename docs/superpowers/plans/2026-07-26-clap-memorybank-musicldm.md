# CLAP 统一对齐 + Memory-bank + MusicLDM 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 EEG→音乐管线的对齐目标从 Whisper 统一到 CLAP 语义空间、用 memory-bank 扩负样本、生成端换 MusicLDM，通过 4 配置完整对比量化每项改动的贡献。

**Architecture:** 复用现有三阶段管线（DINO 预训练 → CLIP 对齐 → ridge → 扩散生成），只改 align 阶段（A1 切 CLAP、A2 加队列）和 generate 阶段（B 换 MusicLDM）。`laion/clap-htsat-unfused` 同时作为对齐目标、ridge 目标、MusicLDM 条件空间——三处统一。

**Tech Stack:** PyTorch、transformers (ClapModel/Whisper)、diffusers (AudioLDMPipeline/MusicLDMPipeline)、audioldm、scikit-learn (Ridge)、accelerate、wandb、pytest。

## Global Constraints

- **平台**：Windows 11，git bash。路径用正斜杠 `C:/EEG_To_Music/...`。
- **Python**：用全路径解释器，定义 `PY="C:/Users/admin/miniconda3/envs/eegmusic/python.exe"`（conda 不在 git bash PATH，全路径最稳）。所有脚本在 `C:/EEG_To_Music/EEG-to-Music/` 下运行（cwd），以保证 `import eegmusic`。
- **离线推理/训练**：训练与推理命令前导 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline`（权重须先在 Task 0 预下载到 HF cache）。
- **DataLoader**：`num_workers=0`（Windows 大数据集已验证的必要设置，代码已遵守）。
- **GPU**：单 RTX 3090 24GB。align 用 batch 64 + accum 2（effective 128）。CLAP 48kHz 比 Whisper 16kHz 吃显存，若 OOM 降 batch 到 32 + accum 4。
- **复用权重**：DINO 预训练 `C:/EEG_To_Music/eeg_music_work/results/eeg_music_pretrain_full/22-07-2026-16-24-20/pretrained`；baseline align `.../eeg_music_align_full/24-07-2026-05-02-10/pretrained`。
- **数据**：`C:/EEG_To_Music/data/NMED/{T,H}`（已就绪）。
- **版本控制**：Task 0 `git init`，每任务结束 commit（英文 message）。`.gitignore` 忽略 `data/ eeg_music_work/ *.npy *.wav *.mat wandb/ cache/ __pycache__/`。
- **不可改**：DINO 预训练权重不重训；评估指标定义（CLAP/50-way/14-way/Genre）沿用原作者脚本，保证可比。

---

## File Structure

| 文件 | 责任 | 动作 |
|---|---|---|
| `EEG-to-Music/src/eegmusic/models/memory_bank.py` | FIFO 队列，存归一化音频 embedding 当额外负样本 | 新建（A2） |
| `EEG-to-Music/src/eegmusic/models/eeg_encoder.py` | EEG 编码器 + 对齐 loss | 改：A1 切 CLAP、A2 loss_fn 接队列、forward 加 use_queue |
| `EEG-to-Music/src/eegmusic/models/whisper.py` | CLAPEncoder | 改：删 `torch.compile`（A1） |
| `EEG-to-Music/scripts/align.py` | 对齐训练入口 | 改：Task2 加 use_clap_align；Task4 加 use_memory_bank/queue + 训练循环传 use_queue |
| `EEG-to-Music/scripts/generate_eeg_features.py` | 提特征 + ridge | 改：参数化（--align_ckpt/--out_dir/--gen） |
| `EEG-to-Music/scripts/recon_music.py` | 生成 wav | 改：参数化（--features_dir/--gen/--out_dir） |
| `EEG-to-Music/scripts/eval_embspace.py` | CLAP/ID 指标 | 改：参数化（--align_ckpt/--gen） |
| `EEG-to-Music/configs/align_clap.yaml` | A1 训练配置 | 新建 |
| `EEG-to-Music/configs/align_clap_mb.yaml` | A1+A2 训练配置 | 新建 |
| `EEG-to-Music/tests/test_memory_bank.py` | MemoryBank 单元测试 | 新建（A2，TDD） |
| `EEG-to-Music/scripts/smoke_clap.py` / `smoke_mb.py` | 冒烟 | 新建（临时） |
| `EEG-to-Music/scripts/md2pdf.py` | MD→PDF | 新建（Task 7） |
| `eeg_music_work/results/eval_*.md` | 各配置指标记录 | 新建 |

---

## Task 0: 环境与版本控制准备

**Files:**
- Create: `C:/EEG_To_Music/.gitignore`
- Create: `C:/EEG_To_Music/eeg_music_work/results/BASELINE.md`

**Interfaces:** 无（后续任务的基础设施）

- [ ] **Step 1: 初始化 git 仓库**

```bash
cd /c/EEG_To_Music
git init
git config user.email "eeg@local" 2>/dev/null; git config user.name "eeg" 2>/dev/null
```

- [ ] **Step 2: 写 .gitignore**

```
data/
eeg_music_work/
*.npy
*.wav
*.mat
wandb/
cache/
__pycache__/
*.pyc
.ipynb_checkpoints/
```
（`eeg_music_work/` 含大 checkpoint 与结果，忽略；代码与 docs 正常入库）

- [ ] **Step 3: 初始 commit（存档当前可工作状态）**

```bash
cd /c/EEG_To_Music
git add .gitignore EEG-to-Music docs
git commit -m "chore: snapshot working reproduction before CLAP/MB/MusicLDM improvements"
```
Expected: 首个 commit 生成，含代码与 docs，不含 data/results。

- [ ] **Step 4: 预下载 CLAP 与 MusicLDM 权重（需联网/梯子，一次性）**

```bash
cd /c/EEG_To_Music/EEG-to-Music
PY="C:/Users/admin/miniconda3/envs/eegmusic/python.exe"
"$PY" -c "from transformers import ClapModel, AutoProcessor; ClapModel.from_pretrained('laion/clap-htsat-unfused'); AutoProcessor.from_pretrained('laion/clap-htsat-unfused'); print('clap ok')"
"$PY" -c "from diffusers import MusicLDMPipeline; MusicLDMPipeline.from_pretrained('cvssp/musicldm'); print('musicldm ok')"
```
Expected: 两次都打印 ok，权重进入 `~/.cache/huggingface/hub`（MusicLDM 约 3-4GB，耐心等）。

- [ ] **Step 5: 确认 pytest 可用**

```bash
"$PY" -m pytest --version 2>/dev/null || "$PY" -m pip install pytest
```
Expected: 显示 pytest 版本号。

- [ ] **Step 6: 记录现有 baseline 指标到 BASELINE.md**

写到 `C:/EEG_To_Music/eeg_music_work/results/BASELINE.md`：
```
# Baseline（Whisper align + AudioLDM，default 切分）
- CLAP Score: 0.684
- 50-way ID: 36.5%
- 14-way ID: 86.2%
- 10-way Genre: 17.5%
论文参考: 0.683 / 48.7% / 69.2% / 20.3%
align ckpt: eeg_music_align_full/24-07-2026-05-02-10/pretrained
```

- [ ] **Step 7: Commit**

```bash
cd /c/EEG_To_Music
git add .gitignore && git commit -m "chore: gitignore + baseline record" --allow-empty
```

---

## Task 1: 评估脚本参数化 + baseline 复测

**目的**：把三个评估脚本从硬编码路径改成命令行参数，使 4 个配置用同一套脚本公平对比；用现有 baseline checkpoint 跑一遍，确认对比基准数字。

**Files:**
- Modify: `EEG-to-Music/scripts/generate_eeg_features.py`
- Modify: `EEG-to-Music/scripts/recon_music.py`
- Modify: `EEG-to-Music/scripts/eval_embspace.py`

**Interfaces:**
- Produces: 三个脚本统一接受 `--gen {audioldm,clap}`（recon_music 额外 `musicldm`）决定音频模型/生成器；`--align_ckpt`/`--out_dir`/`--features_dir` 控制路径。后续 Task 3/5/6 直接传参调用。

- [ ] **Step 1: 先读 eval_embspace.py 确认结构**

```bash
sed -n '1,60p' /c/EEG_To_Music/EEG-to-Music/scripts/eval_embspace.py
```
确认它加载 encoder 与音频模型的方式，再据此参数化（下面 Step 2-4 的改法以 generate/recon 已知结构为准，eval_embspace 按实际微调）。

- [ ] **Step 2: generate_eeg_features.py 参数化**

顶部 import 后加 argparse，替换硬编码 ckpt 路径（原 line 67）、audio_model（原 line 53-54）、输出路径（原 line 86-87）。骨架：

```python
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--align_ckpt', required=True)
parser.add_argument('--out_dir', required=True)
parser.add_argument('--gen', choices=['audioldm', 'clap'], default='audioldm')
args = parser.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

if args.gen == 'audioldm':
    from audioldm import build_model
    _pipe = build_model(model_name="audioldm-m-full")
    audio_model = _pipe.cond_stage_model.eval().to('cuda')
    audio_model.embed_mode = 'audio'; audio_model.unconditional_prob = 0.0
    music_sr_use = 16000
    def audio_embed(music):  # music: [B,T] @16kHz
        m = (music - music.mean(dim=1, keepdim=True)) / (torch.max(torch.abs(music), dim=1, keepdim=True).values + 1e-6)
        m = m * 0.5
        return audio_model(m.to('cuda')).detach().cpu().numpy()[:, 0]
else:  # clap = laion/clap-htsat-unfused
    from transformers import ClapModel, AutoProcessor
    clap = ClapModel.from_pretrained('laion/clap-htsat-unfused').eval().to('cuda')
    clap_proc = AutoProcessor.from_pretrained('laion/clap-htsat-unfused')
    music_sr_use = 48000
    def audio_embed(music):  # music: [B,T] @48kHz
        inp = clap_proc(audios=music.cpu().numpy(), return_tensors="pt", sampling_rate=48000).input_features.to('cuda')
        return clap.get_audio_features(input_features=inp).detach().cpu().numpy()
```
数据集 `NMEDDataset_t/h` 构造时传 `music_sr=music_sr_use`；提取循环里把原来的 `audio_model(music)...` 换成 `audio_embed(music)`。EEG encoder 加载用 `args.align_ckpt`。输出改 `np.save(os.path.join(args.out_dir,'eeg_features.npy'), ...)` / `music_features.npy`。末尾 `joblib.dump(clf, os.path.join(args.out_dir,'ridge.joblib'))` 存 ridge（需 `import joblib`）。

- [ ] **Step 3: recon_music.py 参数化**

加 argparse：`--features_dir`、`--align_ckpt`、`--gen {audioldm,musicldm}`、`--out_dir`、`--n_samples`(默认 30)。
- `clf = joblib.load(os.path.join(args.features_dir,'ridge.joblib'))`
- 生成器分支：`audioldm` → `AudioLDMPipeline.from_pretrained('cvssp/audioldm-m-full', torch_dtype=torch.float16)`；`musicldm` → `MusicLDMPipeline.from_pretrained('cvssp/musicldm', torch_dtype=torch.float16)`；都 `.to('cuda')`。
- 生成：`pipeline(prompt_embeds=prompt_emb.to(torch.float16), num_inference_steps=100, audio_length_in_s=2.5, guidance_scale=5.0).audios[0]`
- encoder 用 `EEGEncoderLn.from_pretrained_with_whisper(args.align_ckpt)`；wav 写 `args.out_dir`；循环 `for idx ... if idx >= args.n_samples: break`。

- [ ] **Step 4: eval_embspace.py 参数化**

加 argparse：`--align_ckpt`、`--gen {audioldm,clap}`。encoder 路径换 `args.align_ckpt`；音频模型按 `args.gen` 选（同 Step 2 两分支）。打印 CLAP / 50-way / 14-way。

- [ ] **Step 5: baseline 复测冒烟（跑通参数化脚本）**

```bash
cd /c/EEG_To_Music/EEG-to-Music
PY="C:/Users/admin/miniconda3/envs/eegmusic/python.exe"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PY" scripts/generate_eeg_features.py --align_ckpt "C:/EEG_To_Music/eeg_music_work/results/eeg_music_align_full/24-07-2026-05-02-10/pretrained" --out_dir "C:/EEG_To_Music/eeg_music_work/results/baseline" --gen audioldm
```
Expected: 进度条跑完，打印 ridge MSE（正数），生成 `eeg_features.npy`/`music_features.npy`/`ridge.joblib`。

- [ ] **Step 6: baseline 生成 + 评估**

```bash
"$PY" scripts/recon_music.py --features_dir "C:/EEG_To_Music/eeg_music_work/results/baseline" --align_ckpt "C:/EEG_To_Music/eeg_music_work/results/eeg_music_align_full/24-07-2026-05-02-10/pretrained" --gen audioldm --out_dir "C:/EEG_To_Music/eeg_music_work/results/baseline/songs"
"$PY" scripts/eval_embspace.py --align_ckpt "C:/EEG_To_Music/eeg_music_work/results/eeg_music_align_full/24-07-2026-05-02-10/pretrained" --gen audioldm
```
再跑 Genre：把 `eval_results.py` 里 root 指向 `baseline/songs` 后 `"$PY" scripts/eval_results.py`。
Expected: CLAP≈0.684、50-way≈36.5%、14-way≈86.2%（与 BASELINE.md 吻合，sanity 通过）。

- [ ] **Step 7: Commit**

```bash
cd /c/EEG_To_Music
git add EEG-to-Music/scripts && git commit -m "refactor: parameterize eval scripts (--align_ckpt/--gen) for 4-config comparison"
```

---

## Task 2: A1 代码——CLAP 对齐开关（含 align.py）+ 冒烟

**Files:**
- Modify: `EEG-to-Music/src/eegmusic/models/eeg_encoder.py`（EEGEncoderConfig 加字段；EEGEncoderForAlign.__init__ 与 from_pretrained 切 CLAP）
- Modify: `EEG-to-Music/src/eegmusic/models/whisper.py:58`（删 torch.compile）
- Modify: `EEG-to-Music/scripts/align.py`（main 加 use_clap_align；模型加载后强制注入 CLAP）—— **Task 3 训练的前提**
- Create: `EEG-to-Music/scripts/smoke_clap.py`

**Interfaces:**
- Produces: `EEGEncoderConfig.use_clap_align` 字段；`EEGEncoderForAlign` 在 `config.use_clap_align=True` 时 `self.whisper` 为 `CLAPEncoder`；`align.py` 的 `--use_clap_align` 开关。`align.py:176` 的 `use_clap=isinstance(eeg_encoder.whisper, CLAPEncoder)` 自动生效，采样率切 48kHz。

- [ ] **Step 1: EEGEncoderConfig 加字段**

`eeg_encoder.py` 的 `EEGEncoderConfig.__init__` 末尾追加：
```python
        self.use_clap_align = kwargs.get("use_clap_align", False)
```

- [ ] **Step 2: EEGEncoderForAlign.__init__ 切 CLAP（原 line 115）**

把 `self.whisper = WhisperEncoder(model_name='openai/whisper-base', aligned_space_dim=config.aligned_space_dim)` 替换为：
```python
        if config.use_clap_align:
            self.whisper = CLAPEncoder(aligned_space_dim=config.aligned_space_dim)
        else:
            self.whisper = WhisperEncoder(model_name='openai/whisper-base', aligned_space_dim=config.aligned_space_dim)
```

- [ ] **Step 3: from_pretrained 切 CLAP（原 line 127-133）**

替换为：
```python
    @classmethod
    def from_pretrained(self, path):
        model = super().from_pretrained(path)
        if model.config.use_clap_align:
            model.whisper = CLAPEncoder(aligned_space_dim=model.config.aligned_space_dim)
        else:
            model.whisper = WhisperEncoder(model_name='openai/whisper-base', aligned_space_dim=model.config.aligned_space_dim)
        model.whisper.model.requires_grad_(False)
        return model
```

- [ ] **Step 4: 删 CLAPEncoder 的 torch.compile（whisper.py:58）**

删除 `self.model = torch.compile(self.model)` 这一行（Windows 不兼容，且推理无需）。

- [ ] **Step 5: align.py 接 use_clap_align 开关（Task 3 训练前提）**

`align.py` 的 `main` 签名加参数 `use_clap_align: bool = False,`。模型加载后（`eeg_encoder = EEGEncoderForAlignLn.from_pretrained(pretrain_model_path)` 那行之后）插入：
```python
    if use_clap_align:
        from eegmusic.models.whisper import CLAPEncoder
        eeg_encoder.config.use_clap_align = True
        eeg_encoder.whisper = CLAPEncoder(aligned_space_dim=eeg_encoder.config.aligned_space_dim)
        eeg_encoder.whisper.model.requires_grad_(False)
```
（旧 DINO pretrain config 无 use_clap_align 字段，故训练时在此强制注入；align.py:176 的 isinstance 自动把采样率切 48kHz、AudioPreprocessor 走 CLAP 分支。）

- [ ] **Step 6: 写冒烟脚本 smoke_clap.py**

```python
import torch, os, json, shutil
from eegmusic.models.eeg_encoder import EEGEncoderForAlignLn
ckpt = "C:/EEG_To_Music/eeg_music_work/results/eeg_music_pretrain_full/22-07-2026-16-24-20/pretrained"
tmp = ckpt + "_smoke_tmp"
shutil.copytree(ckpt, tmp)
with open(os.path.join(tmp, 'config.json'), 'r+') as f:
    c = json.load(f); c['use_clap_align'] = True; f.seek(0); f.truncate(); json.dump(c, f)
m = EEGEncoderForAlignLn.from_pretrained(tmp).eval().to('cuda')
from eegmusic.models.whisper import CLAPEncoder
print("is_clap:", isinstance(m.whisper, CLAPEncoder))
eeg = torch.randn(2, 125, 125).to('cuda')
music = torch.randn(2, 48000).to('cuda')
music_pp = m.whisper.preprocess(music.cpu()).to('cuda')
out = m(eeg, music, music_pp, channel_dropout=0.0)
print("loss:", float(out.loss), "acc:", float(out.acc))
assert 0.0 <= float(out.acc) <= 1.0
shutil.rmtree(tmp)
print("SMOKE CLAP OK")
```

- [ ] **Step 7: 跑冒烟**

```bash
cd /c/EEG_To_Music/EEG-to-Music
PY="C:/Users/admin/miniconda3/envs/eegmusic/python.exe"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PY" scripts/smoke_clap.py
```
Expected: `is_clap: True`，loss 有限标量，acc∈[0,1]，末尾 `SMOKE CLAP OK`。OOM 则把 batch 改 1。

- [ ] **Step 8: Commit**

```bash
cd /c/EEG_To_Music
git add EEG-to-Music/src EEG-to-Music/scripts/align.py EEG-to-Music/scripts/smoke_clap.py
git commit -m "feat(A1): CLAP alignment switch (use_clap_align in encoder+align.py) + drop torch.compile"
```

---

## Task 3: A1 训练 + 评估

**Files:**
- Create: `EEG-to-Music/configs/align_clap.yaml`
- Produce: `eeg_music_work/results/eeg_music_align_clap/<timestamp>/pretrained`

**Interfaces:**
- Consumes: A1 的 `use_clap_align`（Task 2）、DINO 预训练权重。
- Produces: A1 align checkpoint。

- [ ] **Step 1: 写 align_clap.yaml**

基于 `configs/align_full.yaml` 复制，改：
```yaml
group_name: "eeg_music_align_clap"
use_clap_align: true
max_train_steps: 30000
batch_size: 64
gradient_accumulation_steps: 2
pretrain_model_path: "C:/EEG_To_Music/eeg_music_work/results/eeg_music_pretrain_full/22-07-2026-16-24-20/pretrained"
# 其余（lr/scheduler/data_path/working_dir/use_linear_model/data_split_type 等）与 align_full.yaml 一致
```

- [ ] **Step 2: 启动 A1 训练（后台，约半天）**

```bash
cd /c/EEG_To_Music/EEG-to-Music
PY="C:/Users/admin/miniconda3/envs/eegmusic/python.exe"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
"$PY" scripts/align.py --config configs/align_clap.yaml
```
Expected: 打印 `use_clap: True`、`model_type: linear`、train loss 下降、定期保存 `pretrained/`。OOM 则停掉，yaml 改 `batch_size: 32, gradient_accumulation_steps: 4` 重跑。

- [ ] **Step 3: 训练完成后定位新 checkpoint**

```bash
ls -dt /c/EEG_To_Music/eeg_music_work/results/eeg_music_align_clap/*/pretrained | head -1
```
记为 `$A1_CKPT`。

- [ ] **Step 4: A1 提特征 + ridge（CLAP 空间）**

```bash
"$PY" scripts/generate_eeg_features.py --align_ckpt "$A1_CKPT" --out_dir "C:/EEG_To_Music/eeg_music_work/results/a1" --gen clap
```

- [ ] **Step 5: A1 生成 + 评估（仍 AudioLDM，隔离 A1 效果）**

```bash
"$PY" scripts/recon_music.py --features_dir "C:/EEG_To_Music/eeg_music_work/results/a1" --align_ckpt "$A1_CKPT" --gen audioldm --out_dir "C:/EEG_To_Music/eeg_music_work/results/a1/songs"
"$PY" scripts/eval_embspace.py --align_ckpt "$A1_CKPT" --gen clap
```
Genre：`eval_results.py` root 指向 `a1/songs`。记录到 `eeg_music_work/results/eval_a1.md`。

- [ ] **Step 6: Commit**

```bash
cd /c/EEG_To_Music
git add EEG-to-Music/configs/align_clap.yaml && git commit -m "exp(A1): CLAP-align config + eval record" --allow-empty
```

---

## Task 4: A2 代码——MemoryBank + loss 改造 + 单元测试

**Files:**
- Create: `EEG-to-Music/src/eegmusic/models/memory_bank.py`
- Create: `EEG-to-Music/tests/test_memory_bank.py`
- Modify: `EEG-to-Music/src/eegmusic/models/eeg_encoder.py`（import MemoryBank；__init__ 加 self.memory_bank=None；forward 加 use_queue；loss_fn 加 use_queue）
- Modify: `EEG-to-Music/scripts/align.py`（main 加 use_memory_bank/queue_size/queue_warmup_steps；from_pretrained 后注入；训练循环传 use_queue）
- Create: `EEG-to-Music/scripts/smoke_mb.py`

**Interfaces:**
- Produces: `MemoryBank(dim,size)`（enqueue / keys_with_queue）；`EEGEncoderForAlign.forward(..., use_queue=False)`；align.py 的 `use_memory_bank` 等开关。

- [ ] **Step 1: 写失败的单元测试 tests/test_memory_bank.py**

```python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import torch
from eegmusic.models.memory_bank import MemoryBank

def test_enqueue_fifo_and_ptr():
    mb = MemoryBank(dim=4, size=8)
    mb.queue.zero_()
    mb.enqueue(torch.ones(2, 4))
    assert int(mb.ptr.item()) == 2
    mb.enqueue(torch.ones(2, 4) * 2)
    assert int(mb.ptr.item()) == 4
    assert torch.allclose(mb.queue[0], torch.ones(4))
    assert torch.allclose(mb.queue[3], torch.ones(4) * 2)

def test_keys_with_queue_shape():
    mb = MemoryBank(dim=4, size=8)
    keys = mb.keys_with_queue(torch.randn(3, 4))
    assert keys.shape == (3 + 8, 4)

def test_wraparound_ptr():
    mb = MemoryBank(dim=2, size=4)
    mb.enqueue(torch.ones(3, 2))
    mb.enqueue(torch.ones(3, 2))
    assert int(mb.ptr.item()) == 6 % 4
```

- [ ] **Step 2: 跑测试确认失败**

```bash
cd /c/EEG_To_Music/EEG-to-Music
PY="C:/Users/admin/miniconda3/envs/eegmusic/python.exe"
"$PY" -m pytest tests/test_memory_bank.py -v
```
Expected: FAIL，`ModuleNotFoundError: eegmusic.models.memory_bank`。

- [ ] **Step 3: 实现 memory_bank.py**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MemoryBank(nn.Module):
    """FIFO queue of normalized audio embeddings used as extra negatives in CLIP loss."""
    def __init__(self, dim, size=4096):
        super().__init__()
        self.size = size
        self.register_buffer("queue", F.normalize(torch.randn(size, dim), dim=-1))
        self.register_buffer("ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def enqueue(self, keys):
        # keys: [B, D], assumed already L2-normalized
        b = keys.shape[0]
        ptr = int(self.ptr.item())
        for i in range(b):
            self.queue[ptr] = keys[i]
            ptr = (ptr + 1) % self.size
        self.ptr[0] = ptr

    def keys_with_queue(self, batch_keys):
        return torch.cat([batch_keys, self.queue.clone().detach()], dim=0)
```

- [ ] **Step 4: 跑测试确认通过**

```bash
"$PY" -m pytest tests/test_memory_bank.py -v
```
Expected: 3 passed。

- [ ] **Step 5: eeg_encoder.py 接入 MemoryBank**

顶部加 `from .memory_bank import MemoryBank`。
`EEGEncoderForAlign.__init__` 末尾加 `self.memory_bank = None`。
`forward`（原 line 140）签名加 `use_queue=False`，传给 loss_fn：
```python
    def forward(self, eeg, music, music_prepocessed=None, channel_dropout=0.0, use_queue=False):
        eeg_features = self.forward_eeg_encoder(eeg, channel_dropout)
        if music_prepocessed is None:
            audio_features = self.forward_whisper(music)
        else:
            audio_features = self.whisper(music_prepocessed)
        loss, acc = self.loss_fn(eeg_features, audio_features, return_acc=True, use_queue=use_queue)
        return ModelOutput(loss=loss, acc=acc)
```
`loss_fn`（原 line 183）替换为：
```python
    def loss_fn(self, eeg_features, audio_features, return_acc=False, use_queue=False):
        logit_scale = self.logit_scale.exp()
        eeg_features = F.normalize(eeg_features, p=2, dim=-1)
        audio_features = F.normalize(audio_features, p=2, dim=-1)
        if use_queue and self.memory_bank is not None:
            all_keys = self.memory_bank.keys_with_queue(audio_features)
        else:
            all_keys = audio_features
        B = eeg_features.shape[0]
        labels = torch.arange(B).to(self.device)
        logits_per_eeg = logit_scale * eeg_features @ all_keys.T
        loss = F.cross_entropy(logits_per_eeg, labels)
        logits_per_audio = logit_scale * audio_features @ eeg_features.T
        loss += F.cross_entropy(logits_per_audio, labels)
        if use_queue and self.memory_bank is not None:
            self.memory_bank.enqueue(audio_features.detach())
        if loss.isnan():
            print("Loss is nan, setting to 0.0"); loss = 0.0
        if return_acc:
            acc_logits = logit_scale * eeg_features @ audio_features.T  # batch-only，与原 val_acc 可比
            acc = (acc_logits.argmax(dim=-1) == labels).float().sum() / B
            return loss / 2.0, acc
        return loss / 2.0
```

- [ ] **Step 6: align.py 接入 memory-bank 开关**

`main` 签名加（`use_clap_align` 已在 Task 2 Step 5 加入）：
```python
        use_memory_bank: bool = False,
        queue_size: int = 4096,
        queue_warmup_steps: int = 500,
```
模型加载后（`use_clap_align` 注入之后）加：
```python
    if use_memory_bank:
        from eegmusic.models.memory_bank import MemoryBank
        eeg_encoder.memory_bank = MemoryBank(eeg_encoder.config.aligned_space_dim, queue_size)
```
训练循环（原 line 407）改为：
```python
                use_queue_now = use_memory_bank and (global_step >= queue_warmup_steps)
                output = eeg_encoder(eeg, music, music_prepocessed, channel_dropout=channel_dropout, use_queue=use_queue_now)
```

- [ ] **Step 7: 冒烟 smoke_mb.py**

```python
import torch
import torch.nn.functional as F
from eegmusic.models.memory_bank import MemoryBank
mb = MemoryBank(dim=8, size=16)
for _ in range(3):
    mb.enqueue(F.normalize(torch.randn(4, 8), dim=-1))
keys = mb.keys_with_queue(F.normalize(torch.randn(4, 8), dim=-1))
assert keys.shape == (4 + 16, 8)
print("SMOKE MB OK", tuple(keys.shape))
```

- [ ] **Step 8: 跑冒烟 + 重跑单元测试**

```bash
"$PY" scripts/smoke_mb.py
"$PY" -m pytest tests/test_memory_bank.py -v
```
Expected: `SMOKE MB OK (20, 8)`；3 passed。

- [ ] **Step 9: Commit**

```bash
cd /c/EEG_To_Music
git add EEG-to-Music/src EEG-to-Music/tests EEG-to-Music/scripts/align.py EEG-to-Music/scripts/smoke_mb.py
git commit -m "feat(A2): MemoryBank queue negatives + use_queue in loss; align.py switches"
```

---

## Task 5: A1+A2 训练 + 评估

**Files:**
- Create: `EEG-to-Music/configs/align_clap_mb.yaml`
- Produce: `eeg_music_work/results/eeg_music_align_clap_mb/<timestamp>/pretrained`

- [ ] **Step 1: 写 align_clap_mb.yaml**

```yaml
group_name: "eeg_music_align_clap_mb"
use_clap_align: true
use_memory_bank: true
queue_size: 4096
queue_warmup_steps: 500
max_train_steps: 30000
batch_size: 64
gradient_accumulation_steps: 2
pretrain_model_path: "C:/EEG_To_Music/eeg_music_work/results/eeg_music_pretrain_full/22-07-2026-16-24-20/pretrained"
# 其余同 align_full.yaml
```

- [ ] **Step 2: 启动 A1+A2 训练（后台，约半天）**

```bash
cd /c/EEG_To_Music/EEG-to-Music
PY="C:/Users/admin/miniconda3/envs/eegmusic/python.exe"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
"$PY" scripts/align.py --config configs/align_clap_mb.yaml
```
Expected: `use_clap: True`、train loss 下降。重点观察 `global_step>=500` 后（队列启用）loss 无异常。

- [ ] **Step 3: 定位 checkpoint + 提特征 + 评估（重点 50-way）**

```bash
A12_CKPT=$(ls -dt /c/EEG_To_Music/eeg_music_work/results/eeg_music_align_clap_mb/*/pretrained | head -1)
"$PY" scripts/generate_eeg_features.py --align_ckpt "$A12_CKPT" --out_dir "C:/EEG_To_Music/eeg_music_work/results/a12" --gen clap
"$PY" scripts/recon_music.py --features_dir "C:/EEG_To_Music/eeg_music_work/results/a12" --align_ckpt "$A12_CKPT" --gen audioldm --out_dir "C:/EEG_To_Music/eeg_music_work/results/a12/songs"
"$PY" scripts/eval_embspace.py --align_ckpt "$A12_CKPT" --gen clap
```
Genre：`eval_results.py` root 指向 `a12/songs`。Expected: 50-way 较 baseline/A1 提升。记录到 `eval_a12.md`。**判断 A2 是否有效的关键指标。**

- [ ] **Step 4: Commit**

```bash
cd /c/EEG_To_Music
git add EEG-to-Music/configs/align_clap_mb.yaml && git commit -m "exp(A1+A2): CLAP+memory-bank config + eval" --allow-empty
```

---

## Task 6: B——MusicLDM 生成 + 听感

**Files:**
- 依赖 Task 1 参数化的 `recon_music.py --gen musicldm`、Task 5 的 a12 特征/checkpoint。

- [ ] **Step 1: 确认 a12 特征就绪**

确认 `C:/EEG_To_Music/eeg_music_work/results/a12/{eeg_features.npy,music_features.npy,ridge.joblib}` 存在（Task 5 已生成）。若否：
```bash
"$PY" scripts/generate_eeg_features.py --align_ckpt "$A12_CKPT" --out_dir "C:/EEG_To_Music/eeg_music_work/results/a12" --gen clap
```

- [ ] **Step 2: 用 MusicLDM 生成 wav**

```bash
cd /c/EEG_To_Music/EEG-to-Music
PY="C:/Users/admin/miniconda3/envs/eegmusic/python.exe"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PY" scripts/recon_music.py --features_dir "C:/EEG_To_Music/eeg_music_work/results/a12" --align_ckpt "$A12_CKPT" --gen musicldm --out_dir "C:/EEG_To_Music/eeg_music_work/results/a12b/songs"
```
Expected: 生成约 30 段 wav（每段 ~2.5s），MusicLDM 从本地 cache 加载。

- [ ] **Step 3: B 配置评估**

```bash
"$PY" scripts/eval_embspace.py --align_ckpt "$A12_CKPT" --gen clap    # CLAP/ID 不依赖生成器
```
Genre：`eval_results.py` root 指向 `a12b/songs`。记录到 `eval_a12b.md`。

- [ ] **Step 4: 听感 A/B 抽样**

从 `a12/songs`（AudioLDM）与 `a12b/songs`（MusicLDM）各抽 5 段相同 song_id+idx，与 `baseline/songs` 并排，主观打分（清晰度/节奏/相似度，1-5）填入 `eval_a12b.md`。

- [ ] **Step 5: Commit**

```bash
cd /c/EEG_To_Music
git add EEG-to-Music/scripts && git commit -m "exp(B): MusicLDM generation on A1+A2 features + listening test" --allow-empty
```

---

## Task 7: 汇总对比表 + 周报更新

**Files:**
- Create: `eeg_music_work/results/comparison_table.md`
- Create: `EEG-to-Music/scripts/md2pdf.py`
- Modify: `C:/EEG_To_Music/周报_EEG-to-Music复现总结.md`

- [ ] **Step 1: 汇总 4 配置指标到 comparison_table.md**

表格列：配置 / align目标 / memory bank / 生成器 / CLAP / 50-way / 14-way / Genre / 听感均分。行：baseline、+A1、+A1+A2、+A1+A2+B，论文参考行。数据来自各 `eval_*.md`。

- [ ] **Step 2: 写结论**

按 spec §10 成功判据核对：50-way 是否 ≥48.7% 或较 baseline +5pt；听感均分是否 +1。若 A2 未达预期，记录原因（queue 简化无 momentum / 训练步数）并给后续建议（方案 C / momentum encoder）。

- [ ] **Step 3: 更新周报**

在 `周报_EEG-to-Music复现总结.md` 追加"五、改进工作"：Concept2Brain 思路 → CLAP 统一空间 + memory bank + MusicLDM → 4 配置对比表 → 结论与后续。第一人称、AI 味淡。

- [ ] **Step 4: 固化 md2pdf.py 并生成 PDF**

写 `C:/EEG_To_Music/EEG-to-Music/scripts/md2pdf.py`：
```python
import sys, markdown
md_path, html_path = sys.argv[1], sys.argv[2]
with open(md_path, encoding='utf-8') as f:
    body = markdown.markdown(f.read(), extensions=['tables', 'fenced_code'])
html = ("<!DOCTYPE html><html><head><meta charset='utf-8'><style>"
        "@page{margin:0;} body{font-family:'Microsoft YaHei',sans-serif;padding:24px;line-height:1.7;}"
        "table{border-collapse:collapse;width:100%;margin:12px 0;} th,td{border:1px solid #999;padding:6px 10px;} th{background:#f0f0f0;}"
        "</style></head><body>" + body + "</body></html>")
with open(html_path, 'w', encoding='utf-8') as f:
    f.write(html)
print('html written', html_path)
```
运行：
```bash
cd /c/EEG_To_Music/EEG-to-Music
PY="C:/Users/admin/miniconda3/envs/eegmusic/python.exe"
"$PY" scripts/md2pdf.py "C:/EEG_To_Music/周报_EEG-to-Music复现总结.md" "C:/EEG_To_Music/周报_temp.html"
"/c/Program Files/Google/Chrome/Application/chrome.exe" --headless --disable-gpu --no-sandbox --no-pdf-header-footer --print-to-pdf="C:\\EEG_To_Music\\周报_EEG-to-Music复现总结.pdf" "file:///C:/EEG_To_Music/周报_temp.html"
```
Expected: 生成无页眉页脚的 PDF。

- [ ] **Step 5: 最终 Commit**

```bash
cd /c/EEG_To_Music
git add EEG-to-Music/scripts/md2pdf.py docs && git commit -m "docs: 4-config comparison + weekly report update" --allow-empty
```

---

## Notes / Rollback

- **A2 简化权衡**：MemoryBank 入队的是当前（非 momentum）audio embedding，proj 头更新会致轻微不一致。若 50-way 不升反降，升级为 MoCo 风格 momentum encoder。
- **回退**：每个 Task 独立 commit，任何阶段失败可 `git checkout` 回上一 commit；baseline checkpoint 与 BASELINE.md 始终保留作锚点。
- **可选追加（spec §6）**：spec 提到用 `subject` / `song_inter` 切分复测 50-way。本期默认全用 `default` 切分保证 4 配置同基准；若最佳配置 50-way 与论文仍有差距且怀疑切分所致，再给 `eval_embspace.py` 加 `--split` 参数复测。不阻塞主路径。
- **时间估计**：两次完整 align 训练（A1、A1+A2）各约半天，是关键路径；其余为轻量脚本/评估。8 工作日内可完成。
