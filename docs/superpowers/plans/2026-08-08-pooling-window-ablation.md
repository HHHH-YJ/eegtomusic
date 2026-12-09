# Pooling & Window Ablation 实施计划（方向②：分层定位瓶颈）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用两组控制变量消融（pooling 方式 / 窗口长度）定位 50-way pair-acc 低的真瓶颈，确定它落在 pooling 策略还是时间分辨率（窗口×patch）。

**Architecture:** 在 `EEGEncoderForAlign.forward_eeg_encoder` 加 `pooling_type` 开关（mean/cls），在 align 配置里加 `eeg_window_size` 调节；每个消融点只动一个变量，用 `diagnose_50way.py` 同一套指标（pair/song/gap/top-k/sim-gap/train-test gap）评估判定。pretrain 底座不变。

**Tech Stack:** PyTorch 2.6 + cu124, transformers (PretrainedModel), accelerate, OmegaConf, wandb, scikit-learn。环境 `eegmusic`（py3.10）。

## Global Constraints

- Python 解释器：`C:/Users/admin/miniconda3/envs/eegmusic/python.exe`（py3.10, torch 2.6.0+cu124）
- 项目根：`C:/EEG_To_Music`，代码目录：`EEG-to-Music/`（内层 git repo，提交在此）
- pretrain 底座（不变）：`C:/EEG_To_Music/eeg_music_work/results/eeg_music_pretrain_full/22-07-2026-16-24-20/pretrained`
- baseline 对照（已有）：`eeg_music_align_full/24-07-2026-05-02-10/pretrained`（pair-acc 0.362, song-acc 0.945）
- 数据：`C:/EEG_To_Music/data/NMED`（H+T），split seed=42, test_size=0.05
- patch_size=50 全程不变（层3 不做）；窗口 125→2 token, 250→5 token, 500→10 token
- effective batch=128（per_device × grad_accum）；窗口增大时降 per-device batch 保 effective
- 评估窗口必须=训练窗口；cls_token 权重从 pretrain 底座加载（无冷启动）
- 纯 ASCII 输出（避免 Windows cp936 乱码）

---

## File Structure

- **Modify** `EEG-to-Music/src/eegmusic/models/eeg_encoder.py`：`EEGEncoderConfig` 加 `pooling_type`/`eeg_window` 字段；`EEGEncoderForAlign.forward_eeg_encoder` 加聚合开关。
- **Modify** `EEG-to-Music/scripts/align.py`：`main` 加 `pooling_type` 参数，构造模型后写入 config。
- **Create** `EEG-to-Music/configs/align_pool_cls.yaml`（窗口125 + cls + 15k）
- **Create** `EEG-to-Music/configs/align_win2s.yaml`（窗口250 + mean + 15k）
- **Create** `EEG-to-Music/configs/align_win4s.yaml`（窗口500 + mean + 15k）
- **Modify** `EEG-to-Music/scripts/diagnose_50way.py`：按 ckpt config 的 `eeg_window` 自适应加载 eval 数据。
- **Create** `EEG-to-Music/tests/test_pooling_type.py`：聚合开关单元测试。

---

### Task 1: 加 pooling_type 配置字段 + forward_eeg_encoder 聚合开关

**Files:**
- Modify: `EEG-to-Music/src/eegmusic/models/eeg_encoder.py:21-36`（EEGEncoderConfig）和 `:168-173`（forward_eeg_encoder）
- Test: `EEG-to-Music/tests/test_pooling_type.py`

**Interfaces:**
- Produces: `EEGEncoderConfig.pooling_type`（str，默认 "mean"）；`forward_eeg_encoder` 读 `self.config.pooling_type` 分支聚合。

- [ ] **Step 1: 写失败测试**

创建 `EEG-to-Music/tests/test_pooling_type.py`：
```python
import torch
from eegmusic.models.eeg_encoder import EEGEncoderConfig, EEGEncoderForAlignLn

def _tiny_config(pooling):
    return EEGEncoderConfig(
        embed_dim=32, patch_size=50, eeg_length=125, num_channels=4,
        aligned_space_dim=16, num_heads=2, num_layers=1,
        pooling_type=pooling, eeg_window=125,
    )

def test_config_default_pooling_is_mean():
    cfg = EEGEncoderConfig()
    assert cfg.pooling_type == "mean"

def test_cls_pooling_runs_and_shape():
    torch.manual_seed(0)
    model = EEGEncoderForAlignLn(_tiny_config("cls")).eval()
    eeg = torch.randn(2, 4, 125)
    out = model.forward_eeg_encoder(eeg, 0.0)
    assert out.shape == (2, 16)   # aligned_space_dim

def test_mean_pooling_runs_and_shape():
    torch.manual_seed(0)
    model = EEGEncoderForAlignLn(_tiny_config("mean")).eval()
    eeg = torch.randn(2, 4, 125)
    out = model.forward_eeg_encoder(eeg, 0.0)
    assert out.shape == (2, 16)
```

- [ ] **Step 2: 跑测试确认失败**

Run（设 PYTHONPATH 指向 src；在 `EEG-to-Music/` 目录）：
```bash
PY="C:/Users/admin/miniconda3/envs/eegmusic/python.exe"
cd C:/EEG_To_Music/EEG-to-Music && "$PY" -m pytest tests/test_pooling_type.py -v
```
Expected: FAIL（`pooling_type` 不存在 / cls 分支未实现）。

- [ ] **Step 3: 加 config 字段**

在 `eeg_encoder.py` 第 36 行（`self.queue_warmup_steps = ...` 之后）追加：
```python
        # 方向②: 对齐阶段 token 聚合方式（mean=baseline, cls=cls_token）+ eval 窗口自适应
        self.pooling_type = kwargs.get("pooling_type", "mean")
        self.eeg_window = kwargs.get("eeg_window", 125)
```

- [ ] **Step 4: 改 forward_eeg_encoder 加聚合开关**

把 `eeg_encoder.py:168-173` 的：
```python
    def forward_eeg_encoder(self, x, channel_dropout=0.0):
        x = self.forward_encoder(x, channel_dropout)
        aligned_space = F.gelu(self.mlp(x.mean(dim=-2)))
        aligned_space = self.aligned_space_proj(aligned_space)
        aligned_space = self.out_norm_aligned_space(aligned_space)
        return aligned_space
```
改为：
```python
    def forward_eeg_encoder(self, x, channel_dropout=0.0):
        x = self.forward_encoder(x, channel_dropout)
        pooling = getattr(self.config, "pooling_type", "mean")
        if pooling == "cls":
            pooled = x[:, 0, :]                    # cls token，与 pretrain (eeg_encoder.py:104) 一致
        else:
            pooled = x.mean(dim=-2)                # baseline：对所有 token（含 cls）求平均
        aligned_space = F.gelu(self.mlp(pooled))
        aligned_space = self.aligned_space_proj(aligned_space)
        aligned_space = self.out_norm_aligned_space(aligned_space)
        return aligned_space
```

- [ ] **Step 5: 跑测试确认通过**

```bash
cd C:/EEG_To_Music/EEG-to-Music && "$PY" -m pytest tests/test_pooling_type.py -v
```
Expected: 3 passed。

- [ ] **Step 6: 提交**

```bash
git -C C:/EEG_To_Music/EEG-to-Music add src/eegmusic/models/eeg_encoder.py tests/test_pooling_type.py
git -C C:/EEG_To_Music/EEG-to-Music commit -m "feat: add pooling_type switch (mean/cls) to align encoder"
```

---

### Task 2: align.py 透传 pooling_type 与 eeg_window

**Files:**
- Modify: `EEG-to-Music/scripts/align.py:70-107`（main 签名）和 `:168-186`（模型构造后）

**Interfaces:**
- Consumes: Task 1 的 `config.pooling_type` / `config.eeg_window`
- Produces: align 训练能按 yaml 的 `pooling_type` 训练；训练保存的 ckpt config 含 `eeg_window`（供 diagnose 自适应）

- [ ] **Step 1: main 签名加参数**

在 `align.py` `main` 签名（第 103-106 行 `use_memory_bank` 等附近）加：
```python
        use_memory_bank: bool = False,
        queue_size: int = 4096,
        queue_warmup_steps: int = 500,
        pooling_type: str = "mean",
        **kwargs
```

- [ ] **Step 2: 模型构造后写入 config**

在 `align.py` 模型构造块（第 185 行 `use_clap = isinstance(...)` 附近）之前插入：
```python
    # 方向②: 把 pooling_type / eeg_window 写入 config（forward_eeg_encoder 运行时读取；diagnose 评估时自适应窗口）
    eeg_encoder.config.pooling_type = pooling_type
    eeg_encoder.config.eeg_window = eeg_window_size
    print(f"pooling_type: {pooling_type}, eeg_window: {eeg_window_size}", flush=True)
```

- [ ] **Step 3: smoke 验证（cls 配置能初始化训练 1 步）**

临时建 `configs/align_smoke_cls.yaml`（复制 align_smoke.yaml，加 `pooling_type: "cls"`，`max_train_steps: 2`），跑：
```bash
cd C:/EEG_To_Music/EEG-to-Music && "$PY" scripts/align.py --config configs/align_smoke_cls.yaml 2>&1 | head -40
```
Expected: 打印 `pooling_type: cls, eeg_window: 125`，训练能跑完 2 步不报错。完事删掉 smoke 产物。

- [ ] **Step 4: 提交**

```bash
git -C C:/EEG_To_Music/EEG-to-Music add scripts/align.py
git -C C:/EEG_To_Music/EEG-to-Music commit -m "feat: align.py forwards pooling_type and eeg_window to model config"
```

---

### Task 3: 新建 3 个消融配置 yaml

**Files:**
- Create: `EEG-to-Music/configs/align_pool_cls.yaml`
- Create: `EEG-to-Music/configs/align_win2s.yaml`
- Create: `EEG-to-Music/configs/align_win4s.yaml`

**Interfaces:**
- Produces: 三个可被 `align.py --config` 直接驱动的配置，各对应一个消融点。

- [ ] **Step 1: 建 align_pool_cls.yaml（L1a：窗口125 + cls）**

基于 `align_full.yaml`，改 `group_name`、加 `pooling_type`、降步数到 15k：
```yaml
group_name: "eeg_music_align_pool_cls"
data_path: "C:/EEG_To_Music/data/NMED"
working_dir: "C:/EEG_To_Music/eeg_music_work"
pretrain_model_path: "C:/EEG_To_Music/eeg_music_work/results/eeg_music_pretrain_full/22-07-2026-16-24-20/pretrained"
eeg_window_size: 125
eeg_window_stride: 125
pooling_type: "cls"
learning_rate: 1.2e-4
lr_scheduler: "cosine"
lr_warmup_steps: 4000
max_train_steps: 15000
save_every_steps: 1000
max_grad_norm: 1.0
crop_scale: [0.4, 1.0]
noise_level: 0.05
channel_dropout: 0.2
batch_size: 64
val_batch_size: 16
validation_steps: 1000
seed: 622
cache_dir: "C:/EEG_To_Music/eeg_music_work/cache"
gradient_accumulation_steps: 2
mixed_precision: "bf16"
resume_from_checkpoint: null
use_linear_model: true
use_labram_model: false
data_split_type: "default"
```

- [ ] **Step 2: 建 align_win2s.yaml（L2a：窗口250 + mean）**

同上，但：
```yaml
group_name: "eeg_music_align_win2s"
eeg_window_size: 250
eeg_window_stride: 250
pooling_type: "mean"
```
（其余字段与 align_pool_cls.yaml 相同）

- [ ] **Step 3: 建 align_win4s.yaml（L2b：窗口500 + mean）**

同上，但：
```yaml
group_name: "eeg_music_align_win4s"
eeg_window_size: 500
eeg_window_stride: 500
pooling_type: "mean"
batch_size: 32              # 窗口变大，降 per-device batch 保显存
gradient_accumulation_steps: 4   # effective batch = 32*4 = 128
```
（其余字段与 align_pool_cls.yaml 相同）

- [ ] **Step 4: 语法自检（OmegaConf 能加载）**

```bash
PY="C:/Users/admin/miniconda3/envs/eegmusic/python.exe"
"$PY" -c "from omegaconf import OmegaConf; [print(f, OmegaConf.load(f'C:/EEG_To_Music/EEG-to-Music/{f}').get('eeg_window_size'), OmegaConf.load(f'C:/EEG_To_Music/EEG-to-Music/{f}').get('pooling_type')) for f in ['configs/align_pool_cls.yaml','configs/align_win2s.yaml','configs/align_win4s.yaml']]"
```
Expected: 打印三行 `configs/... 125 cls` / `... 250 mean` / `... 500 mean`。

- [ ] **Step 5: 提交**

```bash
git -C C:/EEG_To_Music/EEG-to-Music add configs/align_pool_cls.yaml configs/align_win2s.yaml configs/align_win4s.yaml
git -C C:/EEG_To_Music/EEG-to-Music commit -m "feat: add pooling/window ablation configs (cls/125, mean/250, mean/500)"
```

---

### Task 4: diagnose_50way.py 按窗口自适应

**Files:**
- Modify: `EEG-to-Music/scripts/diagnose_50way.py`（`build_split` 加 window 参数；`main` 按 model.config.eeg_window 建 dataset）

**Interfaces:**
- Consumes: align 训练保存的 ckpt config 含 `eeg_window`
- Produces: diagnose 能评估任意窗口的 ckpt；baseline（config 无 eeg_window）默认 125 复现 0.362

- [ ] **Step 1: build_split 加 window 参数**

把 `diagnose_50way.py` 的 `def build_split(music_sr):` 改为 `def build_split(music_sr, window=125):`，函数体内两处 `window_size=125, stride=125` 改为 `window_size=window, stride=window`。

- [ ] **Step 2: main 按 model.config.eeg_window 建 dataset**

把 `main` 里每个模型的：
```python
        sr, use_clap = music_sr_for(name)
        print(f"[{name}] music_sr={sr} use_clap_align={use_clap}", flush=True)
        dataset, tr, te = build_split(sr)
```
改为：
```python
        sr, use_clap = music_sr_for(name)
        model = load_model(name)
        win = getattr(model.config, "eeg_window", 125)
        print(f"[{name}] music_sr={sr} use_clap_align={use_clap} window={win}", flush=True)
        dataset, tr, te = build_split(sr, window=win)
```
注意：`load_model(name)` 要提前到 `build_split` 之前（原顺序是先 build_split 再 load_model，现在反过来）。

- [ ] **Step 3: 回归验证——baseline 仍复现 0.362**

```bash
cd C:/EEG_To_Music/EEG-to-Music && "$PY" scripts/diagnose_50way.py --models baseline --rounds 2 --train_subsample 500 2>&1 | grep "pair-acc (50-way"
```
Expected: `pair-acc (50-way ID) : 0.36xx`（≈0.362，与之前一致；config 无 eeg_window 默认 125）。

- [ ] **Step 4: 提交**

```bash
git -C C:/EEG_To_Music/EEG-to-Music add scripts/diagnose_50way.py
git -C C:/EEG_To_Music/EEG-to-Music commit -m "feat: diagnose_50way adapts eval window from ckpt config"
```

---

### Task 5: GPU 训练 L1a（cls / 窗口125 / 15k）【后台·用户盯】

**Files:** 无代码改动，仅启动训练。
**产出：** `eeg_music_work/results/eeg_music_align_pool_cls/<ts>/pretrained/`

- [ ] **Step 1: 后台启动训练**

```bash
PY="C:/Users/admin/miniconda3/envs/eegmusic/python.exe"
cd C:/EEG_To_Music/EEG-to-Music && "$PY" scripts/align.py --config configs/align_pool_cls.yaml 2>&1
```
（run_in_background；预计 ~2h。盯 wandb / 控制台 loss 下降。）

- [ ] **Step 2: 训练完成后定位最新 ckpt**

```bash
ls -t C:/EEG_To_Music/eeg_music_work/results/eeg_music_align_pool_cls/ | head -1
```
记下该时间戳目录 `<ts_cls>`，ckpt 路径 = `.../eeg_music_align_pool_cls/<ts_cls>/pretrained`。

- [ ] **Step 3: 诊断 L1a**

把 `MODELS` 里加一个 `"pool_cls": dict(pretrained=<ts_cls>/pretrained, state_dict=None)`（或临时用 `--models`），跑：
```bash
cd C:/EEG_To_Music/EEG-to-Music && "$PY" scripts/diagnose_50way.py --models pool_cls --rounds 10 --train_subsample 2000 2>&1
```
记录 pair-acc / song-acc / gap / top-5 / sim-gap / train-test gap。

---

### Task 6: GPU 训练 L2a/L2b（窗口250 / 500 / 15k）【后台·用户盯】

**Files:** 无代码改动，仅启动训练。

- [ ] **Step 1: 后台启动 L2a（窗口250）**

```bash
cd C:/EEG_To_Music/EEG-to-Music && "$PY" scripts/align.py --config configs/align_win2s.yaml 2>&1
```
（run_in_background；窗口250 显存够用 batch64。）

- [ ] **Step 2: 后台启动 L2b（窗口500）**

```bash
cd C:/EEG_To_Music/EEG-to-Music && "$PY" scripts/align.py --config configs/align_win4s.yaml 2>&1
```
（run_in_background；可等 L2a 跑完再启，避免显存争抢。窗口500 batch32+accum4。）

- [ ] **Step 3: 分别诊断 L2a / L2b**

两个 ckpt 各跑：
```bash
cd C:/EEG_To_Music/EEG-to-Music && "$PY" scripts/diagnose_50way.py --models win2s,win4s --rounds 10 --train_subsample 2000 2>&1
```
（先在 `MODELS` 字典加 `"win2s"`/`"win4s"` 指向各自最新 `<ts>/pretrained`。）

---

### Task 7: 汇总诊断 + 按判据定位瓶颈

**Files:**
- Create: `C:/EEG_To_Music/eeg_music_work/results/ablation_pooling_window.md`

- [ ] **Step 1: 汇总对比表**

把 baseline / pool_cls / win2s / win4s 的诊断数字填入表（pair / song / gap / top5 / sim-gap / train-test gap）。模板：
```markdown
| 点 | 窗口 | pooling | pair-acc | song-acc | gap | top5 | train-test gap |
|---|---|---|---|---|---|---|---|
| baseline | 125 | mean | 0.362 | 0.945 | 0.584 | 0.913 | 0.060 |
| L1a pool_cls | 125 | cls | ... | ... | ... | ... | ... |
| L2a win2s | 250 | mean | ... | ... | ... | ... | ... |
| L2b win4s | 500 | mean | ... | ... | ... | ... | ... |
```

- [ ] **Step 2: 按判据得出结论**

套用 spec 第 6 节判据：
- L1a pair-acc 升 >3pp → pooling 是瓶颈之一；持平 → 不是。
- L2a/L2b pair-acc 升 >5pp 且 song-acc ≥0.90 → **时间分辨率是瓶颈，根因确认**。
- 全持平 → 瓶颈在 patch 或信号上界 → 转层3 或方向③。

- [ ] **Step 3: 写根因结论**

在 `ablation_pooling_window.md` 写一段"瓶颈定位结论 + 下一步建议"（基于实测数字，非猜测）。这是回导师的核心材料之一。

---

### Task 8（条件）: 最有希望的点 full 30k 确认

**触发条件：** Task 7 显示某点 pair-acc 明显升（达判据）。

- [ ] **Step 1: 把该点配置 max_train_steps 改 30000、lr_warmup_steps 改 8000**
- [ ] **Step 2: 后台跑 full 训练 + 诊断**（同 Task 5/6 流程）
- [ ] **Step 3: 更新 ablation 对比表与结论**

---

## Self-Review

**Spec coverage：** spec 第3节实验矩阵（层1 L1a/L1b、层2 L2a/L2b）→ Task 1-2 实现 pooling 开关、Task 3 建配置、Task 5=L1a、Task 6=L2a/L2b。L1b（attention pooling）按 spec 标"视 L1a 结果决定"，留作 Task 8 后续；层3（patch）按 spec"暂不纳入"，正确。spec 第4节控制变量 → Global Constraints + 各 Task 控制。第5节训练协议 → Task 5/6。第6节判据 → Task 7。第8节工程改动 → Task 1-4 全覆盖。✓

**Placeholder scan：** 无 TBD/TODO；所有代码块完整。✓

**Type consistency：** `pooling_type`（str）、`eeg_window`（int）在 config/align.py/forward_eeg_encoder/diagnose 四处一致；`forward_eeg_encoder` 返回 [B, aligned_space_dim]，cls/mean 两分支输出形状一致。✓
