# LaBraM 迁移实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement task-by-task. Steps use checkbox (`- [ ]`).

**Goal:** 用 braindecode InterpolatedLaBraM（2500h 预训练）替换从零 DINO 的 EEG 编码器底座，追平/超过论文 50-way ID 48.7%（当前 baseline 36.5%）。

**Architecture:** LaBraM 是 EEG 基础模型（ICLR 2024 spotlight），在 125 通道 NMED-T 上 fine-tune 对齐（EEG↔音频 CLIP loss），输出 embedding 接 ridge + AudioLDM。核心改动：EEG 窗口 1秒→15秒（LaBraM 预训练要求 n_times=3000@200Hz）+ EEG 编码器 DINO→LaBraM + 内部重采样 125→200Hz。ridge/AudioLDM 不动。

**Tech Stack:** braindecode 1.6.1（InterpolatedLaBraM）、MNE（GSN-HydroCel-129 montage）、torchaudio（重采样）、torch 2.6 cu124。**labram env**（py3.11，`C:/Users/admin/miniconda3/envs/labram/python.exe`）跑训练 + 评估；原 eegmusic env（py3.10）保留给 ridge+AudioLDM 生成。

## Global Constraints

- **Python 环境**：LaBraM 训练/评估用 **labram env**（`PY_LABRAM="C:/Users/admin/miniconda3/envs/labram/python.exe"`，braindecode 1.6.1）。脚本 cwd `C:/EEG_To_Music/EEG-to-Music`。
- **LaBraM 硬约束**：input 必须 `[B, 125, 3000]`（15 秒 @200Hz），1 秒不行（pos_embed 不切片）。已 smoke 验证。
- **通道适配**：NMED-T 是 EGI GES300（128 通道 Geodesic），用 `mne.channels.make_standard_montage('GSN-HydroCel-129').ch_names[:125]` 的 chs_info 喂 InterpolatedLaBraM（`interpolation_mode='always'`，坐标插值）。
- **LaBraM 配置**：`n_times=3000, patch_size=200, embed_dim=200, num_layers=12, num_heads=10`（全 default 除 n_times/chs_info）。from_pretrained `braindecode/labram-pretrained`。
- **离线**：训练/推理前导 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline`（LaBraM 权重已在 HF cache）。
- **GPU**：单 RTX 3090，LaBraM-base 5.8M 参数，batch 64-128 都行，训练快（~30min/15k step）。
- **版本控制**：内层 EEG-to-Music git repo，每 task commit（英文 message）。
- **复用**：EEG-to-Music/src/eegmusic/models/stat_model.py 的 `StatHead`（200→512 投影）、whisper.py 的 `WhisperEncoder`、common.py 的 `ModelOutput` 不动，labram env 装 eegmusic 复用。
- **baseline 对照**：baseline 50-way 36.5% / 14-way 86.2% / CLAP sim 0.686（Whisper+AudioLDM）。LaBraM 目标超 36.5%，追 48.7%。

---

## File Structure

| 文件 | 责任 | 动作 |
|---|---|---|
| `EEG-to-Music/src/eegmusic/models/labram_encoder.py` | EEGEncoderForLabramAlign（InterpolatedLaBraM + Resample + StatHead） | 新建 |
| `EEG-to-Music/src/eegmusic/datasets/nmed_labram.py` | LaBraMDataset（15秒窗口 + EGI chs_info） | 新建 |
| `EEG-to-Music/scripts/align_labram.py` | LaBraM 对齐训练（CLIP loss） | 新建 |
| `EEG-to-Music/scripts/eval_labram.py` | LaBraM 50-way/14-way 评估 | 新建 |
| `EEG-to-Music/configs/align_labram.yaml` | LaBraM 训练配置 | 新建 |
| `EEG-to-Music/scripts/smoke_labram_train.py` | 训练冒烟（LaBraM encoder + 1 batch forward+loss） | 新建 |

---

## Task 0: labram env 装 eegmusic + 验证复用模块

**目的**：labram env 能 import eegmusic 的 StatHead/WhisperEncoder/ModelOutput（训练复用），不装 audioldm（LaBraM 训练不用）。

**Files:** 无新增（装包 + 验证）

- [ ] **Step 1: labram env pip install eegmusic（editable，不装 audioldm 依赖）**

```bash
PY_LABRAM="C:/Users/admin/miniconda3/envs/labram/python.exe"
cd /c/EEG_To_Music/EEG-to-Music
"$PY_LABRAM" -m pip install -e . --no-deps 2>&1 | tail -3
```
`--no-deps` 避免 audioldm 依赖。eegmusic 本身纯 Python。

- [ ] **Step 2: 验证复用模块 import**

```bash
"$PY_LABRAM" -c "from eegmusic.models.stat_model import StatHead; from eegmusic.models.whisper import WhisperEncoder, CLAPEncoder; from eegmusic.models.common import ModelOutput; print('eegmusic modules ok')" 2>&1 | tail -5
```
Expected: `eegmusic modules ok`。若报 audioldm import（eegmusic/__init__ 触发），改 Step 1 或在 labram env `pip install` 缺的小依赖（不装 audioldm）。若 eegmusic/__init__.py import audioldm，临时注释该行（仅 labram env 用，不影响 eegmusic env）。

- [ ] **Step 3: 验证 braindecode + LaBraM + eegmusic 同 env**

```bash
"$PY_LABRAM" -c "import braindecode, torch; from braindecode.models import InterpolatedLaBraM; from eegmusic.models.stat_model import StatHead; print('all ok', braindecode.__version__, torch.cuda.is_available())" 2>&1 | tail -3
```
Expected: `all ok 1.6.1 True`。

- [ ] **Step 4: Commit（若改了 eegmusic/__init__）**

```bash
git -C /c/EEG_To_Music/EEG-to-Music add -A && git commit -m "chore(labram): eegmusic importable in labram env (no audioldm)" --allow-empty
```

---

## Task 1: LaBraMDataset（15秒窗口 + EGI chs_info）

**目的**：dataset 返回 15 秒 EEG 窗口（125 通道 @125Hz）+ 对应 15 秒音频 + EGI chs_info（给 InterpolatedLaBraM 插值）。

**Files:**
- Create: `EEG-to-Music/src/eegmusic/datasets/nmed_labram.py`
- Reference: `EEG-to-Music/src/eegmusic/datasets/nmed.py`（复用 window_generator/convert_sr/SONG2ID 逻辑）

**Interfaces:**
- Produces: `LaBraMDataset(data_path, window_size=1875, stride=1875, music_sr=48000)` → `__getitem__` 返回 `{eeg:[125,1875], music:[15s×sr], chs_info:list, song_name}`。eeg 是 125Hz（encoder 内部重采样 200Hz）。

- [ ] **Step 1: 写 nmed_labram.py（基于 nmed.py，window_size=1875）**

```python
"""LaBraMDataset: 15 秒窗口 EEG + 音频 + EGI chs_info（给 InterpolatedLaBraM）。
基于 nmed.py 的 NMEDDataset，window_size=1875（15s@125Hz）。"""
import os, re, numpy as np, scipy.io, mne, torch
from torch.utils.data import Dataset
from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t, convert_sr

# EGI GSN-HydroCel-129 montage → 125 通道 chs_info（全局缓存，避免每次重建）
_MONTAGE = mne.channels.make_standard_montage('GSN-HydroCel-129')
_CH_NAMES_125 = _MONTAGE.ch_names[:125]
_INFO = mne.create_info(_CH_NAMES_125, sfreq=200, ch_types='eeg')
_INFO.set_montage(_MONTAGE)
CHS_INFO_125 = _INFO['chs']  # list of dict(ch_name, loc)

def window_generator(ts_length, window_size, stride):
    ts_length = ts_length - ts_length % window_size
    for i in range(0, ts_length - window_size, stride):
        yield i, i + window_size

class LaBraMDataset(Dataset):
    """15 秒窗口 NMED-T/H。返回 eeg[125,1875]@125Hz + music[15s] + chs_info。"""
    def __init__(self, base_dataset_cls, data_path, window_size=1875, stride=1875,
                 subject=None, music_sr=48000):
        # 复用 NMEDDataset 的 EEG/music 加载，但用 15s window
        self.EEG_SR = 125
        self.MUSIC_SR = music_sr
        self.window_size = window_size
        self.stride = stride
        music_path = os.path.join(data_path, 'music')
        eeg_path = os.path.join(data_path, 'data_processed')
        # 加载 music（复用 NMEDDataset 的 SONG2ID/normalize 逻辑）
        # 直接构造一个临时 NMEDDataset 拿 self.music + SONG2ID
        tmp = base_dataset_cls(data_path=data_path, window_size=window_size, stride=stride,
                               subject=subject, music_sr=music_sr)
        self.music = tmp.music
        self.SONG2ID = tmp.SONG2ID
        self.eeg = tmp.eeg  # 已经按 window_size 切好的窗口索引（eeg_info list）
    def __len__(self): return len(self.eeg)
    def __getitem__(self, idx):
        info = self.eeg[idx]
        d = info['eeg']
        song_id = info['song_id']; song_name = info['song_name']
        eeg_data = d[f'data{song_id}'] if info.get('repeat_id') is None else d[f'data{song_id}_{info["repeat_id"]}']
        eeg = eeg_data[:, info['eeg_start']:info['eeg_end'], info['sub_idx']]  # [125, 1875]
        eeg = (eeg - eeg.mean(axis=1, keepdims=True)) / (eeg.std(axis=1, keepdims=True) + 1e-6)
        music = [m['audio'] for m in self.music if m['song_name'] == song_name][0]
        mu_start = convert_sr(info['eeg_start'], self.EEG_SR, self.MUSIC_SR)
        mu_end = convert_sr(info['eeg_end'], self.EEG_SR, self.MUSIC_SR)
        mu_end = min(mu_end, len(music))
        return {'eeg': torch.FloatTensor(eeg), 'music': torch.FloatTensor(music[mu_start:mu_end]),
                'chs_info': CHS_INFO_125, 'song_name': song_name, 'song_id': song_id}
```
注意：`base_dataset_cls` 传 NMEDDataset_t 或 NMEDDataset_h。NMEDDataset 的 window_generator 已按 window_size 切，所以 tmp.eeg 含 15s 窗口。eeg_data key 处理参考 nmed.py __getitem__（H 的 repeat_id）。

- [ ] **Step 2: 冒烟 dataset（返回 shape）**

```bash
"$PY_LABRAM" -c "
from eegmusic.datasets.nmed_labram import LaBraMDataset
from eegmusic.datasets.nmed import NMEDDataset_t
ds = LaBraMDataset(NMEDDataset_t, data_path='C:/EEG_To_Music/data/NMED/T', window_size=1875, stride=1875, music_sr=48000)
print('len:', len(ds))
s = ds[0]
print('eeg:', s['eeg'].shape, 'music:', s['music'].shape, 'chs:', len(s['chs_info']), s['chs_info'][0]['ch_name'])
" 2>&1 | tail -5
```
Expected: eeg `[1875]`→实际 `[125,1875]`，music `[15×48000=720000]` 或更短，chs 125, E1。若 eeg shape 不对，查 nmed.py eeg_data key。

- [ ] **Step 3: Commit**

```bash
git -C /c/EEG_To_Music/EEG-to-Music add src/eegmusic/datasets/nmed_labram.py
git commit -m "feat(labram): LaBraMDataset 15s window + EGI chs_info"
```

---

## Task 2: EEGEncoderForLabramAlign（InterpolatedLaBraM + Resample + StatHead）

**目的**：EEG encoder = Resample(125→200) + InterpolatedLaBraM（加载预训练）+ StatHead（200→512），输出 aligned_space 给 CLIP loss。

**Files:**
- Create: `EEG-to-Music/src/eegmusic/models/labram_encoder.py`
- Consumes: `StatHead`（stat_model.py）、`WhisperEncoder/CLAPEncoder`（whisper.py）、`ModelOutput`（common.py）、`CHS_INFO_125`（nmed_labram.py）

**Interfaces:**
- Produces: `EEGEncoderForLabramAlign(use_clap=True, aligned_space_dim=512)`，`.forward(eeg[B,125,1875], music[B,15s], music_pp)` → `ModelOutput(loss, acc)`；`.forward_eeg_encoder(eeg)` → aligned_space `[B,512]`（给 ridge 提特征）。

- [ ] **Step 1: 写 labram_encoder.py**

```python
"""EEGEncoderForLabramAlign: LaBraM 底座 + StatHead 投影 + CLIP 对齐 loss。
EEG 输入 [B,125,1875]@125Hz → Resample 200Hz [B,125,3000] → InterpolatedLaBraM → [B,200] → StatHead → aligned_space[B,512]。"""
import torch, torch.nn as nn, torch.nn.functional as F
import torchaudio.transforms as TT
from braindecode.models import InterpolatedLaBraM
from .stat_model import StatHead
from .whisper import WhisperEncoder, CLAPEncoder
from .common import ModelOutput
from ..datasets.nmed_labram import CHS_INFO_125

class EEGEncoderForLabramAlign(nn.Module):
    def __init__(self, use_clap=True, aligned_space_dim=512, freeze_backbone=False):
        super().__init__()
        self.resampler = TT.Resample(orig_freq=125, new_freq=200)
        # LaBraM 预训练底座 + EGI 通道插值
        self.backbone = InterpolatedLaBraM.from_pretrained(
            "braindecode/labram-pretrained",
            chs_info=CHS_INFO_125, n_times=3000, sfreq=200, n_chans=125,
            input_window_seconds=15.0, interpolation_mode='always',
        )
        if freeze_backbone:
            self.backbone.requires_grad_(False)
        emb = 200  # LaBraM embed_dim
        self.aligned_space_proj = StatHead(emb, aligned_space_dim)
        self.out_norm_aligned_space = nn.LayerNorm(aligned_space_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.log(torch.tensor(1/0.07)))
        self.use_clap = use_clap
        if use_clap:
            self.whisper = CLAPEncoder(aligned_space_dim=aligned_space_dim)
        else:
            self.whisper = WhisperEncoder(model_name='openai/whisper-base', aligned_space_dim=aligned_space_dim)
        self.whisper.model.requires_grad_(False)

    def forward_eeg_encoder(self, eeg, channel_dropout=0.0):
        # eeg: [B,125,1875]@125Hz → 200Hz
        x = self.resampler(eeg)  # [B,125,3000]
        x = self.backbone(x)     # [B,200] (mean-pool)
        aligned = self.out_norm_aligned_space(self.aligned_space_proj(x))
        return aligned

    def forward(self, eeg, music, music_preprocessed=None, channel_dropout=0.0):
        eeg_features = self.forward_eeg_encoder(eeg, channel_dropout)
        if music_preprocessed is not None:
            audio_features = self.whisper(music_preprocessed)
        else:
            audio_features = self.forward_whisper(music)
        logit_scale = self.logit_scale.exp()
        e = F.normalize(eeg_features, dim=-1); a = F.normalize(audio_features, dim=-1)
        logits = logit_scale * e @ a.t()
        labels = torch.arange(logits.shape[0], device=eeg.device)
        loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2
        with torch.no_grad():
            acc = (logits.argmax(-1) == labels).float().mean()
        return ModelOutput(loss=loss, acc=acc)

    def forward_whisper(self, x):
        x = self.whisper.preprocess(x).to(x.device)
        return self.whisper(x)
```

- [ ] **Step 2: 写冒烟 smoke_labram_train.py**

```python
"""LaBraM encoder 训练冒烟：构造 + 1 batch forward + loss 出值。"""
import os
os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
import torch
from eegmusic.models.labram_encoder import EEGEncoderForLabramAlign
m = EEGEncoderForLabramAlign(use_clap=True).cuda()
eeg = torch.randn(4, 125, 1875).cuda()       # 15s @125Hz
music = torch.randn(4, 48000*15).cuda()      # 15s @48k (CLAP)
out = m(eeg, music)
print("loss:", float(out.loss), "acc:", float(out.acc))
assert torch.isfinite(out.loss)
print("SMOKE LABRAM TRAIN OK")
```

- [ ] **Step 3: 跑冒烟**

```bash
cd /c/EEG_To_Music/EEG-to-Music
PY_LABRAM="C:/Users/admin/miniconda3/envs/labram/python.exe"
"$PY_LABRAM" scripts/smoke_labram_train.py 2>&1 | grep -vE "FutureWarning|warnings|UserWarning|Automatic|Creating Raw|Range|Ready|Setting" | tail -8
```
Expected: `loss: <有限值> acc: 0.x`，`SMOKE LABRAM TRAIN OK`。OOM 则 batch 改 2。

- [ ] **Step 4: Commit**

```bash
git -C /c/EEG_To_Music/EEG-to-Music add src/eegmusic/models/labram_encoder.py scripts/smoke_labram_train.py
git commit -m "feat(labram): EEGEncoderForLabramAlign (InterpolatedLaBraM+StatHead+resample)"
```

---

## Task 3: align_labram.py 训练脚本 + config

**目的**：用 LaBraM encoder 跑 CLIP 对齐训练（labram env），15s 窗口，batch 64。

**Files:**
- Create: `EEG-to-Music/scripts/align_labram.py`、`EEG-to-Music/configs/align_labram.yaml`

- [ ] **Step 1: 写 align_labram.yaml**

```yaml
group_name: "eeg_music_align_labram"
data_path: "C:/EEG_To_Music/data/NMED"
working_dir: "C:/EEG_To_Music/eeg_music_work"
use_clap: true
window_size: 1875        # 15s @125Hz
stride: 1875
music_sr: 48000          # CLAP 48k
learning_rate: 1.2e-4
lr_scheduler: "cosine"
lr_warmup_steps: 500
max_train_steps: 15000
batch_size: 64
gradient_accumulation_steps: 1
mixed_precision: "bf16"
seed: 622
validation_split: 0.05
val_batch_size: 16
```

- [ ] **Step 2: 写 align_labram.py（简化训练循环，不用 accelerate，单 GPU）**

骨架（关键部分）：
```python
"""LaBraM 对齐训练：EEGEncoderForLabramAlign + CLIP loss，15s 窗口。labram env。"""
import os, argparse, json, numpy as np, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, ConcatDataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm
os.environ.setdefault('HF_HUB_OFFLINE','1'); os.environ.setdefault('TRANSFORMERS_OFFLINE','1'); os.environ.setdefault('WANDB_MODE','offline')
from eegmusic.datasets.nmed_labram import LaBraMDataset
from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t
from eegmusic.models.labram_encoder import EEGEncoderForLabramAlign
from omegaconf import OmegaConf

def main(cfg):
    torch.manual_seed(cfg.seed)
    # dataset
    ds = []
    hdp = os.path.join(cfg.data_path, 'H', 'data_processed')
    if os.path.isdir(hdp):
        ds.append(LaBraMDataset(NMEDDataset_h, os.path.join(cfg.data_path,'H'), cfg.window_size, cfg.stride, music_sr=cfg.music_sr))
    ds.append(LaBraMDataset(NMEDDataset_t, os.path.join(cfg.data_path,'T'), cfg.window_size, cfg.stride, music_sr=cfg.music_sr))
    dataset = ConcatDataset(ds) if len(ds)>1 else ds[0]
    idx = list(range(len(dataset)))
    tr, te = train_test_split(idx, test_size=cfg.validation_split, random_state=42)
    train_loader = DataLoader(Subset(dataset,tr), batch_size=cfg.batch_size, shuffle=True, num_workers=0, drop_last=True)
    # model
    model = EEGEncoderForLabramAlign(use_clap=cfg.use_clap).cuda()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.learning_rate)
    out_dir = os.path.join(cfg.working_dir, 'results', cfg.group_name)
    os.makedirs(out_dir, exist_ok=True)
    # train
    step = 0
    for epoch in range(999):
        for batch in train_loader:
            eeg = batch['eeg'].cuda(); music = batch['music'].cuda()
            with torch.cuda.amp.autocast(enabled=cfg.mixed_precision=='bf16', dtype=torch.bfloat16):
                out = model(eeg, music)
            opt.zero_grad(); out.loss.backward(); opt.step()
            if step % 50 == 0: print(f"step {step} loss {out.loss.item():.4f} acc {out.acc.item():.4f}", flush=True)
            if step % 1000 == 0 and step > 0:
                torch.save(model.state_dict(), os.path.join(out_dir, f'model_{step}.pt'))
            step += 1
            if step >= cfg.max_train_steps: break
        if step >= cfg.max_train_steps: break
    torch.save(model.state_dict(), os.path.join(out_dir, 'model_final.pt'))
    print("DONE", out_dir)

if __name__=='__main__':
    cfg = OmegaConf.load(argparse.ArgumentParser().add_argument('--config').parse_args().config)
    main(cfg)
```
注意：CLAP 的 music preprocess 在 EEGEncoderForLabramAlign.forward_whisper 内（music_preprocessed=None 走 forward_whisper）。15s CLAP audio OK。

- [ ] **Step 3: 启动训练（后台，~30min）**

```bash
cd /c/EEG_To_Music/EEG-to-Music
PY_LABRAM="C:/Users/admin/miniconda3/envs/labram/python.exe"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
"$PY_LABRAM" scripts/align_labram.py --config configs/align_labram.yaml 2>&1
```
Expected: step loss 下降，定期存 model_*.pt。30min 完成。

- [ ] **Step 4: Commit**

```bash
git -C /c/EEG_To_Music/EEG-to-Music add scripts/align_labram.py configs/align_labram.yaml
git commit -m "feat(labram): align_labram training script + config"
```

---

## Task 4: LaBraM 50-way 评估

**目的**：用 LaBraM encoder 在 val set 算 50-way/14-way ID（对比 baseline 36.5%，追 48.7%）。

**Files:**
- Create: `EEG-to-Music/scripts/eval_labram.py`

- [ ] **Step 1: 写 eval_labram.py（50-way/14-way，复用 eval_embspace 逻辑）**

```python
"""LaBraM 50-way/14-way 评估。加载训练好的 EEGEncoderForLabramAlign，val set N-way acc。"""
import os, argparse, numpy as np, torch
os.environ.setdefault('HF_HUB_OFFLINE','1'); os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
from torch.utils.data import DataLoader, Subset, ConcatDataset
from sklearn.model_selection import train_test_split
from eegmusic.datasets.nmed_labram import LaBraMDataset
from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t
from eegmusic.models.labram_encoder import EEGEncoderForLabramAlign
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--use_clap', type=int, default=1)
args = ap.parse_args()
ds = []
hdp = os.path.join('C:/EEG_To_Music/data/NMED','H','data_processed')
if os.path.isdir(hdp): ds.append(LaBraMDataset(NMEDDataset_h, os.path.join('C:/EEG_To_Music/data/NMED','H'), music_sr=48000 if args.use_clap else 16000))
ds.append(LaBraMDataset(NMEDDataset_t, os.path.join('C:/EEG_To_Music/data/NMED','T'), music_sr=48000 if args.use_clap else 16000))
dataset = ConcatDataset(ds) if len(ds)>1 else ds[0]
idx = list(range(len(dataset))); _, te = train_test_split(idx, test_size=0.05, random_state=42)
model = EEGEncoderForLabramAlign(use_clap=bool(args.use_clap)).cuda()
model.load_state_dict(torch.load(args.ckpt), strict=False); model.eval()
acc50 = []
for _ in range(10):
    loader = DataLoader(Subset(dataset,te), batch_size=50, shuffle=True, num_workers=0, drop_last=True)
    accs = []
    for b in loader:
        with torch.no_grad():
            out = model(b['eeg'].cuda(), b['music'].cuda())
        accs.append(out.acc.item())
    acc50.append(np.mean(accs))
print(f"50-way acc: {np.mean(acc50):.4f} ± {np.std(acc50):.4f}")
```

- [ ] **Step 2: 跑评估**

```bash
CKPT=$(ls -t /c/EEG_To_Music/eeg_music_work/results/eeg_music_align_labram/model_*.pt | head -1)
"$PY_LABRAM" scripts/eval_labram.py --ckpt "$CKPT" --use_clap 1 2>&1 | grep -iE "50-way|acc" | tail -3
```
Expected: `50-way acc: 0.xx`。对比 baseline 0.365。

- [ ] **Step 3: Commit + 记录**

```bash
git -C /c/EEG_To_Music/EEG-to-Music add scripts/eval_labram.py
git commit -m "feat(labram): eval_labram 50-way/14-way" --allow-empty
```
记录 50-way 到 `eeg_music_work/results/eval_labram.md`。

---

## Notes

- **通道映射精确性**：`ch_names[:125]` 假设 data21 的 125 通道 = EGI GSN 前 125。若 NMED-T 实际是 E1-E124+E129 等子集，效果可能略降；但 `interpolation_mode='always'` 用坐标插值，对顺序错配鲁棒。若 50-way 远低于预期，下载 NMED-T raw（NN_1_raw.mat）拿精确 chanlocs 核对。
- **15s 窗口样本数**：NMED-T 20 人 × 10 歌 × ~18 窗(278s/15s) ≈ 3600 窗口（vs 1秒 56880）。batch 64，~56 step/epoch，15k step ≈ 267 epoch，够对比学习收敛。
- **若 50-way < 36.5**（LaBraM domain shift 到音乐 EEG 不如预期）：回退 A1（CLAP 持平 baseline），或加 layer-wise lr decay、更长训练、或 LaBraM-large。
- **audioldm 评估**：LaBraM 提 EEG 特征（eval_labram 同 forward_eeg_encoder）→ 存 npy → eegmusic env 跑 ridge+AudioLDM（复用 generate_eeg_features/recon_music，改 --align_ckpt 为 LaBraM 特征目录）。
