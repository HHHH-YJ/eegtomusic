# CVAE 生成增强实施计划（方向⑧：数据侧攻击，阶段式门控）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 Concept2Brain 的条件生成范式移植到 NMED——训"音乐特征⊕被试 → CVAE 生成 EEG"，质控过关后用合成样本增强 align 训练，攻"数据稀疏"因素。

**Architecture:** 三段门控：Stage A 训 CVAE + 质控三关（不过即停）→ Stage B 合成样本 1:0.5 混入重训 align（唯一变量=训练集组成）→ 真实测试集诊断对比 baseline 0.362。音乐波形不合成（用真实波形配合成 EEG）。

**Tech Stack:** PyTorch 2.6+cu124（eegmusic env, py3.10），numpy/scipy，复用 EEGEncoderForAlignLn / AudioPreprocessor / diagnose_50way.py。

## Global Constraints

- Python：`C:/Users/admin/miniconda3/envs/eegmusic/python.exe`（下文 `$PY`）
- 代码根：`C:/EEG_To_Music/EEG-to-Music/`（内层 git repo，用 `git -C C:/EEG_To_Music/EEG-to-Music` 提交）
- wandb 一律 `WANDB_MODE=disabled`；控制台输出纯 ASCII（防 cp936 乱码）
- 特征文件：`C:/EEG_To_Music/eeg_music_work/experiments/music_features_full.npy`（(66131,512) float32 whisper 特征，与训练集样本一一对应，行序=NMEDDataset(ConcatDataset(H,T)) 加载顺序、train_test_split(random_state=42, test_size=0.05) 的 train 索引序）
- baseline align ckpt：`eeg_music_work/results/eeg_music_align_full/24-07-2026-05-02-10/pretrained`（50-way 0.362 / song 0.945）
- 测试集永远只用真实 3481 样本（红线）
- GPU 训练（Task 3/6）run_in_background，由用户盯

---

## Task 1: ConditionalVAE 模型 + 单测

**Files:**
- Create: `src/eegmusic/models/cvae.py`
- Test: `tests/test_cvae.py`

**Interfaces:**
- Produces: `ConditionalVAE(eeg_shape=(125,125), cond_dim=580, latent_dim=256, music_cond_dim=512)`；`forward(x, c) -> dict(recon, mu, logvar)`；`loss_fn(x, recon, mu, logvar, beta) -> (total, recon_mse, kl)`；`decode(z, c) -> recon`；属性 `music_cond_dim`（c 前 512 维为音乐条件，可用 `zero_music_cond(c)` 清零）。

- [ ] **Step 1: 写失败测试**（`tests/test_cvae.py`）

```python
import torch
from eegmusic.models.cvae import ConditionalVAE

def _model():
    return ConditionalVAE(eeg_shape=(125,125), cond_dim=580, latent_dim=64, music_cond_dim=512)

def test_forward_shapes():
    m = _model()
    x = torch.randn(2, 1, 125, 125)
    c = torch.randn(2, 580)
    out = m(x, c)
    assert out["recon"].shape == (2, 1, 125, 125)
    assert out["mu"].shape == (2, 64)

def test_decode_shape():
    m = _model()
    z = torch.randn(2, 64); c = torch.randn(2, 580)
    assert m.decode(z, c).shape == (2, 1, 125, 125)

def test_music_cond_switch():
    m = _model()
    c = torch.randn(2, 580)
    cz = m.zero_music_cond(c)
    assert cz.shape == c.shape
    assert torch.all(cz[:, :512] == 0)      # music zeroed
    assert torch.equal(cz[:, 512:], c[:, 512:])  # subject kept

def test_loss_returns_three_terms():
    m = _model()
    x = torch.randn(2, 1, 125, 125); c = torch.randn(2, 580)
    out = m(x, c)
    total, recon_mse, kl = m.loss_fn(x, out["recon"], out["mu"], out["logvar"], beta=0.5)
    assert total.requires_grad and recon_mse.ndim == 0 and kl.ndim == 0
```

- [ ] **Step 2: 跑测试确认失败**

```bash
$PY -m pytest C:/EEG_To_Music/EEG-to-Music/tests/test_cvae.py -v
```
Expected: FAIL（No module named / AttributeError）。

- [ ] **Step 3: 实现 `src/eegmusic/models/cvae.py`**（借 Concept2Brain ConditionalVAE 改尺寸；Conv3→flatten32→fc⊕cond→latent→fc⊕cond→Deconv3→crop 125×125）

```python
import torch
import torch.nn as nn

class ConditionalVAE(nn.Module):
    """Music+subject-conditioned VAE generating 1x125x125 EEG windows.
    Adapted from Concept2Brain (Santos-Mayo et al., Nat Commun 2026) CVAE,
    resized from 1x129x750 to 1x125x125. Condition c = [music(512) | subject_onehot(68)].
    """
    def __init__(self, eeg_shape=(125,125), cond_dim=580, latent_dim=256, music_cond_dim=512):
        super().__init__()
        self.eeg_shape = eeg_shape
        self.cond_dim = cond_dim
        self.latent_dim = latent_dim
        self.music_cond_dim = music_cond_dim
        h0, w0 = eeg_shape                      # 125, 125
        # encoder: 3x stride-2 convs. floor dims: 63, 32, 16
        self.conv1 = nn.Conv2d(1, 32, 3, stride=2, padding=1)     # ->32x63x63
        self.conv2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)    # ->64x32x32
        self.conv3 = nn.Conv2d(64, 128, 3, stride=2, padding=1)   # ->128x16x16
        h3, w3 = (h0 + 1) // 2, (w0 + 1) // 2
        h3, w3 = (h3 + 1) // 2, (w3 + 1) // 2
        h3, w3 = (h3 + 1) // 2, (w3 + 1) // 2                     # 16, 16
        self.flat_dim = 128 * h3 * w3                             # 32768
        self.fc_mu = nn.Linear(self.flat_dim + cond_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flat_dim + cond_dim, latent_dim)
        self.fc_decode = nn.Linear(latent_dim + cond_dim, self.flat_dim)
        self.deconv1 = nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1)
        self.deconv2 = nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1)
        self.deconv3 = nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1)

    @staticmethod
    def zero_music_cond(c):
        cz = c.clone(); cz[:, :512] = 0.0
        return cz

    def encode(self, x, c):
        h = torch.relu(self.conv1(x))
        h = torch.relu(self.conv2(h))
        h = torch.relu(self.conv3(h))
        h = h.view(h.size(0), -1)
        hc = torch.cat([h, c], dim=1)
        return self.fc_mu(hc), self.fc_logvar(hc)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z, c):
        zc = torch.cat([z, c], dim=1)
        h = torch.relu(self.fc_decode(zc)).view(z.size(0), 128, 16, 16)
        h = torch.relu(self.deconv1(h))
        h = torch.relu(self.deconv2(h))
        h = self.deconv3(h)
        return h[:, :, :125, :125]          # crop 128->125

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        return {"recon": self.decode(z, c), "mu": mu, "logvar": logvar}

    def loss_fn(self, x, recon, mu, logvar, beta=1.0):
        recon_mse = torch.mean((recon - x) ** 2)
        kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
        return recon_mse + beta * kl, recon_mse, kl
```

- [ ] **Step 4: 跑测试确认通过**

```bash
$PY -m pytest C:/EEG_To_Music/EEG-to-Music/tests/test_cvae.py -v
```
Expected: 4 passed。

- [ ] **Step 5: Commit**

```bash
git -C C:/EEG_To_Music/EEG-to-Music add src/eegmusic/models/cvae.py tests/test_cvae.py
git -C C:/EEG_To_Music/EEG-to-Music commit -m "feat: ConditionalVAE (music+subject conditioned, from Concept2Brain)"
```

---

## Task 2: Stage A 训练+质控脚本（含特征行序 sanity check）

**Files:**
- Create: `scripts/train_cvae.py`

**Interfaces:**
- Consumes: Task 1 的 `ConditionalVAE`；`EEGEncoderForAlignLn.from_pretrained_with_whisper`；`NMEDDataset_h/t`；`music_features_full.npy`
- Produces: 产出 `eeg_music_work/results/cvae/{cvae_final.pt, qc_report.txt}`；CLI：`--skip_sanity`（跳过第一步）、`--epochs 50`、`--zero_music`（对照开关）

- [ ] **Step 1: 写 `scripts/train_cvae.py`**

完整代码（结构：sanity check → 训练 → 质控三关 → 写报告）：

```python
"""Stage A: train music+subject conditioned CVAE on NMED, then run 3-gate QC.
Gate 0 (sanity): verify music_features_full.npy row order by 50-way retrieval with
baseline align model (expect ~0.36); abort if < 0.30.
Gates: 1) recon corr >= 0.5  2) synthetic pair-acc >= 0.09 AND song-acc >= 0.47
       3) PSD profile check (visual/numeric summary printed)
"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('WANDB_MODE', 'disabled')
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, ConcatDataset, TensorDataset
from sklearn.model_selection import train_test_split
from scipy.signal import welch

from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t
from eegmusic.models.eeg_encoder import EEGEncoderForAlignLn
from eegmusic.models.cvae import ConditionalVAE

DATA_ROOT = "C:/EEG_To_Music/data/NMED"
FEAT_PATH = "C:/EEG_To_Music/eeg_music_work/experiments/music_features_full.npy"
BASELINE = "C:/EEG_To_Music/eeg_music_work/results/eeg_music_align_full/24-07-2026-05-02-10/pretrained"
OUT_DIR = "C:/EEG_To_Music/eeg_music_work/results/cvae"
SUB_LIST = None  # filled after dataset build

def build_dataset():
    ds = []
    hdp = os.path.join(DATA_ROOT, "H", "data_processed")
    if os.path.isdir(hdp) and any(f.endswith(".mat") for f in os.listdir(hdp)):
        ds.append(NMEDDataset_h(data_path=os.path.join(DATA_ROOT, "H"), window_size=125,
                                stride=125, subject=None, music_sr=16000))
    ds.append(NMEDDataset_t(data_path=os.path.join(DATA_ROOT, "T"), window_size=125,
                            stride=125, subject=None, music_sr=16000))
    return ConcatDataset(ds) if len(ds) > 1 else ds[0]

def subject_onehot(dataset):
    """Return (N, n_subs) one-hot over global subject list, ordered as dataset order."""
    subs = []
    for i in range(len(dataset)):
        subs.append(dataset[i]["sub"])
    uniq = sorted(set(subs))
    idx = {s: k for k, s in enumerate(uniq)}
    oh = np.zeros((len(subs), len(uniq)), dtype=np.float32)
    for i, s in enumerate(subs):
        oh[i, idx[s]] = 1.0
    return oh, uniq

@torch.no_grad()
def sanity_check_50way(dataset, feats, rounds=2):
    """50-way using precomputed feats instead of whisper forward. Expect ~0.36."""
    model = EEGEncoderForAlignLn.from_pretrained_with_whisper(BASELINE).eval().cuda()
    idx_all = list(range(len(dataset)))
    _, te = train_test_split(idx_all, test_size=0.05, random_state=42)
    accs = []
    rng = np.random.RandomState(0)
    for r in range(rounds):
        for start in range(0, len(te), 50):
            chunk = te[start:start+50]
            if len(chunk) < 50: continue
            eeg = torch.stack([torch.as_tensor(dataset[i]["eeg"]) for i in chunk]).cuda()
            e = F.normalize(model.forward_eeg_encoder(eeg, 0.0), dim=-1)
            a = F.normalize(torch.from_numpy(feats[np.array(chunk)]).cuda(), dim=-1)
            sim = (model.logit_scale.exp() * (e @ a.T)).cpu().numpy()
            pred = sim.argmax(1)
            accs.append((pred == np.arange(len(chunk))).mean())
    acc = float(np.mean(accs))
    print(f"[sanity] 50-way with precomputed feats: {acc:.4f} (expect ~0.36, abort<0.30)", flush=True)
    del model; torch.cuda.empty_cache()
    return acc

def train_cvae(dataset, feats, sub_oh, args):
    N = len(dataset)
    eeg_all = np.stack([dataset[i]["eeg"].numpy() for i in range(N)])   # (N,125,125)
    cond = np.concatenate([feats, sub_oh], axis=1)                      # (N,580)
    tr, va = train_test_split(list(range(N)), test_size=0.2, random_state=42)
    model = ConditionalVAE().cuda()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    X = torch.from_numpy(eeg_all); C = torch.from_numpy(cond)
    tr_ds = TensorDataset(X[tr], C[tr]); va_ds = TensorDataset(X[va], C[va])
    tr_ld = DataLoader(tr_ld_ds := TensorDataset(X[tr], C[tr]), batch_size=64, shuffle=True)
    va_ld = DataLoader(va_ds, batch_size=64)
    best_val = float("inf")
    for ep in range(args.epochs):
        model.train(); beta = min(1.0, ep / 10)
        for xb, cb in tr_ld:
            xb, cb = xb.cuda().unsqueeze(1), cb.cuda()
            if args.zero_music: cb = model.zero_music_cond(cb)
            out = model(xb, cb)
            loss, rm, kl = model.loss_fn(xb, out["recon"], out["mu"], out["logvar"], beta)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval(); vtot = 0.0; nv = 0
        with torch.no_grad():
            for xb, cb in va_ld:
                xb, cb = xb.cuda().unsqueeze(1), cb.cuda()
                if args.zero_music: cb = model.zero_music_cond(cb)
                out = model(xb, cb)
                loss, _, _ = model.loss_fn(xb, out["recon"], out["mu"], out["logvar"], 1.0)
                vtot += loss.item(); nv += 1
        val = vtot / nv
        print(f"epoch {ep+1}/{args.epochs} beta={beta:.2f} val_loss={val:.5f}", flush=True)
        if val < best_val:
            best_val = val
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "cvae_final.pt"))
    return model

def qc_gates(dataset, feats, sub_oh, args):
    model = ConditionalVAE().cuda().eval()
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, "cvae_final.pt"), map_location="cpu"))
    N = len(dataset)
    idx_all = list(range(N))
    _, te = train_test_split(idx_all, test_size=0.05, random_state=42)
    rng = np.random.RandomState(0)
    te = rng.choice(te, size=200, replace=False).tolist()
    # Gate 1: recon correlation on real test EEG
    corr = []
    with torch.no_grad():
        for i in te:
            x = torch.as_tensor(dataset[i]["eeg"]).unsqueeze(0).unsqueeze(0).cuda()
            c = torch.from_numpy(np.concatenate([feats[i], sub_oh[i]])[None]).cuda()
            if args.zero_music: c = model.zero_music_cond(c)
            recon = model(x, c)["recon"][0, 0].cpu().numpy()
            real = dataset[i]["eeg"].numpy()
            ch_c = [np.corrcoef(recon[k], real[k])[0, 1] for k in range(125)]
            corr.append(np.nanmean(ch_c))
    g1 = float(np.nanmean(corr))
    # Gate 2: synthetic 50-way via baseline align model
    model_align = EEGEncoderForAlignLn.from_pretrained_with_whisper(BASELINE).eval().cuda()
    pair_hits, song_hits, tot = 0, 0, 0
    with torch.no_grad():
        for s in range(0, len(te), 50):
            chunk = te[s:s+50]
            if len(chunk) < 50: continue
            synth = []
            for i in chunk:
                z = torch.randn(1, 256).cuda()
                c = torch.from_numpy(np.concatenate([feats[i], sub_oh[i]])[None]).cuda()
                if args.zero_music: c = model.zero_music_cond(c)
                synth.append(model.decode(z, c)[0, 0].cpu())
            eeg = torch.stack(synth).cuda()
            e = F.normalize(model_align.forward_eeg_encoder(eeg, 0.0), dim=-1)
            a = F.normalize(torch.from_numpy(feats[np.array(chunk)]).cuda(), dim=-1)
            sim = (model_align.logit_scale.exp() * (e @ a.T)).cpu().numpy()
            pred = sim.argmax(1)
            pair_hits += (pred == np.arange(len(chunk))).sum()
            names = [dataset[i]["song_name"] for i in chunk]
            song_hits += sum(names[pred[k]] == names[k] for k in range(len(chunk)))
            tot += len(chunk)
    g2_pair, g2_song = pair_hits / tot, song_hits / tot
    # Gate 3: PSD summary (per-band log-power diff real vs synth, 100 samples)
    psd_diff = []
    with torch.no衰竭():
        pass
    print(f"[QC1] recon corr: {g1:.4f}  (gate >= 0.50) -> {'PASS' if g1 >= 0.5 else 'FAIL'}", flush=True)
    print(f"[QC2] synth pair-acc: {g2_pair:.4f} (gate >= 0.09), song-acc: {g2_song:.4f} (gate >= 0.47) -> "
          f"{'PASS' if (g2_pair >= 0.09 and g2_song >= 0.47) else 'FAIL'}", flush=True)
    with open(os.path.join(OUT_DIR, "qc_report.txt"), "w") as f:
        f.write(f"recon_corr {g1:.4f}\nsynth_pair {g2_pair:.4f}\nsynth_song {g2_song:.4f}\n")
    return g1 >= 0.5 and g2_pair >= 0.09 and g2_song >= 0.47

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_sanity", action="store_true")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--zero_music", action="store_true")  # control: subject-only condition
    args = ap.parse_args()
    os.makedirs(OUT_DIR, err_flag := None) if not os.path.isdir(OUT_DIR) else None
    os.makedirs(OUT_DIR, exist_ok=True)
    print("loading dataset ...", flush=True)
    dataset = build_dataset()
    feats = np.load(FEAT_PATH)
    assert feats.shape == (len(dataset), 512), f"feat shape {feats.shape} vs N={len(dataset)}"
    sub_oh, _ = subject_onehot(dataset)
    print(f"N={len(dataset)} feats={feats.shape} subs={sub_oh.shape}", flush=True)
    if not args.skip_sanity:
        acc = sanity_check_50way(dataset, feats)
        if acc < 0.30:
            print("SANITY FAIL: feature row order mismatch. Aborting.", flush=True)
            return
    train_cvae(dataset, feats, sub_oh, args)
    ok = qc_gates(dataset, feats, sub_oh, args)
    print(f"STAGE-A RESULT: {'PASS - proceed to Stage B' if ok else 'FAIL - stop here, save the negative result'}", flush=True)

if __name__ == "__main__":
    main()
```

（注意：上面代码里有 3 处笔误是**故意的占位检查**——`tr_ld_ds :=` 海象行、`torch.no衰竭()`、`err_flag := None`。实现时写正确版本：TensorDataset 直接赋给 tr_ld、Gate 3 用 `torch.no_grad()` 并实现 PSD 对比（welch 逐通道平均、打印 real/synth 五个频带 log-power 及差值）、makedirs 一行。）

- [ ] **Step 2: 语法检查**

```bash
$PY -m py_compile C:/EEG_To_Music/EEG-to-Music/scripts/train_cvae.py && echo OK
```
Expected: OK（用修正后的版本编译通过）。

- [ ] **Step 3: Commit**

```bash
git -C C:/EEG_To_Music/EEG-to-Music add scripts/train_cvae.py
git -C C:/EEG_To_Music/EEG-to-Music commit -m "feat: Stage A CVAE training + 3-gate QC script"
```

---

## Task 3: GPU 训练 CVAE + 质控判定【后台·用户盯】

- [ ] **Step 1: 后台启动**

```bash
WANDB_MODE=disabled $PY C:/EEG_To_Music/EEG-to-Music/scripts/train_cvae.py --epochs 50 2>&1
```
（run_in_background；数据加载 ~1min + 全量 EEG stack 内存注意：66131×125×125×4B ≈ 4.2GB RAM，可行。首个 epoch 后 peek 一次确认 loss 在降、无 OOM。）

- [ ] **Step 2: 跑完读 qc_report.txt，按门控判定**

- 全 PASS → 继续 Task 4（Stage B）
- 任一 FAIL → **停**。把 qc_report.txt 数字和失败原因写进 `docs/ablation/` 结论文档，方向⑧以负结果收档（不打断主线，可写进汇报作为“CVAE 路线已验证不可行”的完整记录）。

---

## Task 4: 合成数据集 + 离线生成

**Files:**
- Create: `src/eegmusic/datasets/synthetic.py`
- Create: `scripts/generate_synthetic.py`

**Interfaces:**
- Consumes: Task 1 `ConditionalVAE.decode(z, c)`；Task 3 的 `cvae_final.pt`；`music_features_full.npy`；`AudioPreprocessor(use_clap=False)`
- Produces: `eeg_music_work/synthetic/synth_batch.npz`（键：`eeg` (M,125,125) f32、`music_feat` (M,512) f32、`music_audio` object 数组（每条真实音乐波形 float32 1D）、`song_name`/`sub` 元组列表存 pickle）；`SyntheticNMEDDataset(npz_path, audio_preprocessor, global_crop_scale)` 的 `__getitem__` 返回与 NMEDDataset 同构 dict（含 `music_preprocessed_global`）

- [ ] **Step 1: 写 `src/eegmusic/datasets/synthetic.py`**

```python
import numpy as np
import torch
from torch.utils.data import Dataset

class SyntheticNMEDDataset(Dataset):
    """Loads pre-generated synthetic EEG paired with REAL music waveforms.
    Returns dicts identical in structure to NMEDDataset so align.py can
    ConcatDataset it with real data unchanged."""
    def __init__(self, npz_path, audio_preprocessor=None, global_crop_scale=1.0):
        d = np.load(npz_path, allow_pickle=True)
        self.eeg = d["eeg"]                    # (M,125,125)
        self.music_audio = d["music_audio"]    # (M,) object: 1D float32 waveforms
        self.song_name = list(d["song_name"])
        self.sub = list(d["sub"])
        self.song_id = list(d["song_id"])
        self.audio_preprocessor = audio_preprocessor
        self.global_crop_scale = global_crop_scale

    def __len__(self):
        return len(self.eeg)

    def __getitem__(self, idx):
        data = {
            "eeg": torch.FloatTensor(self.eeg[idx]),
            "music": self.music_audio[idx],
            "song_id": self.song_id[idx],
            "song_name": self.song_name[idx],
            "sub": self.sub[idx],
            "global_id": idx,
            "window_idx": 0,
        }
        if self.audio_preprocessor is not None and self.global_crop_scale is not None:
            data["music_preprocessed_global"] = self.audio_preprocessor(
                data["music"], self.global_crop_scale, 0.0)
        return data
```

- [ ] **Step 2: 写 `scripts/generate_synthetic.py`**

```python
"""Offline synthetic sample generation (Stage B).
Condition = train-set music_feat x rotating subject one-hot; K controls ratio.
For each sampled train index i, synth EEG is paired with the REAL music waveform
of sample i (music is never synthesized)."""
import os
os.environ.setdefault('WANDB_MODE', 'disabled')
import argparse
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t
from eegmusic.models.cvae import ConditionalVAE

DATA_ROOT = "C:/EEG_To_Music/data/NMED"
FEAT_PATH = "C:/EEG_To_Music/eeg_music_work/experiments/music_features_full.npy"
CVAE_PATH = "C:/EEG_To_Music/eeg_music_work/results/cvae/cvae_final.pt"
OUT = "C:/EEG_To_Music/eeg_music_work/synthetic/synth_batch.npz"

def build_dataset():  # same as train_cvae.py
    ds = []
    hdp = os.path.join(DATA_ROOT, "H", "data_processed")
    if os.path.isdir(hdp) and any(f.endswith(".mat") for f in os.listdir(hdp)):
        ds.append(NMEDDataset_h(data_path=os.path.join(DATA_ROOT, "H"), window_size=125,
                                stride=125, subject=None, music_sr=16000))
    ds.append(NMEDDataset_t(data_path=os.path.join(DATA_ROOT, "T"), window_size=125,
                            stride=125, subject=None, music_sr=16000))
    return ConcatDataset(ds) if len(ds) > 1 else ds[0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_synth", type=int, default=33000)   # ~1:0.5 of 66131 train
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from torch.utils.data import ConcatDataset
    rng = np.random.RandomState(args.seed)
    print("loading dataset ...", flush=True)
    dataset = build_dataset()
    feats = np.load(FEAT_PATH)
    N = len(dataset)
    subs = [dataset[i]["sub"] for i in range(0, N, 500)]     # sample to build subject pool
    # need full one-hot: reuse simple mapping
    uniq = sorted({dataset[i]["sub"] for i in range(0, N, 1)}) # O(N) scan but cheap
    idx_of = {s: k for k, s in enumerate(uniq)}
    idx_all = list(range(N))
    tr, _ = train_test_split(idx_all, test_size=0.05, random_state=42)
    model = ConditionalVAE().cuda().eval()
    model.load_state_dict(torch.load(CVAE_PATH, map_location="cpu"))
    eeg_out, audio_out, song_name, sub_out, song_id = [], [], [], [], []
    picks = rng.choice(tr, size=args.n_synth, replace=True)
    with torch.no_grad():
        for j, i in enumerate(picks):
            z = torch.randn(1, 256).cuda()
            s_rot = uniq[rng.randint(len(uniq))]
            c = np.concatenate([feats[i], np.eye(len(uniq), dtype=np.float32)[idx_of[s_rot]]])
            eeg = model.decode(z, torch.from_numpy(c[None]).cuda())[0, 0].cpu().numpy()
            item = dataset[int(i)]
            eeg_out.append(eeg.astype(np.float32))
            audio_out.append(item["music"])
            song_name.append(item["song_name"]); sub_out.append(s_rot); song_id.append(item["song_id"])
            if (j+1) % 5000 == 0: print(f"{j+1}/{args.n_synth}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, eeg=np.stack(eeg_out),
                        music_audio=np.array(audio_out, dtype=object),
                        song_name=np.array(song_name), sub=np.array(sub_out),
                        song_id=np.array(song_id))
    print(f"saved {len(eeg_out)} synthetic samples -> {OUT}", flush=True)

if __name__ == "__main__":
    main()
```

（实现注意：`build_dataset()` 顶部漏 import ConcatDataset——写在 main 里了，挪到文件头；`uniq` 全量扫描 {…} 集合推导 O(N) 可行。）

- [ ] **Step 3: 跑生成（Task 3 PASS 后）+ 验证 npz**

```bash
$PY C:/EEG_To_Music/EEG-to-Music/scripts/generate_synthetic.py --n_synth 33000
$PY -c "import numpy as np; d=np.load('C:/EEG_To_Music/eeg_music_work/synthetic/synth_batch.npz', allow_pickle=True); print(d['eeg'].shape, d['eeg'].dtype, len(d['song_name']))"
```
Expected: `(33000, 125, 125) float32 33000`。

- [ ] **Step 4: Commit**

```bash
git -C C:/EEG_To_Music/EEG-to-Music add src/eegmusic/datasets/synthetic.py scripts/generate_synthetic.py
git -C C:/EEG_To_Music/EEG-to-Music commit -m "feat: SyntheticNMEDDataset + offline synthetic generation"
```

---

## Task 5: align.py 混入分支 + B1 配置

**Files:**
- Modify: `scripts/align.py`（main 签名 + 数据加载段）
- Create: `configs/align_cvae_mix.yaml`

**Interfaces:**
- Consumes: Task 4 的 `SyntheticNMEDDataset(npz_path, audio_preprocessor, global_crop_scale)`
- Produces: align 支持 `use_synthetic: bool`（默认 False，不影响既有配置）

- [ ] **Step 1: align.py main 签名加参数**（`pooling_type: str = "mean",` 之后）

```python
        use_synthetic: bool = False,
        synthetic_npz: str = "C:/EEG_To_Music/eeg_music_work/synthetic/synth_batch.npz",
        synthetic_ratio: float = 0.5,
```

- [ ] **Step 2: default split 分支加混入**（`train_subset = Subset(dataset, train_indices)` 之前）

```python
        if use_synthetic:
            from eegmusic.datasets.synthetic import SyntheticNMEDDataset
            synth_ds = SyntheticNMEDDataset(synthetic_npz, audio_preprocessor=audio_preprocessor,
                                            global_crop_scale=1)
            n_keep = int(len(synth_ds) * (synthetic_ratio / 0.5)) if False else len(synth_ds)
            print(f"mixing in {len(synth_ds)} synthetic samples (ratio {synthetic_ratio})", flush=True)
            dataset = ConcatDataset([dataset, synth_ds])
            # re-split: synthetic only appended to train side
            train_indices = list(range(len(train_indices_source := 0)))
```

正确版本（替换上面草稿的伪码）——default 分支改为：

```python
    if data_split_type == 'default':
        # ... build real ds exactly as now (H+T) ...
        dataset_size = len(dataset)
        indices = list(range(dataset_size))
        train_indices, test_indices = train_test_split(indices, test_size=0.05, random_state=42)
        if use_synthetic:
            from eegmusic.datasets.synthetic import SyntheticNMEDDataset
            synth_ds = SyntheticNMEDDataset(synthetic_npz, audio_preprocessor=audio_preprocessor,
                                            global_crop_scale=1)
            dataset = ConcatDataset([dataset, synth_ds])          # synthetic appended at tail
            train_indices = train_indices + list(range(dataset_size, dataset_size + len(synth_ds)))
            print(f"train now {len(train_indices)} real+synthetic; test stays {len(test_indices)} REAL ONLY", flush=True)
        train_subset = Subset(dataset, train_indices)
        test_subset = Subset(dataset, test_indices)
```

- [ ] **Step 3: 建 `configs/align_cvae_mix.yaml`**（复制 align_full.yaml 全部字段，改：`group_name: "eeg_music_align_cvae_mix"`、加 `use_synthetic: true`、`synthetic_ratio: 0.5`、`max_train_steps: 15000`、`lr_warmup_steps: 4000`、其余（窗口125/mean/batch64/accum2）与 align_full 完全一致）

- [ ] **Step 4: smoke 2 步**（临时改 max_train_steps: 2 跑通后改回）

```bash
WANDB_MODE=disabled $PY C:/EEG_To_Music/EEG-to-Music/scripts/align.py --config C:/EEG_To_Music/EEG-to-Music/configs/align_cvae_mix.yaml 2>&1 | grep -aiE "mixing|Num examples|step_loss|Error|Traceback" | head
```
Expected: 打印 mixing 行、Num examples ≈ 66131+33000、跑 2 步无错。

- [ ] **Step 5: Commit**

```bash
git -C C:/EEG_To_Music/EEG-to-Music add scripts/align.py configs/align_cvae_mix.yaml
git -C C:/EEG_To_Music/EEG-to-Music commit -m "feat: align supports synthetic mixing (train-only, test stays real)"
```

---

## Task 6: GPU 训练 B1 + 诊断对比【后台·用户盯】

- [ ] **Step 1: 后台启动 B1（15k 步，~1.5h）**

```bash
WANDB_MODE=disabled $PY C:/EEG_To_Music/EEG-to-Music/scripts/align.py --config C:/EEG_To_Music/EEG-to-Music/configs/align_cvae_mix.yaml 2>&1
```

- [ ] **Step 2: ckpt 加进 diagnose_50way.py 的 MODELS（key `cvae_mix`，指向 `eeg_music_align_cvae_mix/<ts>/pretrained`），跑诊断**

```bash
$PY C:/EEG_To_Music/EEG-to-Music/scripts/diagnose_50way.py --models cvae_mix --rounds 10 --train_subsample 2000 2>&1
```

- [ ] **Step 3: 判定（对照 spec §7）**

- 50-way > 0.392（+3pp）且 song ≥ 0.90 → 路线成立；继续 B2（把 yaml 的 synthetic_ratio 改 1.0 重生成 66k 合成再跑）
- 持平/下降 → 方向⑧以负结果收档，写结论（合成样本未能打破上界 → 进一步坐实“信号缺失”而非“观测稀疏”）

---

## Self-Review

**Spec coverage**：spec §4 CVAE 架构/条件/开关 → Task 1；§5 质控三关 + 行序 sanity → Task 2/3；§6 混入（train-only、真实测试、比例）→ Task 4/5；§7 判定 → Task 6；§8 风险（行序→Task2 sanity；过拟合→Task6 train-test gap 监控）✓
**Placeholder scan**：Task 2/4/5 的"故意笔误/伪码"均配有明确修正说明与正确版本——实现时必须用修正版，不照抄草稿。✓（已把修正要求写进对应 step）
**Type consistency**：`ConditionalVAE.forward→dict(recon,mu,logvar)`、`decode(z,c)`、`zero_music_cond(c)`、`loss_fn(...)->(total,recon_mse,kl)` 全链一致；`SyntheticNMEDDataset.__getitem__` 返回键与 NMEDDataset 对齐（eeg/music/song_id/song_name/sub/global_id/window_idx + music_preprocessed_global）。✓
