# 方向② 分层定位瓶颈实验设计（Pooling & Window Ablation）

> **状态**：设计已批准（2026-08-08），待转实施计划。
> **目标层级**：先弄清原因（定位瓶颈），再谈提升指标。非刷分。

## 1. 背景与动机

### 1.1 根因诊断结果（实测，scripts/diagnose_50way.py）
- baseline：pair-acc（50-way）= 0.362，song-acc（歌级）= 0.945，gap = 0.584，top-5 = 0.913，sim-gap = −0.371（63.6% 样本正确配对弱于同歌片段）。
- 含义：跨歌区分已解决（95%），瓶颈在"同首歌内片段级时间配对"。

### 1.2 gradcache 铁证（排除"加大负样本"方向）
- gradcache（模拟 batch 500）：test pair-acc = 0.163，train pair-acc = 0.990，train−test gap = 0.827；test song-acc 崩至 0.549，sim-gap = −4.88。
- 结论：加大负样本诱导模型过拟合到训练集实例伪信号，连歌级泛化都带崩。**"加大 batch/负样本"方向本身错误**，memory bank + gradcache 的失败由此统一解释。

### 1.3 代码核查 → 时间分辨率假设
- align_full 训练配置：`eeg_window_size=125`（1 秒），config `patch_size=50`。
- 时间 token 数 = ⌊(125−50)/50⌋+1 = **2 个**。
- 推论：片段级时间信息在 patch 切分阶段（输入端）就已几乎丢失，不是 `mean` pooling 抹平的。`forward_eeg_encoder`（eeg_encoder.py:170）用 `mean(所有token)`，而预训练（:104）用 cls_token——这一不一致是次要疑点。

### 1.4 核心假设
瓶颈是**时间分辨率不足**（1 秒窗口 × patch 50 = 2 token），而非 pooling 策略。本实验用控制变量消融在二者之间定位。

## 2. 目标与非目标

**目标**
- 系统定位瓶颈：确定其落在 pooling 还是窗口长度（时间分辨率）。
- 产出可回导师的"基于证据的根因结论 + 改进方向"。

**非目标（YAGNI）**
- 不以刷高 50-way 数字为首要目标。
- 不重训 pretrain（层3 patch_size 暂不做）。
- 不做与瓶颈定位无关的改动。

## 3. 实验矩阵

### 层 1 — pooling 消融（排除/确认 pooling 是瓶颈）
| 点 | 聚合方式 | 实现 |
|---|---|---|
| L1a | cls_token `x[:,0,:]` | `forward_eeg_encoder` 改聚合；cls 权重 pretrain 已学，加载即用，零额外参数 |
| L1b | attention pooling（视 L1a 结果决定是否做） | 加一层可学注意力聚合 |

控制变量：窗口 125 / patch 50 / 同 pretrain 底座 / 同训练超参，**只改聚合方式**。

### 层 2 — 窗口长度消融（确认时间分辨率是瓶颈）
| 点 | 窗口 | 时间 token 数（patch=50） |
|---|---|---|
| L2a | 2 秒（250） | 5 |
| L2b | 4 秒（500） | 10 |

控制变量：同底座 / patch 50 / mean 聚合 / 同超参，**只改窗口**（align 训练 + eval 评估都改）。

### 层 3 — patch_size（暂不纳入）
patch_size 50→更细可提升时间分辨率，但 pos_embed 维度变化需重训 pretrain，成本高。留作层 1/2 确认瓶颈在时间分辨率后的深入方向。

## 4. 控制变量
- **pretrain 底座**：`C:/EEG_To_Music/eeg_music_work/results/eeg_music_pretrain_full/22-07-2026-16-24-20/pretrained`
- **数据 split**：seed 42，test_size 0.05（与 baseline 完全一致）
- **评估**：复用 `scripts/diagnose_50way.py`（输出 pair/song/gap/top-k/sim-gap/train-test gap）
- **超参基线**：与 `configs/align_full.yaml` 对齐（lr 1.2e-4，cosine，warmup 8000，channel_dropout 0.2，crop_scale [0.4,1.0]）

## 5. 训练协议
- **短扫**：每个消融点先跑 15k 步定位趋势（粗估 ≈2h/点）。
- **full 确认**：对最有希望的点跑满 30k 步（与 baseline 同）确认。
- **显存**：窗口增大时按显存降 per-device batch_size，保持 effective batch = 128（per_device × grad_accum）。
- **过拟合监控**：每点都用诊断脚本算 train-test gap（吸取 gradcache 教训）。

## 6. 验证标准与判据
每点测：pair-acc / song-acc / gap(song−pair) / top-5 / sim-gap / train-test gap。

| 层 | 判据 | 结论 |
|---|---|---|
| 层1 | pair-acc 升 >3pp | pooling 是瓶颈之一 |
| 层1 | pair-acc 持平（±2pp） | pooling 不是瓶颈 |
| 层2 | pair-acc 升 >5pp 且 song-acc 保持（≥0.90） | **时间分辨率是瓶颈，根因确认** |
| 层2 | pair-acc 升但 song-acc 跌 | 窗口变大引入过拟合，需谨慎 |
| 全部 | 全持平 | 瓶颈在 patch 或信号上界 → 转层3 或方向③（指标重审） |

## 7. 风险与应对
- **窗口大→显存压力**：降 per-device batch、保持 effective batch=128。
- **窗口大→样本数下降→过拟合**：重点监控 train-test gap；NMED-T 每段 ~278s，2s 窗口仍可切 ~139 段/人，样本量可控（非 LaBraM 式崩溃）。
- **cls_token 冷启动**：无风险，权重在 pretrain 阶段已学，从底座加载即可。
- **eval 窗口与训练窗口必须一致**：层2 的 eval 也要用对应窗口，否则 token 数不匹配。

## 8. 工程改动范围
- `src/eegmusic/models/eeg_encoder.py` `forward_eeg_encoder`：新增 `pooling_type`（mean/cls/attn）开关，默认 mean（保持 baseline 行为）。
- align 配置 yaml（新建 `configs/align_pool_cls.yaml`、`align_win2s.yaml`、`align_win4s.yaml`）：新增 `pooling_type` / 调整 `eeg_window_size`。
- `scripts/align.py`：透传 `pooling_type` 到模型。
- `scripts/diagnose_50way.py`：复用，已支持任意 align ckpt；层2 需按 ckpt config 的窗口加载 eval 数据（脚本已按 config 自适应 music_sr，需扩展自适应 window）。

## 9. 依据
- 诊断脚本输出：`eeg_music_work/results/`（baseline + gradcache 10 轮）
- 代码：`eeg_encoder.py:104`（pretrain 用 cls_token）、`:170`（align 用 mean）
- 配置：`configs/align_full.yaml`（window 125）、`align_full/.../pretrained/config.json`（patch_size 50）
