# EEG-to-Music 改进设计：CLAP 统一对齐 + Memory-bank + MusicLDM

> 状态：设计稿（待导师/作者 review）
> 日期：2026-07-26
> 基线：已完成的 jqin4749/EEG-to-Music 复现（DINO 预训练 → CLIP 对齐 Whisper → ridge → AudioLDM）

---

## 1. 背景与动机

### 1.1 复现现状
已完成论文 *Channel-Oriented Design for EEG-to-Music Reconstruction* 的全流程复现，4 项核心指标：

| 指标 | 本复现 | 论文 | 随机基线 |
|---|---|---|---|
| CLAP Score | 0.684 | 0.683 | ~0 |
| 50-way ID | 36.5% | 48.7% | 2% |
| 14-way ID | 86.2% | 69.2% | 7.1% |
| 10-way Genre | 17.5% | 20.3% | 10% |

CLAP 持平、14-way 反超，但 **50-way ID 落后 12 个百分点**，**生成音频听感偏糊/近噪声**。

### 1.2 根因（源码确认）
1. **负样本不足**：`eeg_encoder.py:183` 的 `loss_fn` 是标准双向 InfoNCE，相似度矩阵 `[B, B]`，负样本仅 batch 内有效 128 个（受 24GB 显存所限，论文为 500）。对比学习中负样本数直接决定 N-way 区分力。
2. **空间不一致**：align 阶段 EEG 对齐到 **Whisper** 空间（`eeg_encoder.py:115`）；generate 阶段 ridge 把 EEG 特征映射到 **AudioLDM 内置 CLAP** 空间（`generate_eeg_features.py:54`）。两个不同空间，ridge 需学跨空间映射，有损。

### 1.3 导师指引
导师建议研读 *Concept2Brain*（Nature Communications 2026）并结合到 EEG2Music。其核心论点：**大脑编码的是"概念"（类别/语义/关系）而非底层波形**，故用 CLIP 式语义空间作外部刺激与脑活动之间的桥梁效果更好。这与本任务"脑电抓的是音乐风格/情绪等语义"高度吻合。

---

## 2. 目标与非目标

### 目标
- G1. 追平或超过论文 50-way ID（48.7%）。
- G2. 改善生成音频听感（更连贯、更"像音乐"）。
- G3. 产出一个可写进周报/毕设的方法创新点，并给出**每项改动贡献多少**的消融对比。

### 非目标（本期不做）
- N1. 想象旋律（imagery）重建——属不同数据范式，NMED-T/H 全为 perceived 数据，缺 imagery 数据，暂搁置。
- N2. LaBraM 脑电基础模型底座（方案 C）——上限最高但工程重，留待本期见效后评估。
- N3. 重写 DINO 预训练——复用现有预训练权重，只重训 align 阶段及之后。

---

## 3. 核心设计

### 3.1 统一 CLAP 语义空间（A1 与 B 的协同）
`laion/clap-htsat-unfused` 同时是三件事的同一把尺子：
- `CLAPEncoder` 的对齐目标（A1，`whisper.py:57`）
- MusicLDM 的条件编码器（B）
- CLAP score 评估模型

完成 A1+B 后，整条链第一次统一到同一语义空间：
```
EEG →(align 到 CLAP)→ CLAP embedding →(ridge，近似恒等)→ MusicLDM → wav
```
ridge 从"跨空间硬映射"退化为"同空间微调"，损失下降；且训练目标与评估指标对齐。这是本期最值钱的改进，且代码本就为此留了接口（`align.py:176` 的 `use_clap` 分支、`eeg_encoder.py:116/131` 注释行）。

### 3.2 Memory-bank 负样本扩展（A2）
在 `loss_fn` 中维护一个长度 Q 的队列，存最近若干 batch 的（归一化）音频特征作额外负样本。相似度矩阵从 `[B, B]` 扩为 `[B, B+Q]`，等效 batch 数千，**不增加显存峰值**（队列是 buffer，不参与反向）。来源思想：MoCo / CLIP-with-queue / NICE-EEG（ICLR 2024）。warmup 若干步后再启用，避免空队列扰动。

### 3.3 与 Concept2Brain 的对应
- 概念空间桥梁 → A1 用 CLAP 语义空间替代 Whisper 声学空间。
- 统一神经表征 → A1+B 把 align/generate/eval 三处统一到同一 CLAP 空间。
- （方向性）Concept2Brain 的 encoding（刺激→脑）方向作为后续可选的正则，本期不实现。

---

## 4. 精确改动清单

### A1. 对齐目标 Whisper → CLAP
| 位置 | 改动 |
|---|---|
| `eeg_encoder.py:115` (`EEGEncoderForAlign.__init__`) | `self.whisper` 改为按 `config.use_clap_align` 选择 `CLAPEncoder` 或 `WhisperEncoder` |
| `eeg_encoder.py:130` (`from_pretrained`) | 同上 |
| `whisper.py:58` | 删除 `self.model = torch.compile(self.model)`（Windows 兼容） |
| `EEGEncoderConfig` | 新增字段 `use_clap_align: bool = False` |
| `configs/align_clap.yaml` | 基于 `align_full.yaml`，设 `use_clap_align: true`、`group_name: eeg_music_align_clap` |
| `align.py:176-180` | 无需改——`use_clap` 由 `isinstance(eeg_encoder.whisper, CLAPEncoder)` 自动判定，采样率/预处理自动切 48kHz |

维度兼容：CLAP `projection_dim=512`，`aligned_space_proj: Linear(512 → aligned_space_dim)`，EEG 侧同样投影到 `aligned_space_dim`，二者一致。

### A2. Memory-bank 扩负样本
| 位置 | 改动 |
|---|---|
| `EEGEncoderForAlign.__init__` | `self.register_buffer("audio_queue", torch.zeros(Q, aligned_space_dim))`；`self.queue_ptr=0` |
| `eeg_encoder.py:183` `loss_fn` | 归一化后，若启用且过 warmup：`keys = cat([audio_features, audio_queue])`；`logits = logit_scale * eeg @ keys.T`（形状 `[B, B+Q]`）；标签 `arange(B)`（正样本在对角）；cross_entropy 双向后入队当前 batch 的 audio_features、出队旧值 |
| config | `use_memory_bank: true`、`queue_size: 4096`、`queue_warmup_steps: 500` |

入队的是 **归一化后、detach** 的音频特征（CLAP/Whisper 均冻结，本就 no_grad）。

### B. MusicLDM 替换 AudioLDM
| 位置 | 改动 |
|---|---|
| `recon_music.py:63` | `AudioLDMPipeline.from_pretrained("cvssp/audioldm-m-full")` → `MusicLDMPipeline.from_pretrained("cvssp/musicldm")`（已 `from diffusers import MusicLDMPipeline`） |
| `generate_eeg_features.py:53-54` | ridge 目标改用 MusicLDM 的 CLAP 音频编码器提取（= `laion/clap-htsat-unfused`，与 A1 同空间） |
| 生成调用 | `pipeline(prompt_embeds=prompt_emb, num_inference_steps=100, audio_length_in_s=...)` 接口一致 |

权重 `cvssp/musicldm` 需 `huggingface-cli download` 预下载（offline 模式）。

---

## 5. 实验矩阵（4 配置完整对比）

同一数据（NMED-T+H）、同一切分（`default`，与现有一致）、同一评估脚本。

| 配置 | align 目标 | memory bank | 生成器 | 隔离的问题 |
|---|---|---|---|---|
| **baseline** | Whisper | 否 | AudioLDM | 复测现有结果（ sanity check ） |
| **+A1** | CLAP | 否 | AudioLDM | CLAP 对齐单独贡献 |
| **+A1+A2** | CLAP | 是 | AudioLDM | memory bank 对 50-way 的贡献 |
| **+A1+A2+B** | CLAP | 是 | MusicLDM | 生成端同空间耦合（听感） |

每配置记录：CLAP / 50-way / 14-way / Genre + 抽样 10 段 wav 做 A/B 听感盲评。

---

## 6. 评估方法
- 4 项指标沿用原作者 `eval_embspace.py`（CLAP/ID）与 `eval_results.py`（Genre），保证可比。
- 50-way / 14-way 增补 `subject` 与 `song_inter` 两种切分复测，排除切分方式差异干扰。
- 听感：每配置抽 10 段，与原曲、baseline 并排，主观评分（清晰度/节奏/相似度，1-5 分）。

---

## 7. 时间表（约 8 个工作日）

| 天 | 任务 |
|---|---|
| D1 | A1 改动 + 冒烟（验证 CLAP 对齐跑通、compile 去掉后无报错） |
| D2-3 | A1 完整训练（30k 步，复用 DINO 预训练权重）+ 评估 |
| D4 | A2 改动 + 冒烟（验证 queue 逻辑、warmup） |
| D5-6 | A2 训练 + 评估（重点看 50-way） |
| D7 | B 改动 + 生成 + 听感对比 |
| D8 | 汇总对比表 + 更新周报 |

buffer 留给调试（Windows 显存/依赖问题）。

---

## 8. 风险与预案
| 风险 | 预案 |
|---|---|
| CLAP `torch.compile` Windows 报错 | 去掉 compile（A1 已列入） |
| CLAP 48kHz 比 Whisper 16kHz 吃显存 | 监控；必要时 batch 64→32 + accum 4 |
| memory bank 空队列/早期不稳 | warmup 500 步后启用；队列满前不参与 loss |
| MusicLDM 权重下载失败（offline） | 提前 `huggingface-cli download cvssp/musicldm` |
| ridge 目标与 align 目标维度/空间不一致 | 两者同为 `laion/clap-htsat-unfused`，维度一致；仍加 sanity 断言 |

---

## 9. 文献支撑
- Concept2Brain（Nature Comm 2026）——概念空间桥梁、统一神经表征。
- LaBraM（NeurIPS 2024, arXiv 2405.18765）——脑电基础模型，channel-patch 适配，方案 C 备选。
- MoCo（He et al. CVPR 2020）/ NICE-EEG（ICLR 2024）——memory-bank/queue 对比学习。
- CLAP（LAION）/ MERT（ICLR 2024）——音乐语义表征；CLAP 在细粒度语义一致性上优于 MERT。
- Postolache et al.（arXiv 2405.09062）——EEG→音乐潜扩散，直接竞品/对比。
- MusicLDM（CVPR 2024）——基于 CLAP 的音乐潜扩散生成。

---

## 10. 成功判据
- 至少一项：50-way ID ≥ 论文 48.7%，或较 baseline 50-way 提升 ≥ 5 个百分点。
- 听感主观评分：+A1+A2+B 较 baseline 平均提升 ≥ 1 分（5 分制）。
- 产出消融对比表，能说清 A1/A2/B 各自贡献。
