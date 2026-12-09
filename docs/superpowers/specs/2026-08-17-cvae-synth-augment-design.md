# CVAE 生成增强实验设计（方向⑧：数据侧攻击）

> **状态**：设计已批准（2026-08-17），待转实施计划。
> **定位**：主线 EEG→Music 的第 8 个改进方向；首次攻击"数据侧"（此前 10 次尝试全在"模型侧"且已被消融排除）。
> **来源**：Concept2Brain（Nature Communications 2026）条件生成范式的移植——回应导师"如何结合 Concept2Brain"的原始建议。

## 1. 背景与依据

- 消融定论（2026-08-14）：可调环节（负样本/loss/编码器/对齐/pooling/窗口/patch）全部排除；50-way=0.362 受 1 秒脑电片段级信号结构性上界限制；song-acc=0.945。
- **数据稀疏是独立痛点**：win2s 实验中窗口 1s→2s 时时间信息变多但真实样本 66131→32873 减半，数据变稀的代价反超收益（50-way 反降至 0.266）——从未被正面处理过。
- 本路线：窗口/模型不动（保住 66131 真实样本），只注入合成 (EEG↔音乐) 配对样本。
- **利好**：`eeg_music_work/experiments/music_features_full.npy` 为 (66131, 512) whisper 音乐特征，与训练集一一对应——CVAE 音乐条件输入免提取。

## 2. 核心思想

同一首歌的同一秒，真实数据只有几十个被试的观测；CVAE（条件=音乐特征⊕被试）可造出更多"新观测"扩充训练分布。**音乐波形不合成**（NMED 音乐本体真实存在），只造 EEG；合成样本 = 合成 EEG + 条件对应的真实音乐波形，结构与真实样本完全一致。

## 3. 阶段式门控（已批准的实验范围）

```
Stage A（门控）: 训 CVAE → 质控三关 → 全过才进 B；任一不过即停（省全部后续成本）
Stage B（最小消融）: 1:0.5 混入重训 align → 真实测试集诊断；视结果做 1:1（B2）
Stage C（视 B）: 比例扫描 / 被试插值造新被试 / 扩展 pretrain 阶段
```

## 4. CVAE 设计

- **架构**：借 Concept2Brain 的 ConditionalVAE 改尺寸——输入 1×125×125，Conv2d×3 (32→64→128, stride2) → flatten(32768) ⊕ 条件(580) → fc_mu/fc_logvar → **latent 256** → fc_decode ⊕ 条件 → Deconv×3 → 裁剪回 125×125。单卡（3090），不需原代码的 3 卡逻辑。
- **条件（已批准：直接拼接）**：whisper 512 维 ⊕ 被试 one-hot 68 维（H 48 + T 20）= 580 维。
- **对照开关（内置）**：同代码支持条件中音乐部分置零（只被试条件），用于证明音乐条件的必要性。
- **训练**：batch 64，Adam lr=1e-4（原论文 1e-6 过保守，我们的输入小 6 倍），KL 退火（β 0→1 线性，前 10 epochs），50 epochs，80/20 内部划分（仅用于 CVAE 自身验证）。

## 5. 质控三关（Stage A 判据）

1. **重建保真**：真实测试集 EEG 重建（逐通道时程）相关系数 r ≥ 0.5。
2. **守配对（核心关）**：用**不动的 baseline align 模型**对合成 EEG 做 50-way 检索，看能否找回条件音乐。判据：合成 song-acc ≥ 0.47（真实 0.945 的一半）**且** pair-acc ≥ 0.09（真实 0.362 的 1/4）。低于此 = 合成样本"糊"，混入只会反噬（memory bank 教训）。
3. **分布检查**：合成 EEG 逐通道功率谱 vs 真实（Welch），防"平均脸"式糊样本。

## 6. Stage B 混入设计

- 生成策略：对训练集样本 i，条件 = (music_feat[i], 被试轮换)，K 个合成 EEG/样本，K 控制比例。
- B1 = 真:合 1:0.5（约 +33k 合成）；B2 视 B1 结果做 1:1。
- **红线：测试集永远只用真实 3481 样本**；合成样本绝不进测试。
- align 超参完全同 baseline（唯一变量=训练集组成）；复用 pretrain_full 底座（不重训 pretrain）。

## 7. 验证标准

| 指标 | baseline | 判定 |
|---|---|---|
| 50-way pair-acc | 0.362 | 涨 >3pp → 路线成立（"上界"实为观测稀疏而非信号缺失）|
| song-acc | 0.945 | 不降为底线 |
| train-test gap | 0.060 | 监控合成数据引入的过拟合 |

诊断复用 `scripts/diagnose_50way.py`（加合成质检模式）。

## 8. 已识别风险与应对

| 风险 | 应对 |
|---|---|
| 特征行序错位（npy 与 EEG 加载顺序不对应） | Stage A 第一步 sanity check：npy 特征配真实 EEG 复现 ~0.36 的 50-way，对得上才继续 |
| CVAE"像脑电"不"守配对" | 质控第 2 关拦截；不过关即停 |
| 合成数据引入过拟合 | train-test gap 监控 + 门控式推进 |
| 条件 580 维过大小 CVAE 学不动 | 对照开关可退化为只被试；必要时 Stage C 降维 |

## 9. 文件结构

```
EEG-to-Music/src/eegmusic/models/cvae.py          # ConditionalVAE（改自 Concept2Brain）
EEG-to-Music/scripts/train_cvae.py                # Stage A：特征sanity check + 训练 + 质控三关
EEG-to-Music/src/eegmusic/datasets/synthetic.py   # SyntheticNMEDDataset（合成EEG+真实音乐波形）
EEG-to-Music/scripts/generate_synthetic.py        # 离线批量生成
EEG-to-Music/configs/align_cvae_mix.yaml          # Stage B 配置（混入比例参数）
EEG-to-Music/tests/test_cvae.py                   # 形状/条件开关单测
```

align.py 仅在数据加载处加"拼接合成数据集"分支（`use_synthetic` 配置项）。

## 10. 成本估算

CVAE 训练一晚（输入比原论文小 6 倍）+ 生成分钟级 + align 1h×2 点 ≈ **2–4 天 GPU**（3090）。

## 11. 参考

- Concept2Brain 训练脚本：`C:/EEG_To_Music/Concept2Brain/Concept2Brain_training_script.py`（CVAE 架构来源）
- 消融背景：`docs/ablation/消融实验与瓶颈定位_完整材料.md`
- 前序 spec：`docs/superpowers/specs/2026-08-08-pooling-window-ablation-design.md`
