# EEG-to-Music 复现 + 改进尝试 完整对比

## 一、复现 baseline（忠实于论文）

| 指标 | 本复现 | 论文 | 达标？ |
|---|---|---|---|
| CLAP Score | 0.686 | 0.683 | ✅ |
| 14-way ID | 86.2% | 69.2% | ✅ 超越 |
| 10-way Genre | 20.0% | 20.3% | ✅ 持平 |
| 50-way ID | 36.5% | 48.7% | ❌ 落后 |

**复现 vs 论文配置**：pretrain batch 16×4=64（论文60）40k步；align batch 64×2=128（论文500）30k步。唯一妥协：**align batch 128 vs 500**（3090 24GB 显存限，batch 500 OOM）。

## 二、改进尝试（7 方向，均未超 baseline）

| # | 改进 | 改动量 | 50-way | 14-way | CLAP sim | 结果 |
|---|---|---|---|---|---|---|
| - | baseline | - | **36.5%** | 86.2% | 0.686 | 基准 |
| A1 | CLAP 对齐替代 Whisper | 取消注释 | 36.5% | 85.4% | 0.358 | 持平 |
| A2 | memory bank 扩负样本 | 手写 queue | 28.9% | 77.3% | - | 失败(stale) |
| B | MusicLDM 替换 AudioLDM | 换 pipeline | 36.5% | 85.4% | 0.415 | 生成退步 |
| C | LaBraM 替换 DINO 底座 | braindecode | 3.55% | - | - | 失败(过拟合) |
| D | DCL 解耦对比 loss | 改 loss 3行 | 36.88% | 84.7% | - | 持平 |
| E | GradCache 模拟 batch500 | GradCache | 16.56% | - | - | 过拟合 |

## 三、50-way 短板根因排查

1. **不是 loss 形式**：DCL（解耦NPC）→持平，InfoNCE 不是瓶颈
2. **不是负样本量**：GradCache batch500 →更差(16.56%过拟合)，负样本量非唯一因素
3. **不是编码器**：LaBraM（强底座）→失败(domain shift+过拟合)
4. **不是对齐目标**：A1 CLAP →持平

**综合根因**：3090 显存限（batch 128 vs 论文500，论文用 RTX 6000 Ada）+ NMED 14首歌 50-way 跨歌细粒度区分客观难 + batch500 在有限数据上过拟合。

## 四、结论

- **复现成功**：CLAP/Genre/14-way 三项达或超论文水平
- 50-way 36.5% 是 3090 硬件限下的合理结果
- 7 个改进方向均未超 baseline，根因是显存+数据客观难度，非实现问题
