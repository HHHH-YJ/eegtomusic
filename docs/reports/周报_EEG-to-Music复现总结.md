# 周报：EEG-to-Music 改进尝试

上周完成了论文的复现，4 项指标里 3 项达标或者超过论文，唯独只有 50-way ID 落后：36.5% vs 论文 48.7%。这周尝试通过引用借鉴别的论文中的方法，以此来提升复现结果中的指标，使得复现效果更好。借鉴了 Concept2Brain（Nature Communications 2026）等论文的思路，前后试了 7 个方向。都没能超过 baseline，以下是主要内容的讲解

## 一、猜测原因

50-way ID 落后，我首先怀疑是对齐阶段的 batch size 差距：论文用的是 500，因为gpu跑不了我只用了 128（3090 显存装不下 500）。CLIP 对比学习里 batch 就是负样本数——batch 小意味着模型每步见到的错误答案少，学到的区分力弱。

## 二、尝试了 7 个方向

| 方向 | 通俗解释 | 50-way | 结果 |
|---|---|---|---|
| 换 CLAP 对齐 | 让脑电学"音乐风格"而非"声学细节" | 36.5% | 持平 |
| memory bank | 加记忆库存更多负样本 | 28.9% | 反降 |
| 换 MusicLDM | 音乐专用生成器替代通用版 | 36.5% | 生成退步 |
| 换 LaBraM 底座 | 用预训练的"脑电大脑"替代从零开始学习 | 3.55% | 崩溃 |
| DCL loss | 把对比公式里正负样本"松绑" | 36.88% | 持平 |
| GradCache 模拟 batch 500 | 分小块算、拼成大 batch 效果 | 16.56% | 过拟合 |

每个方向的关键点：

**换 CLAP 对齐**：脑电和音乐对齐时需要一个参照系。原来用 Whisper（语音识别模型，理解声学细节），换成 CLAP（专门做音乐语义的模型，理解风格/情绪）。想法是脑电抓的本来就是音乐概念而非波形细节，CLAP 更贴合。但结果持平——说明两者在这个任务上同水平，换参照系没用。

**memory bank**：对比学习要很多错误答案才能学好区分。batch 128 只有 128 个负样本，我加了个队列存过去几千个。但简化版没加 momentum（一种让旧样本缓慢更新的技巧），队列里的旧样本和当前不匹配，反而误导模型，50-way 从 36.5% 掉到 28.9%。

**换 MusicLDM**：生成端从 AudioLDM 换成 MusicLDM（专门做音乐的扩散模型）。但 ridge 回归的映射空间和生成器的空间不完全匹配，生成质量反而退步。

**换 LaBraM**：LaBraM 是 ICLR 2024 的脑电基础模型，在 2500 小时脑电上预训练。但它要求 15 秒窗口，导致训练样本从 7 万暴跌到 4 千，严重过拟合（训练准确率 100%、测试 3.55%≈随机）。后来发现论文里 LaBraM 用 1 秒窗口加补零能到 0.38，但方向已经试过、且不如原方法。

**DCL loss**：InfoNCE 公式里正样本和负样本在分母里绑在一起。小 batch 下正样本项被放大、压扁梯度（我上网查找了下这种叫做 NPC 效应）。DCL 把正样本从分母删掉、理论上小 batch 更友好。只改了 3 行代码，结果持平——说明 NPC 不是瓶颈。

**GradCache 模拟 batch 500**：唯一真正把 effective batch 提到 500 的方案。GradCache 分小块 forward、缓存中间结果、再拼成大 batch 算 loss，绕过显存限制。训练 loss 降到 0.19（学得很透），但 50-way 反而 16.56%（目前还在查找原因）

## 三、排查结果

逐一排查后，以目前这一周跑出来的结果来看，指标上不去的原因，不是 loss 形式（DCL 持平）、不是负样本量（GradCache过拟合了）、不是编码器（LaBraM 强底座失败）、不是对齐目标（CLAP 持平）。

3090 24GB 跑不下论文的 batch 500，用 GradCache 模拟又会过拟合， **NMED 数据本身只有 14 首歌、50 个候选里细粒度区分的客观难度**。我猜测原论文中的 48.7% 指标很可能用了更大的 GPU 以及更精调的训练策略。

## 四、下一步

尝试了好多种方法都不行，我现在感觉有点摸不着头脑，后面工作还是尝试去寻找别的方法来提升指标吗？

---

**本周改进方法参考文献**

1. Santos-Mayo A. et al. *Concept2Brain: An AI model for predicting neurophysiological responses to text and pictures*. Nature Communications, 2026.
2. Elizalde B. et al. *CLAP: Contrastive Language-Audio Pretraining*. ICASSP, 2023.
3. He K. et al. *Momentum Contrast for Unsupervised Visual Representation Learning*. CVPR, 2020.（memory bank 思想来源）
4. Chen K. et al. *MusicLDM: Enhancing Novelty in Text-to-Music Generation Using Beat-Synchronous Mixup Strategies*. ICASSP, 2024.
5. Jiang W.B. et al. *Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI*. ICLR, 2024.
6. Yeh C.K. et al. *Decoupled Contrastive Learning*. ECCV, 2022.
7. Gao Y. et al. *Scaling Deep Contrastive Learning Batch Size beyond RTX Memory Capacity via Cache*. arXiv:2410.17243.