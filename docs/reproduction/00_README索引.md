# EEG-to-Music 复现资料包（索引）

> 针对 GitHub 项目 [`jqin4749/EEG-to-Music`](https://github.com/jqin4749/EEG-to-Music)
> （论文：*Channel-Oriented Design for EEG-to-Music Reconstruction*, Qing et al., 2026）
>
> 本目录下的 4 篇文档构成一套完整的小白→复现指南。建议按下面的顺序阅读。

---

## 📂 文档导航

| # | 文档 | 你什么时候看 | 一句话 |
|---|---|---|---|
| 1 | [01_流程图解.md](./01_流程图解.md) | **最先看** | 全流程图（Mermaid + ASCII），建立整体直觉 |
| 2 | [03_核心原理深入讲解.md](./03_核心原理深入讲解.md) | 想懂"为什么" | 通道导向设计 / DINO 自蒸馏 / CLIP 对齐 / 岭回归 / AudioLDM |
| 3 | [04_开源代码溯源.md](./04_开源代码溯源.md) | 想知道代码来源 | 哪些抄的开源项目（DINO/CLIP/AudioLDM），哪些原创 |
| 4 | [02_Windows_WSL复现手册.md](./02_Windows_WSL复现手册.md) | **要动手时看** | 每步命令 + 数据下载 + 配置修改 + 踩坑大全 |

---

## 🎯 三种阅读姿势

### 🐣 我完全不懂，想先了解这是啥
→ 看 [01 流程图解](./01_流程图解.md)，再看 [03 原理讲解](./03_核心原理深入讲解.md) 的「〇、先建立一个直觉」。

### 🔬 我懂深度学习，想评估技术含量
→ 直接看 [04 开源代码溯源](./04_开源代码溯源.md)（结论：DINO+CLIP+AudioLDM 拼装 + 通道级改造）和 [03 原理](./03_核心原理深入讲解.md)。

### 🛠️ 我要动手复现
→ 直接看 [02 复现手册](./02_Windows_WSL复现手册.md)，按 §0→§9 顺序执行。

---

## ⚡ 三个最重要的提醒（无论你读哪篇都要知道）

1. **🔴 代码里硬编码了作者泄露的 wandb API key**（`9de39204...`）。复现前必须换成自己的，否则训练日志会传到作者账号。详见 [02 §2.7](./02_Windows_WSL复现手册.md)。

2. **🟢 数据集是公开免费的**，不用申请：
   - NMED-H：[Stanford Digital Repository](https://purl.stanford.edu/sd922db3535)
   - NMED-T：[blairkan/NMEDT-illustrative-2017](https://github.com/blairkan/NMEDT-illustrative-2017)

3. **🔴 复现最大拦路虎是环境 + 数据格式**，不是模型本身（模型大多是现成开源代码拼的）。先单独验证「AudioLDM 能 import」和「`.mat` 能按 loader 期望的字段读出来」这两件事，再谈训练。

---

## 🗺️ 推荐复现路径（MVP）

```
装环境(WSL2) → 下数据 → 改配置(路径+wandb key+num_workers)
   → 预训练2000步(验证跑通) → 对齐2000步 → 岭回归 → AudioLDM生成wav
   → 听一耳朵确认管线通 → 再回头用完整步数正式训练追指标
```

详见 [02 复现手册 §8](./02_Windows_WSL复现手册.md)。
