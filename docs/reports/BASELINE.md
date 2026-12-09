# Baseline（Whisper align + AudioLDM，default 切分）

复现论文 *Channel-Oriented Design for EEG-to-Music Reconstruction* 的原始配置，作为后续改进（A1/A2/B）的对比基准。

| 指标 | 本复现 | 论文 | 随机基线 |
|---|---|---|---|
| CLAP Score | 0.684 | 0.683 | ~0 |
| 50-way ID | 36.5% | 48.7% | 2% |
| 14-way ID | 86.2% | 69.2% | 7.1% |
| 10-way Genre | 17.5% | 20.3% | 10% |

- align checkpoint: `eeg_music_work/results/eeg_music_align_full/24-07-2026-05-02-10/pretrained`
- DINO pretrain checkpoint: `eeg_music_work/results/eeg_music_pretrain_full/22-07-2026-16-24-20/pretrained`
- 切分: `default`（train_test_split test_size=0.05, seed=42）
- 已知短板根因: ①50-way 落后主因是 align batch effective 128（论文 500），负样本不足；②align 目标(Whisper)与 ridge 目标(AudioLDM 内置 CLAP)空间不一致。
