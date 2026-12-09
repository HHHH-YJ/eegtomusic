"""A1 冒烟：验证 CLAP 对齐分支能加载并 forward 出有效 loss/acc。
模拟 align.py 的注入路径（from_pretrained 后手动设 CLAPEncoder），与 Task 3 训练一致。
"""
import torch
from eegmusic.models.eeg_encoder import EEGEncoderForAlignLn
from eegmusic.models.whisper import CLAPEncoder

ckpt = "C:/EEG_To_Music/eeg_music_work/results/eeg_music_pretrain_full/22-07-2026-16-24-20/pretrained"
print("loading EEGEncoderForAlignLn from", ckpt)
m = EEGEncoderForAlignLn.from_pretrained(ckpt)  # pretrain config 无 use_clap_align → 默认 Whisper
print("injecting CLAPEncoder (simulating align.py use_clap_align=True)")
m.config.use_clap_align = True
m.whisper = CLAPEncoder(aligned_space_dim=m.config.aligned_space_dim)
m.whisper.model.requires_grad_(False)
m = m.eval().to('cuda')
print("is_clap:", isinstance(m.whisper, CLAPEncoder))

eeg = torch.randn(2, 125, 125).to('cuda')   # [B, 125 channels, 125 time] = 1s @125Hz
music = torch.randn(2, 48000).to('cuda')    # [B, T] @48kHz (CLAP)
music_pp = m.whisper.preprocess(music.cpu()).to('cuda')
with torch.no_grad():
    out = m(eeg, music, music_pp, channel_dropout=0.0)
print("loss:", float(out.loss), "acc:", float(out.acc))
assert torch.isfinite(torch.tensor(float(out.loss))), "loss not finite"
assert 0.0 <= float(out.acc) <= 1.0, "acc out of range"
print("SMOKE CLAP OK")
