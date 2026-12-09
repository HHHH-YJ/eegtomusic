"""A2 集成冒烟：注入 MemoryBank，验证 forward(use_queue=True) 路径 + 入队正确。"""
import torch
from eegmusic.models.eeg_encoder import EEGEncoderForAlignLn
from eegmusic.models.whisper import CLAPEncoder
from eegmusic.models.memory_bank import MemoryBank

ckpt = "C:/EEG_To_Music/eeg_music_work/results/eeg_music_pretrain_full/22-07-2026-16-24-20/pretrained"
print("loading EEGEncoderForAlignLn + CLAP + MemoryBank")
m = EEGEncoderForAlignLn.from_pretrained(ckpt)
m.config.use_clap_align = True
m.whisper = CLAPEncoder(aligned_space_dim=m.config.aligned_space_dim)
m.whisper.model.requires_grad_(False)
m.memory_bank = MemoryBank(m.config.aligned_space_dim, size=16)  # 小 queue 便于断言
m = m.eval().to('cuda')

B = 4
eeg = torch.randn(B, 125, 125).to('cuda')
music = torch.randn(B, 48000).to('cuda')
music_pp = m.whisper.preprocess(music.cpu()).to('cuda')
with torch.no_grad():
    out = m(eeg, music, music_pp, channel_dropout=0.0, use_queue=True)
print("loss:", float(out.loss), "acc:", float(out.acc))
print("queue ptr after enqueue:", int(m.memory_bank.ptr.item()), "(expect", B % 16, ")")
assert torch.isfinite(torch.tensor(float(out.loss))), "loss not finite"
assert int(m.memory_bank.ptr.item()) == B % 16, "ptr not advanced correctly"
print("SMOKE MB INTEGRATION OK")
