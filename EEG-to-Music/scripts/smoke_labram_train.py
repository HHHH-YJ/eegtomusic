"""LaBraM encoder 训练冒烟：构造 + 1 batch forward + loss 出值（labram env）。"""
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import torch
from eegmusic.models.labram_encoder import EEGEncoderForLabramAlign

m = EEGEncoderForLabramAlign(use_clap=True).cuda()
eeg = torch.randn(4, 125, 1875).cuda()       # 15s @125Hz
music = torch.randn(4, 48000 * 15).cuda()    # 15s @48k (CLAP)
out = m(eeg, music)
print("loss:", float(out.loss), "acc:", float(out.acc))
assert torch.isfinite(out.loss)
print("SMOKE LABRAM TRAIN OK")
