"""eval GradCache model_N.pt (state_dict) 50-way/14-way。提前评估趋势。"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset, ConcatDataset
from sklearn.model_selection import train_test_split
from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t
from eegmusic.models.eeg_encoder import EEGEncoderForAlignLn

ckpt = sys.argv[1]
pretrain = "C:/EEG_To_Music/eeg_music_work/results/eeg_music_pretrain_full/22-07-2026-16-24-20/pretrained"

ds = [NMEDDataset_t(data_path='C:/EEG_To_Music/data/NMED/T', window_size=125, stride=125, subject=None)]
hdp = 'C:/EEG_To_Music/data/NMED/H/data_processed'
if os.path.isdir(hdp):
    ds.insert(0, NMEDDataset_h(data_path='C:/EEG_To_Music/data/NMED/H', window_size=125, stride=125, subject=None))
dataset = ConcatDataset(ds) if len(ds) > 1 else ds[0]
idx = list(range(len(dataset)))
_, te = train_test_split(idx, test_size=0.05, random_state=42)

model = EEGEncoderForAlignLn.from_pretrained_with_whisper(pretrain)
model.load_state_dict(torch.load(ckpt, map_location='cpu'), strict=False)
model = model.eval().cuda()
print(f"loaded {ckpt}", flush=True)

acc50 = []
for r in range(10):
    loader = DataLoader(Subset(dataset, te), batch_size=50, shuffle=True, num_workers=0, drop_last=True)
    accs = []
    for b in loader:
        with torch.no_grad():
            out = model(b['eeg'].cuda(), b['music'].cuda(), channel_dropout=0.0)
        accs.append(out.acc.item())
    acc50.append(np.mean(accs))
    print(f"round {r}: {np.mean(accs):.4f}", flush=True)
print(f"\n=== 50-way: {np.mean(acc50):.4f} ± {np.std(acc50):.4f} (baseline 36.5% | 论文 48.7%) ===")
