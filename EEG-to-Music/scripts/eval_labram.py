"""LaBraM 50-way/14-way 评估（labram env）。
加载训练好的 EEGEncoderForLabramAlign，在 val set 算 N-way ID acc。
对比 baseline 36.5% / 论文 48.7%。"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, ConcatDataset
from sklearn.model_selection import train_test_split
from eegmusic.datasets.nmed_labram import LaBraMDataset
from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t
from eegmusic.models.labram_encoder import EEGEncoderForLabramAlign

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True, help='align_labram 的 model_*.pt')
ap.add_argument('--use_clap', type=int, default=1)
ap.add_argument('--n_way', type=int, default=50)
ap.add_argument('--rounds', type=int, default=10)
args = ap.parse_args()

# dataset（同训练：15s 窗口）
ds = []
hdp = os.path.join('C:/EEG_To_Music/data/NMED', 'H', 'data_processed')
msr = 48000 if args.use_clap else 16000
if os.path.isdir(hdp):
    ds.append(LaBraMDataset(NMEDDataset_h, os.path.join('C:/EEG_To_Music/data/NMED', 'H'), music_sr=msr))
ds.append(LaBraMDataset(NMEDDataset_t, os.path.join('C:/EEG_To_Music/data/NMED', 'T'), music_sr=msr))
dataset = ConcatDataset(ds) if len(ds) > 1 else ds[0]
idx = list(range(len(dataset)))
_, te = train_test_split(idx, test_size=0.05, random_state=42)

# model
model = EEGEncoderForLabramAlign(use_clap=bool(args.use_clap)).cuda()
state = torch.load(args.ckpt, map_location='cuda')
model.load_state_dict(state, strict=False)
model.eval()
print(f"loaded {args.ckpt}", flush=True)

# CLAP emb cache（val set）
clap_cache = {}
def get_clap_emb(batch_music, gids):
    uncached = [i for i, g in enumerate(gids) if g not in clap_cache]
    if uncached:
        with torch.no_grad():
            emb = model.forward_whisper(batch_music[uncached].cuda()).detach()
        for j, i in enumerate(uncached):
            clap_cache[gids[i]] = emb[j].cpu()
    return torch.stack([clap_cache[g] for g in gids]).cuda()

acc_list = []
for r in range(args.rounds):
    loader = DataLoader(Subset(dataset, te), batch_size=args.n_way, shuffle=True, num_workers=0, drop_last=True)
    accs = []
    for b in loader:
        gids = b['global_id'].tolist()
        with torch.no_grad():
            eeg_emb = model.forward_eeg_encoder(b['eeg'].cuda())
            audio_emb = get_clap_emb(b['music'], gids)
            logit_scale = model.logit_scale.exp()
            e = F.normalize(eeg_emb, dim=-1); a = F.normalize(audio_emb, dim=-1)
            logits = logit_scale * e @ a.t()
            acc = (logits.argmax(-1) == torch.arange(logits.shape[0], device=eeg_emb.device)).float().mean()
        accs.append(acc.item())
    acc_list.append(np.mean(accs))
    print(f"round {r}: {args.n_way}-way acc {np.mean(accs):.4f}", flush=True)

print(f"\n=== {args.n_way}-way ID: {np.mean(acc_list):.4f} ± {np.std(acc_list):.4f} ===")
print(f"baseline 36.5% | 论文 48.7%")
