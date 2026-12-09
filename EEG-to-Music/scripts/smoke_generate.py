"""Smoke test: extract EEG embeddings + AudioLDM music embeddings, fit Ridge.
Downloads audioldm-m-full (~3.5GB) on first run. Proves the EEG->audio regression mapping."""
import os, sys, numpy as np, torch, pickle
from torch.utils.data import DataLoader, ConcatDataset, Subset
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from tqdm import tqdm
from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t
from eegmusic.models.eeg_encoder import EEGEncoderLn
from audioldm import build_model

DATA = 'C:/EEG_To_Music/data/NMED'
ALIGN_CKPT = 'C:/EEG_To_Music/eeg_music_work/results/eeg_music_align_smoke/20-07-2026-17-32-45/pretrained'
EXP = 'C:/EEG_To_Music/eeg_music_work/experiments'
os.makedirs(EXP, exist_ok=True)

print("loading datasets...")
dataset = ConcatDataset([
    NMEDDataset_h(data_path=f'{DATA}/H', window_size=125, stride=125, subject=None),
    NMEDDataset_t(data_path=f'{DATA}/T', window_size=125, stride=125, subject=None)])
idx = list(range(len(dataset)))
tr, te = train_test_split(idx, test_size=0.05, random_state=42)
train_loader = DataLoader(Subset(dataset, tr), batch_size=64, shuffle=True, num_workers=0)
val_loader = DataLoader(Subset(dataset, te), batch_size=64, shuffle=False, num_workers=0)
print(f"train={len(tr)} val={len(te)}")

print("loading AudioLDM cond_stage_model (downloads ~3.5GB first time)...")
audio_model = build_model(model_name="audioldm-m-full").cond_stage_model
audio_model = audio_model.eval().to('cuda')
audio_model.embed_mode = 'audio'
audio_model.unconditional_prob = 0.0

print("loading EEG encoder from align checkpoint...")
encoder = EEGEncoderLn.from_pretrained(ALIGN_CKPT).eval().to('cuda')

def extract(loader):
    eefs, mufs = [], []
    for b in tqdm(loader):
        eeg = b['eeg'].to('cuda'); music = b['music']
        with torch.no_grad():
            e = encoder(eeg).last_hidden_state.detach().cpu().numpy()
            music = (music - music.mean(dim=1, keepdim=True)) / (torch.max(torch.abs(music), dim=1, keepdim=True).values + 1e-6)
            music = music * 0.5
            m = audio_model(music.to('cuda')).detach().cpu().numpy()[:, 0]
        eefs.append(e); mufs.append(m)
    return np.concatenate(eefs), np.concatenate(mufs)

print("extracting train features...")
ef, mf = extract(train_loader)
print(f"  EEG feat {ef.shape}, music feat {mf.shape}")
np.save(f'{EXP}/eeg_features.npy', ef); np.save(f'{EXP}/music_features.npy', mf)
clf = Ridge(alpha=0.1).fit(ef, mf)
train_mse = ((clf.predict(ef) - mf) ** 2).mean()
print(f"  Ridge train MSE: {train_mse:.6f}")
pickle.dump(clf, open(f'{EXP}/ridge.pkl', 'wb'))
print("FEATURES + RIDGE SAVED")
