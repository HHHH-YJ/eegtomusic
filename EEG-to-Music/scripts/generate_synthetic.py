"""Offline synthetic sample generation (Stage B).

Condition = train-set music_feat x rotating subject one-hot; K controls ratio.
For each sampled train index i, synth EEG is paired with the REAL music waveform
of sample i (music is never synthesized)."""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('WANDB_MODE', 'disabled')
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset
from sklearn.model_selection import train_test_split

from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t
from eegmusic.models.eeg_encoder import EEGEncoderForAlignLn
from eegmusic.models.cvae import ConditionalVAE

DATA_ROOT = "C:/EEG_To_Music/data/NMED"
FEAT_CACHE = "C:/EEG_To_Music/eeg_music_work/results/cvae/features_cache.npz"
CVAE_PATH = "C:/EEG_To_Music/eeg_music_work/results/cvae/cvae_final.pt"
BASELINE = "C:/EEG_To_Music/eeg_music_work/results/eeg_music_align_full/24-07-2026-05-02-10/pretrained"
OUT = "C:/EEG_To_Music/eeg_music_work/synthetic/synth_batch.npz"


def build_dataset():
    ds = []
    hdp = os.path.join(DATA_ROOT, "H", "data_processed")
    if os.path.isdir(hdp) and any(f.endswith(".mat") for f in os.listdir(hdp)):
        ds.append(NMEDDataset_h(data_path=os.path.join(DATA_ROOT, "H"), window_size=125,
                                stride=125, subject=None, music_sr=16000))
    ds.append(NMEDDataset_t(data_path=os.path.join(DATA_ROOT, "T"), window_size=125,
                            stride=125, subject=None, music_sr=16000))
    return ConcatDataset(ds) if len(ds) > 1 else ds[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_synth", type=int, default=33000)   # ~1:0.5 of 66131 train
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.RandomState(args.seed)
    print("loading dataset ...", flush=True)
    dataset = build_dataset()
    feats = np.load(FEAT_CACHE)["music"]                    # dataset order
    N = len(dataset)
    subs = [dataset[i]["sub"] for i in range(N)]
    uniq = sorted(set(subs))
    idx_of = {s: k for k, s in enumerate(uniq)}
    eye = np.eye(len(uniq), dtype=np.float32)
    idx_all = list(range(N))
    tr, _ = train_test_split(idx_all, test_size=0.05, random_state=42)
    model = ConditionalVAE().cuda().eval()
    model.load_state_dict(torch.load(CVAE_PATH, map_location="cpu"))
    eeg_out, audio_out, song_name, sub_out, song_id = [], [], [], [], []
    picks = rng.choice(tr, size=args.n_synth, replace=True)
    with torch.no_grad():
        for j, i in enumerate(picks):
            z = torch.randn(8, 256).cuda()                  # mini-batch trick: gen 8 at once
            s_rot = uniq[rng.randint(len(uniq))]
            c8 = np.tile(feats[i][None], (8, 1))
            pick = rng.randint(8)
            c = np.concatenate([c8, np.tile(eye[idx_of[s_rot]][None], (8, 1))], axis=1)
            eeg = model.decode(z, torch.from_numpy(c).cuda())[pick, 0].cpu().numpy()
            item = dataset[int(i)]
            eeg_out.append(eeg.astype(np.float32))
            audio_out.append(item["music"])
            song_name.append(item["song_name"])
            sub_out.append(s_rot)
            song_id.append(item["song_id"])
            if (j + 1) % 5000 == 0:
                print(f"{j+1}/{args.n_synth}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, eeg=np.stack(eeg_out),
                        music_audio=np.array(audio_out, dtype=object),
                        song_name=np.array(song_name), sub=np.array(sub_out),
                        song_id=np.array(song_id))
    print(f"saved {len(eeg_out)} synthetic samples -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
