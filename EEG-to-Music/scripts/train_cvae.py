"""Stage A: train music+subject conditioned CVAE on NMED, then run 3-gate QC.

Feature handling: music features are extracted HERE with the baseline align
model's whisper encoder, in DATASET ORDER (index i <-> row i), cached to
features_cache.npz. This avoids the legacy music_features_full.npy whose row
order was shuffled at generation time and cannot be mapped back.

QC gates after training:
  1) recon corr >= 0.50  (per-channel time-course corr on real test EEG)
  2) synthetic pair-acc >= 0.09 AND song-acc >= 0.47  (baseline align model
     retrieving the conditioning music from generated EEG)
  3) PSD profile check: per-band log-power of real vs synthetic EEG

All gates PASS -> proceed to Stage B. Any FAIL -> stop (negative result).
"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('WANDB_MODE', 'disabled')
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset, TensorDataset
from sklearn.model_selection import train_test_split
from scipy.signal import welch

from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t
from eegmusic.models.eeg_encoder import EEGEncoderForAlignLn
from eegmusic.models.cvae import ConditionalVAE

DATA_ROOT = "C:/EEG_To_Music/data/NMED"
FEAT_CACHE = "C:/EEG_To_Music/eeg_music_work/results/cvae/features_cache.npz"
BASELINE = "C:/EEG_To_Music/eeg_music_work/results/eeg_music_align_full/24-07-2026-05-02-10/pretrained"
OUT_DIR = "C:/EEG_To_Music/eeg_music_work/results/cvae"


def build_dataset():
    ds = []
    hdp = os.path.join(DATA_ROOT, "H", "data_processed")
    if os.path.isdir(hdp) and any(f.endswith(".mat") for f in os.listdir(hdp)):
        ds.append(NMEDDataset_h(data_path=os.path.join(DATA_ROOT, "H"), window_size=125,
                                stride=125, subject=None, music_sr=16000))
    ds.append(NMEDDataset_t(data_path=os.path.join(DATA_ROOT, "T"), window_size=125,
                            stride=125, subject=None, music_sr=16000))
    return ConcatDataset(ds) if len(ds) > 1 else ds[0]


def subject_onehot(dataset):
    """(N, n_subs) one-hot, subjects ordered as sorted(set)."""
    subs = [dataset[i]["sub"] for i in range(len(dataset))]
    uniq = sorted(set(subs))
    idx = {s: k for k, s in enumerate(uniq)}
    oh = np.zeros((len(subs), len(uniq)), dtype=np.float32)
    for i, s in enumerate(subs):
        oh[i, idx[s]] = 1.0
    return oh, uniq


@torch.no_grad()
def extract_music_feats(dataset, model_align, batch=50):
    """Whisper features in DATASET ORDER (row i <-> sample i). One-time cost."""
    feats = np.zeros((len(dataset), 512), dtype=np.float32)
    for start in range(0, len(dataset), batch):
        chunk = list(range(start, min(start + batch, len(dataset))))
        musics = torch.from_numpy(np.stack([np.asarray(dataset[i]["music"]) for i in chunk])).cuda()
        a = model_align.forward_whisper(musics)
        feats[np.array(chunk)] = F.normalize(a, dim=-1).cpu().numpy()
        if start % 5000 == 0:
            print(f"  feats {start}/{len(dataset)}", flush=True)
    return feats


def get_feats(dataset, model_align):
    if os.path.isfile(FEAT_CACHE):
        d = np.load(FEAT_CACHE)
        if d["music"].shape == (len(dataset), 512):
            print("using cached features", flush=True)
            return d["music"]
    print("extracting music features in dataset order ...", flush=True)
    feats = extract_music_feats(dataset, model_align)
    np.savez(FEAT_CACHE, music=feats)
    return feats


def train_cvae(dataset, feats, sub_oh, args):
    N = len(dataset)
    eeg_all = np.stack([dataset[i]["eeg"].numpy() for i in range(N)])   # (N,125,125)
    cond = np.concatenate([feats, sub_oh], axis=1)                      # (N,580)
    tr, va = train_test_split(list(range(N)), test_size=0.2, random_state=42)
    model = ConditionalVAE().cuda()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    X = torch.from_numpy(eeg_all)
    C = torch.from_numpy(cond)
    tr_ld = DataLoader(TensorDataset(X[tr], C[tr]), batch_size=64, shuffle=True)
    va_ld = DataLoader(TensorDataset(X[va], C[va]), batch_size=64)
    best_val = float("inf")
    for ep in range(args.epochs):
        model.train()
        beta = min(1.0, ep / 10)                                        # KL annealing
        for xb, cb in tr_ld:
            xb, cb = xb.cuda().unsqueeze(1), cb.cuda()
            if args.zero_music:
                cb = model.zero_music_cond(cb)
            out = model(xb, cb)
            loss, rm, kl = model.loss_fn(xb, out["recon"], out["mu"], out["logvar"], beta)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        vtot, nv = 0.0, 0
        with torch.no_grad():
            for xb, cb in va_ld:
                xb, cb = xb.cuda().unsqueeze(1), cb.cuda()
                if args.zero_music:
                    cb = model.zero_music_cond(cb)
                out = model(xb, cb)
                loss, _, _ = model.loss_fn(xb, out["recon"], out["mu"], out["logvar"], 1.0)
                vtot += loss.item()
                nv += 1
        val = vtot / nv
        print(f"epoch {ep+1}/{args.epochs} beta={beta:.2f} val_loss={val:.5f}", flush=True)
        if val < best_val:
            best_val = val
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "cvae_final.pt"))
    return model


def qc_gates(dataset, feats, sub_oh, model_align, args):
    model = ConditionalVAE().cuda().eval()
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, "cvae_final.pt"), map_location="cpu"))
    N = len(dataset)
    idx_all = list(range(N))
    _, te = train_test_split(idx_all, test_size=0.05, random_state=42)
    rng = np.random.RandomState(0)
    te = rng.choice(te, size=min(200, len(te)), replace=False).tolist()

    # ---- Gate 1: reconstruction correlation on real test EEG ----
    corr = []
    with torch.no_grad():
        for i in te:
            x = torch.as_tensor(dataset[i]["eeg"]).unsqueeze(0).unsqueeze(0).cuda()
            c = torch.from_numpy(np.concatenate([feats[i], sub_oh[i]])[None]).cuda()
            if args.zero_music:
                c = model.zero_music_cond(c)
            recon = model(x, c)["recon"][0, 0].cpu().numpy()
            real = dataset[i]["eeg"].numpy()
            ch_c = [np.corrcoef(recon[k], real[k])[0, 1] for k in range(real.shape[0])]
            corr.append(np.nanmean(ch_c))
    g1 = float(np.nanmean(corr))

    # ---- Gate 2: synthetic 50-way via baseline align model ----
    pair_hits, song_hits, tot = 0, 0, 0
    with torch.no_grad():
        for s in range(0, len(te) - 49, 50):
            chunk = te[s:s + 50]
            synth = []
            for i in chunk:
                z = torch.randn(1, 256).cuda()
                c = torch.from_numpy(np.concatenate([feats[i], sub_oh[i]])[None]).cuda()
                if args.zero_music:
                    c = model.zero_music_cond(c)
                synth.append(model.decode(z, c)[0, 0].cpu())
            eeg = torch.stack(synth).cuda()
            e = F.normalize(model_align.forward_eeg_encoder(eeg, 0.0), dim=-1)
            a = torch.from_numpy(feats[np.array(chunk)]).cuda()          # already normalized
            sim = (model_align.logit_scale.exp() * (e @ a.T)).cpu().numpy()
            pred = sim.argmax(1)
            names = [dataset[i]["song_name"] for i in chunk]
            pair_hits += int((pred == np.arange(len(chunk))).sum())
            song_hits += int(sum(names[pred[k]] == names[k] for k in range(len(chunk))))
            tot += len(chunk)
    g2_pair, g2_song = pair_hits / max(tot, 1), song_hits / max(tot, 1)

    # ---- Gate 3: PSD profile check (real vs synthetic, 5 bands) ----
    def band_pows(x, fs=125):
        # x: (n_ch, n_t) or (n_t,) -> welch per channel over time axis -> (n_ch, n_freq) or (n_freq,)
        f, p = welch(x, fs=fs, nperseg=125)
        bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 60)]
        return [np.log(p[..., (f >= lo) & (f < hi)].mean() + 1e-12) for lo, hi in bands]
    psd_real = np.mean([band_pows(dataset[i]["eeg"].numpy()) for i in te[:100]], axis=0)
    synth_psd = []
    with torch.no_grad():
        for i in te[:100]:
            z = torch.randn(1, 256).cuda()
            c = torch.from_numpy(np.concatenate([feats[i], sub_oh[i]])[None]).cuda()
            if args.zero_music:
                c = model.zero_music_cond(c)
            synth_psd.append(band_pows(model.decode(z, c)[0, 0].cpu().numpy()))
    psd_synth = np.mean(synth_psd, axis=0)
    bands_txt = ["delta", "theta", "alpha", "beta", "gamma"]
    print("[QC3] band log-power real vs synth:", flush=True)
    for k in range(5):
        print(f"    {bands_txt[k]:6s} real={psd_real[k]:8.3f} synth={psd_synth[k]:8.3f} diff={psd_synth[k]-psd_real[k]:+.3f}", flush=True)
    g3_maxdev = float(np.max(np.abs(psd_synth - psd_real)))

    ok1 = g1 >= 0.5
    ok2 = (g2_pair >= 0.09) and (g2_song >= 0.47)
    ok3 = g3_maxdev < 2.0   # guard: any band off by >2 log-units = distribution mismatch
    print(f"[QC1] recon corr: {g1:.4f} (gate>=0.50) -> {'PASS' if ok1 else 'FAIL'}", flush=True)
    print(f"[QC2] synth pair-acc: {g2_pair:.4f} (gate>=0.09), song-acc: {g2_song:.4f} (gate>=0.47) -> {'PASS' if ok2 else 'FAIL'}", flush=True)
    print(f"[QC3] max band deviation: {g3_maxdev:.3f} log-units (gate<2.0) -> {'PASS' if ok3 else 'FAIL'}", flush=True)
    with open(os.path.join(OUT_DIR, "qc_report.txt"), "w") as f:
        f.write(f"recon_corr {g1:.4f}\nsynth_pair {g2_pair:.4f}\nsynth_song {g2_song:.4f}\n"
                f"psd_maxdev {g3_maxdev:.3f}\nall_pass {ok1 and ok2 and ok3}\n")
    return ok1 and ok2 and ok3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--zero_music", action="store_true")   # control: subject-only condition
    ap.add_argument("--qc_only", action="store_true")      # skip training, run QC on saved ckpt
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    print("loading dataset ...", flush=True)
    dataset = build_dataset()
    sub_oh, _ = subject_onehot(dataset)
    model_align = EEGEncoderForAlignLn.from_pretrained_with_whisper(BASELINE).eval().cuda()
    feats = get_feats(dataset, model_align)
    print(f"N={len(dataset)} feats={feats.shape} subs={sub_oh.shape}", flush=True)
    if not args.qc_only:
        train_cvae(dataset, feats, sub_oh, args)
    ok = qc_gates(dataset, feats, sub_oh, model_align, args)
    print(f"STAGE-A RESULT: {'PASS - proceed to Stage B' if ok else 'FAIL - stop here, save the negative result'}", flush=True)


if __name__ == "__main__":
    main()
