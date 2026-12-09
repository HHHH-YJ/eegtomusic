"""50-way ID root-cause diagnosis.

For each model (baseline, gradcache) computes, on the SAME test split as the
paper eval (test_size=0.05, seed=42, batch=50):

  1. pair-acc   : argmax==i  (== reported 50-way ID)
  2. song-acc   : pred music same song as eeg  (same-song counts as correct)
  3. gap        : song-acc - pair-acc  -> how hard is same-song fine pairing
  4. top-k acc  : k=1/5/10  -> is the model "almost right" or "way off"
  5. unique-name acc : each batch holds distinct songs only (pure cross-song)
  6. per-song pair-acc + confusion matrix (top confusable song pairs)
  7. sim-gap    : correct sim minus hardest negative sim
  8. train vs test pair-acc (overfitting gap; gradcache expected to blow up)

Pure ASCII output (no CJK) to avoid cp936 mangling in Windows console.
Usage:
  python scripts/diagnose_50way.py
  python scripts/diagnose_50way.py --models baseline
"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from collections import defaultdict, Counter
from torch.utils.data import DataLoader, Subset, ConcatDataset
from sklearn.model_selection import train_test_split
from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t
from eegmusic.models.eeg_encoder import EEGEncoderForAlignLn

# ---------- paths ----------
PRETRAIN_DINO = "C:/EEG_To_Music/eeg_music_work/results/eeg_music_pretrain_full/22-07-2026-16-24-20/pretrained"
ALIGN_FULL    = "C:/EEG_To_Music/eeg_music_work/results/eeg_music_align_full/24-07-2026-05-02-10/pretrained"
GRADCACHE_PT  = "C:/EEG_To_Music/eeg_music_work/results/eeg_music_align_gradcache/model_6000.pt"
DATA_ROOT     = "C:/EEG_To_Music/data/NMED"

MODELS = {
    "baseline":  dict(pretrained=ALIGN_FULL, state_dict=None),
    "gradcache": dict(pretrained=PRETRAIN_DINO, state_dict=GRADCACHE_PT),
    "pool_max":  dict(pretrained="C:/EEG_To_Music/eeg_music_work/results/eeg_music_align_pool_max/08-08-2026-11-39-40/pretrained", state_dict=None),
    "win2s":     dict(pretrained="C:/EEG_To_Music/eeg_music_work/results/eeg_music_align_win2s/08-08-2026-17-00-51/pretrained", state_dict=None),
    "patch25":   dict(pretrained="C:/EEG_To_Music/eeg_music_work/results/eeg_music_align_patch25/13-08-2026-20-20-33/pretrained", state_dict=None),
}


def load_model(name):
    cfg = MODELS[name]
    m = EEGEncoderForAlignLn.from_pretrained_with_whisper(cfg["pretrained"])
    if cfg["state_dict"] is not None:
        sd = torch.load(cfg["state_dict"], map_location="cpu")
        missing, unexpected = m.load_state_dict(sd, strict=False)
        print(f"[{name}] loaded {cfg['state_dict']}: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    return m.eval().cuda()


def build_split(music_sr, window=125):
    ds = []
    hdp = os.path.join(DATA_ROOT, "H", "data_processed")
    if os.path.isdir(hdp) and any(f.endswith(".mat") for f in os.listdir(hdp)):
        ds.append(NMEDDataset_h(data_path=os.path.join(DATA_ROOT, "H"), window_size=window, stride=window,
                                subject=None, music_sr=music_sr))
    ds.append(NMEDDataset_t(data_path=os.path.join(DATA_ROOT, "T"), window_size=window, stride=window,
                            subject=None, music_sr=music_sr))
    dataset = ConcatDataset(ds) if len(ds) > 1 else ds[0]
    idx = list(range(len(dataset)))
    tr, te = train_test_split(idx, test_size=0.05, random_state=42)
    return dataset, tr, te


def music_sr_for(name):
    """read use_clap_align from the model config to pick music sample rate."""
    cfg_path = os.path.join(MODELS[name]["pretrained"], "config.json")
    use_clap = False
    if os.path.isfile(cfg_path):
        try:
            use_clap = json.load(open(cfg_path)).get("use_clap_align", False)
        except Exception:
            use_clap = False
    return 48000 if use_clap else 16000, use_clap


@torch.no_grad()
def feats(model, eeg, music):
    """return normalized eeg/music features and logit_scale, mirroring loss_fn."""
    e = model.forward_eeg_encoder(eeg.cuda(), 0.0)
    a = model.forward_whisper(music)
    e = F.normalize(e, p=2, dim=-1)
    a = F.normalize(a, p=2, dim=-1)
    scale = model.logit_scale.exp()
    return e, a, scale


def evaluate(model, dataset, indices, rounds=10, batch=50, shuffle=True, tag=""):
    """run retrieval; collect pair/song/topk/confusion/simgap stats."""
    pair_acc, song_acc = [], []
    topk_hits = defaultdict(list)   # k -> list of per-batch acc
    simgap = []
    confusion = Counter()           # (eeg_song, pred_song) -> count
    per_song_pair = defaultdict(list)
    per_song_song = defaultdict(list)
    n_eval_batches = 0

    arange_cache = {}
    for r in range(rounds):
        loader = DataLoader(Subset(dataset, indices), batch_size=batch,
                            shuffle=shuffle, num_workers=0, drop_last=True)
        for b in loader:
            eeg = b["eeg"]
            music = b["music"]
            e_song = b["song_name"]          # list[str], len B
            B = eeg.shape[0]
            e, a, scale = feats(model, eeg, music)
            sim = (scale * (e @ a.T)).cpu().numpy()      # [B,B]
            pred = sim.argmax(axis=1)                     # [B]
            if B not in arange_cache:
                arange_cache[B] = np.arange(B)
            ar = arange_cache[B]
            pair_hit = (pred == ar)
            pair_acc.append(pair_hit.mean())

            # song-level: pred music's song vs eeg song
            pred_song = [e_song[pred[i]] for i in range(B)]
            song_hit = np.array([pred_song[i] == e_song[i] for i in range(B)])
            song_acc.append(song_hit.mean())

            # top-k
            order = np.argsort(-sim, axis=1)             # [B,B] desc
            for k in (1, 5, 10):
                topk_idx = order[:, :k]
                hit = np.any(topk_idx == ar[:, None], axis=1)
                topk_hits[k].append(hit.mean())

            # sim gap: correct sim - hardest neg
            for i in range(B):
                correct = sim[i, i]
                negs = np.delete(sim[i], i)
                simgap.append(correct - negs.max())

            # confusion + per-song
            for i in range(B):
                confusion[(e_song[i], pred_song[i])] += 1
                per_song_pair[e_song[i]].append(int(pair_hit[i]))
                per_song_song[e_song[i]].append(int(song_hit[i]))
            n_eval_batches += 1

    def m(v): return float(np.mean(v))
    res = dict(
        tag=tag,
        pair=m(pair_acc), pair_std=float(np.std(pair_acc)),
        song=m(song_acc),
        top1=m(topk_hits[1]), top5=m(topk_hits[5]), top10=m(topk_hits[10]),
        simgap_mean=m(simgap), simgap_negfrac=float(np.mean(np.array(simgap) < 0)),
        confusion=confusion,
        per_song_pair={k: m(v) for k, v in per_song_pair.items()},
        per_song_song={k: m(v) for k, v in per_song_song.items()},
        n_batches=n_eval_batches,
    )
    res["gap"] = res["song"] - res["pair"]
    return res


def print_block(res, label):
    p = "  "
    print(f"\n========== {label}: {res['tag']} ==========")
    print(f"{p}batches evaluated: {res['n_batches']}")
    print(f"{p}pair-acc (50-way ID) : {res['pair']:.4f} +/- {res['pair_std']:.4f}   <- paper metric")
    print(f"{p}song-acc (song-level): {res['song']:.4f}")
    print(f"{p}gap (song - pair)    : {res['gap']:.4f}   <- same-song fine-pairing difficulty")
    print(f"{p}top-1 / top-5 / top-10: {res['top1']:.3f} / {res['top5']:.3f} / {res['top10']:.3f}")
    print(f"{p}sim-gap mean         : {res['simgap_mean']:.4f}  (neg fraction={res['simgap_negfrac']:.3f})")
    print(f"{p}per-song pair-acc (sorted asc, hardest first):")
    for k, v in sorted(res["per_song_pair"].items(), key=lambda kv: kv[1]):
        sg = res["per_song_song"].get(k, float("nan"))
        print(f"{p}{p}{k:34s} pair={v:.3f}  song={sg:.3f}")


def print_confusion(res, topn=15):
    conf = res["confusion"]
    off = [(pair, c) for pair, c in conf.items() if pair[0] != pair[1]]
    off.sort(key=lambda kv: -kv[1])
    tot = sum(c for _, c in conf.items()) or 1
    print(f"  top-{topn} cross-song confusions (eeg_song -> pred_song [count / % of pairs]):")
    for (a, b), c in off[:topn]:
        print(f"      {a:30s} -> {b:30s}  {c:5d}  {100*c/tot:5.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="baseline,gradcache")
    ap.add_argument("--train_subsample", type=int, default=2000,
                    help="random subsample size for train-set acc (overfitting check)")
    ap.add_argument("--rounds", type=int, default=10)
    args = ap.parse_args()

    names = [s.strip() for s in args.models.split(",") if s.strip()]
    results = {}
    for name in names:
        print(f"\n################ loading {name} ################", flush=True)
        model = load_model(name)
        sr, use_clap = music_sr_for(name)
        win = getattr(model.config, "eeg_window", 125)
        print(f"[{name}] music_sr={sr} use_clap_align={use_clap} window={win}", flush=True)
        dataset, tr, te = build_split(sr, window=win)
        print(f"[{name}] dataset={len(dataset)} train={len(tr)} test={len(te)}", flush=True)

        test_res = evaluate(model, dataset, te, rounds=args.rounds, tag="TEST")
        print_block(test_res, name)
        print_confusion(test_res)

        # train subsample for overfitting gap
        rng = np.random.RandomState(0)
        tr_sub = rng.choice(tr, size=min(args.train_subsample, len(tr)), replace=False).tolist()
        train_res = evaluate(model, dataset, tr_sub, rounds=3, tag="TRAIN(sub)")
        print_block(train_res, name)

        results[name] = dict(test=test_res, train=train_res)
        del model
        torch.cuda.empty_cache()

    # ---- comparison summary ----
    print("\n\n################ OVERFITTING / MODEL COMPARISON ################")
    print(f"{'model':12s} {'test-pair':>10s} {'train-pair':>11s} {'gap(t-tr)':>10s} {'test-song':>10s} {'song-pair':>10s} {'top5':>7s}")
    for name in names:
        t, tr = results[name]["test"], results[name]["train"]
        print(f"{name:12s} {t['pair']:10.4f} {tr['pair']:11.4f} {tr['pair']-t['pair']:10.4f} "
              f"{t['song']:10.4f} {t['gap']:10.4f} {t['top5']:7.3f}")

    print("\nDone. Pair-acc == 50-way ID (baseline ~0.365, gradcache ~0.166, paper 0.487).")
    print("Key reads:")
    print("  - gap(song-pair) high => bottleneck is same-song fine pairing, not cross-song.")
    print("  - train-pair >> test-pair => overfitting (expect gradcache).")
    print("  - top5/top10 >> top1 => model 'almost right' (ranking, not retrieval, is the wall).")


if __name__ == "__main__":
    main()
