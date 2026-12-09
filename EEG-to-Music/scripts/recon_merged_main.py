"""MAIN-PIPELINE full-song reconstruction: merge consecutive 1s windows of ONE song
+ ONE subject into a continuous clip.

Generation path (NO original music involved at any point):
    EEG window -> EEGEncoderForAlignLn (DINO-pretrained + CLIP-aligned) -> 512-d
              -> ridge.joblib -> AudioLDM conditioning vector
              -> AudioLDM (text-conditioned diffusion) -> 2.5s waveform

The original music of each window is read ONLY to write the side-by-side
`ORIG_*` comparison file. It is never fed into the generator.

Each generated 2.5s clip is truncated to its FIRST 1.0s before concatenation so
that window i occupies exactly seconds [i, i+1) on the timeline, keeping the
result time-aligned with the original song.

Usage:
  python scripts/recon_merged_main.py --song first_fires --n_windows 60
"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
import argparse
from collections import Counter

import numpy as np
import torch
import scipy.io.wavfile as w
import joblib

from eegmusic.datasets.nmed import NMEDDataset_t
from eegmusic.models.eeg_encoder import EEGEncoderForAlignLn

DATA = 'C:/EEG_To_Music/data/NMED/T'
DEFAULT_CKPT = 'C:/EEG_To_Music/eeg_music_work/results/eeg_music_align_full/24-07-2026-05-02-10/pretrained'
DEFAULT_RIDGE = 'C:/EEG_To_Music/eeg_music_work/results/baseline/ridge.joblib'
DEFAULT_OUT = 'C:/EEG_To_Music/eeg_music_work/results/整首拼接对照'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--song', required=True)
    ap.add_argument('--subject', default=None, help='default: most frequent subject for this song')
    ap.add_argument('--n_windows', type=int, default=60)
    ap.add_argument('--align_ckpt', default=DEFAULT_CKPT)
    ap.add_argument('--ridge', default=DEFAULT_RIDGE)
    ap.add_argument('--out_dir', default=DEFAULT_OUT)
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--gen_len', type=float, default=2.5, help='AudioLDM output length (s)')
    ap.add_argument('--keep', type=float, default=1.0, help='keep first N seconds of each clip')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ---------- data ----------
    ds = NMEDDataset_t(data_path=DATA, window_size=125, stride=125,
                       subject=None, music_sr=16000)
    idxs = [i for i, e in enumerate(ds.eeg) if e['song_name'] == args.song]
    if not idxs:
        raise SystemExit(f'song not found: {args.song}')
    sub = args.subject or Counter(ds.eeg[i]['sub'] for i in idxs).most_common(1)[0][0]
    sel = sorted([i for i in idxs if ds.eeg[i]['sub'] == sub],
                 key=lambda i: ds.eeg[i]['window_idx'])[:args.n_windows]
    print(f'[data] song={args.song} subject={sub} windows={len(sel)} '
          f'(available for this subject: {len([i for i in idxs if ds.eeg[i]["sub"] == sub])})', flush=True)

    # ---------- models ----------
    encoder = EEGEncoderForAlignLn.from_pretrained_with_whisper(args.align_ckpt).eval().cuda()
    clf = joblib.load(args.ridge)
    print(f'[models] encoder + ridge loaded ({args.ridge})', flush=True)

    from diffusers import AudioLDMPipeline
    pipe = AudioLDMPipeline.from_pretrained('cvssp/audioldm-m-full',
                                            torch_dtype=torch.float16).to('cuda')
    print('[models] AudioLDM loaded', flush=True)

    # ---------- generate ----------
    gen_chunks, orig_chunks = [], []
    for k, i in enumerate(sel):
        it = ds[i]
        eeg = it['eeg'].unsqueeze(0).cuda()
        with torch.no_grad():
            emb = encoder.forward_eeg_encoder(eeg, channel_dropout=0.0).cpu().numpy()
            cond = torch.tensor(clf.predict(emb)).cuda().to(torch.float16)
            audio = pipe(prompt_embeds=cond,
                         num_inference_steps=args.steps,
                         audio_length_in_s=args.gen_len,
                         guidance_scale=5.0).audios[0]
        keep_n = int(16000 * args.keep)
        gen_chunks.append(np.asarray(audio[:keep_n], dtype=np.float32))
        # ONLY for the side-by-side comparison file -- never used in generation
        orig_chunks.append(np.asarray(it['music'], dtype=np.float32))
        if (k + 1) % 10 == 0:
            print(f'  {k + 1}/{len(sel)} generated', flush=True)

    gen = np.concatenate(gen_chunks)
    orig = np.concatenate(orig_chunks)
    gen = gen / max(np.abs(gen).max(), 1e-6) * 0.9
    orig = orig / max(np.abs(orig).max(), 1e-6) * 0.9

    tag = f'{args.song}_{sub}_{len(sel)}s'
    pg = os.path.join(args.out_dir, f'MAIN_{tag}.wav')
    po = os.path.join(args.out_dir, f'ORIG_{tag}.wav')
    w.write(pg, 16000, gen.astype(np.float32))
    w.write(po, 16000, orig.astype(np.float32))
    print(f'[done] {pg}  dur={len(gen)/16000:.1f}s')
    print(f'[done] {po}  dur={len(orig)/16000:.1f}s')


if __name__ == '__main__':
    main()
