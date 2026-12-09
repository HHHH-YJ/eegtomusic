"""Merge consecutive 1s EEG2Mel windows of ONE song + ONE subject into a long clip.
Uses the ORIGINAL EEG2Mel.generate_wave + Griffin-Lim (unchanged). The window-selection
and concatenation logic is added here so you can hear a continuous reconstruction of a song."""
import torch, numpy as np, scipy.io.wavfile as w, os
from collections import Counter
from eegmusic.datasets.nmed import NMEDDataset_t
from eegmusic.models.eeg2mel import EEG2Mel

CKPT='C:/EEG_To_Music/eeg_music_work/results/eeg2mel_real_t/22-07-2026-10-41-44/pretrained'
OUT='C:/EEG_To_Music/eeg_music_work/results/recon/songs/eeg2mel'
model=EEG2Mel.from_pretrained(CKPT).eval().to('cuda')
ds=NMEDDataset_t(data_path='C:/EEG_To_Music/data/NMED/T', window_size=125, stride=125, subject=None, eeg_psd=True, music_spec=True)

def merged(song, n_win=60):
    idxs=[i for i,e in enumerate(ds.eeg) if e['song_name']==song]
    if not idxs:
        print('song not found:', song); return
    sub=Counter(ds.eeg[i]['sub'] for i in idxs).most_common(1)[0][0]
    sel=sorted([i for i in idxs if ds.eeg[i]['sub']==sub], key=lambda i: ds.eeg[i]['window_idx'])[:n_win]
    print(f'{song}  subject={sub}  windows={len(sel)}')
    chunks=[]
    for i in sel:
        it=ds[i]
        with torch.no_grad():
            a=model.generate_wave(it['eeg_psd'].unsqueeze(0).to('cuda')).cpu().numpy()[0]
        chunks.append(a.astype(np.float32))
    audio=np.concatenate(chunks)
    audio=audio/max(np.abs(audio).max(),1e-6)*0.9
    outp=f'{OUT}/MERGED_{song}_{sub}.wav'
    w.write(outp, 16000, audio.astype(np.float32))
    print(f'  -> {os.path.basename(outp)}  dur={len(audio)/16000:.1f}s')

for song in ['lebanese_blonde','silent_shout','first_fires','until_the_sun_needs_to_rise']:
    merged(song)
print('DONE')
