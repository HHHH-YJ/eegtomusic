"""EXPERIMENT: decode EEG2Mel's predicted mel with the AudioLDM HiFi-GAN vocoder
(SpeechT5HifiGan) instead of Griffin-Lim, for cleaner audio.
- EEG2Mel.forward_encoder (original) produces mel in [-1,1], 64 mels x 32 frames (hop 512).
- We denormalize to dB, time-interpolate frames 32->100 to match the vocoder's hop 160,
  then decode with SpeechT5HifiGan (added by us).
Original model/encoder unchanged."""
import torch, numpy as np, scipy.io.wavfile as w, os
import torch.nn.functional as Fn
from collections import Counter
from eegmusic.datasets.nmed import NMEDDataset_t
from eegmusic.models.eeg2mel import EEG2Mel
from transformers import SpeechT5HifiGan

CKPT='C:/EEG_To_Music/eeg_music_work/results/eeg2mel_real_t/22-07-2026-10-41-44/pretrained'
OUT='C:/EEG_To_Music/eeg_music_work/results/recon/songs/eeg2mel'
MIN_DB, MAX_DB = -70.0, 14.0
TARGET_FRAMES = 100  # 1s at hop 160 (vocoder upsample product = 160)

model=EEG2Mel.from_pretrained(CKPT).eval().to('cuda')
vocoder=SpeechT5HifiGan.from_pretrained('cvssp/audioldm-m-full', subfolder='vocoder').to('cuda').eval()
ds=NMEDDataset_t(data_path='C:/EEG_To_Music/data/NMED/T', window_size=125, stride=125, subject=None, eeg_psd=True, music_spec=True)

def merged_hifigan(song, n_win=60):
    idxs=[i for i,e in enumerate(ds.eeg) if e['song_name']==song]
    if not idxs: print('not found',song); return
    sub=Counter(ds.eeg[i]['sub'] for i in idxs).most_common(1)[0][0]
    sel=sorted([i for i in idxs if ds.eeg[i]['sub']==sub], key=lambda i: ds.eeg[i]['window_idx'])[:n_win]
    print(f'{song} sub={sub} windows={len(sel)}')
    chunks=[]
    for i in sel:
        it=ds[i]
        eeg_psd=it['eeg_psd'].unsqueeze(0).to('cuda')
        with torch.no_grad():
            mel,_=model.forward_encoder(eeg_psd)        # (1,64,32) in [-1,1]
            mel_db=(mel+1)*(MAX_DB-MIN_DB)/2 + MIN_DB    # log2-dB mel, (1,64,32)
            # time-interpolate 32 -> TARGET_FRAMES to match vocoder hop
            mi=mel_db.unsqueeze(1)                        # (1,1,64,32)
            mi=Fn.interpolate(mi, size=(64,TARGET_FRAMES), mode='bilinear', align_corners=False)
            mi=mi.squeeze(1)                             # (1,64,100)
            audio=vocoder(mi.transpose(1,2)).cpu().numpy()[0]  # vocoder wants (batch, frames, mels)
        chunks.append(audio.astype(np.float32))
    audio=np.concatenate(chunks)
    audio=audio/max(np.abs(audio).max(),1e-6)*0.9
    outp=f'{OUT}/HIFIGAN_{song}_{sub}.wav'
    w.write(outp,16000,audio.astype(np.float32))
    print(f'  -> {os.path.basename(outp)} dur={len(audio)/16000:.1f}s rms={np.sqrt((audio**2).mean()):.3f}')

for song in ['lebanese_blonde','silent_shout']:
    merged_hifigan(song)
print('DONE')
