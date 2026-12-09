"""Diagnostic for first_fires: vocode PREDICTED mel vs GROUND-TRUTH mel (HiFi-GAN + Griffin-Lim).
Locates the source of noise. Original EEG2Mel.forward_encoder / to_wave used; comparison added."""
import torch, numpy as np, scipy.io.wavfile as w, os
import torch.nn.functional as Fn
from collections import Counter
from eegmusic.datasets.nmed import NMEDDataset_t
from eegmusic.models.eeg2mel import EEG2Mel
from transformers import SpeechT5HifiGan

CKPT='C:/EEG_To_Music/eeg_music_work/results/eeg2mel_real_t/22-07-2026-10-41-44/pretrained'
OUT='C:/EEG_To_Music/eeg_music_work/results/recon/songs/eeg2mel'
MIN_DB, MAX_DB = -70.0, 14.0
TF = 100
song='first_fires'; n_win=60

model=EEG2Mel.from_pretrained(CKPT).eval().to('cuda')
vocoder=SpeechT5HifiGan.from_pretrained('cvssp/audioldm-m-full', subfolder='vocoder').to('cuda').eval()
ds=NMEDDataset_t(data_path='C:/EEG_To_Music/data/NMED/T', window_size=125, stride=125, subject=None, eeg_psd=True, music_spec=True)

idxs=[i for i,e in enumerate(ds.eeg) if e['song_name']==song]
sub=Counter(ds.eeg[i]['sub'] for i in idxs).most_common(1)[0][0]
sel=sorted([i for i in idxs if ds.eeg[i]['sub']==sub], key=lambda i: ds.eeg[i]['window_idx'])[:n_win]
print(f'{song} sub={sub} windows={len(sel)}')

def to_db(mel01):
    return (mel01+1)*(MAX_DB-MIN_DB)/2 + MIN_DB

pred01=[]; gt01=[]
for i in sel:
    it=ds[i]
    with torch.no_grad():
        p,_=model.forward_encoder(it['eeg_psd'].unsqueeze(0).to('cuda'))  # (1,64,32) [-1,1] on cuda
    pred01.append(p.squeeze(0))
    gt01.append(it['music_spec'].to('cuda'))

def hifigan(mel01_list):  # [-1,1] mels (on cuda) -> audio
    chunks=[]
    for m in mel01_list:
        m_db=to_db(m)
        mi=m_db.unsqueeze(0).unsqueeze(0)
        mi=Fn.interpolate(mi,size=(64,TF),mode='bilinear',align_corners=False).squeeze(1) # (1,64,100)
        with torch.no_grad():
            a=vocoder(mi.transpose(1,2)).cpu().numpy()[0]
        chunks.append(a.astype(np.float32))
    return np.concatenate(chunks)

def griffin(mel01_list):  # [-1,1] mels (on cuda) -> audio via original to_wave
    chunks=[]
    for m in mel01_list:
        with torch.no_grad():
            a=model.to_wave(m.unsqueeze(0)).cpu().numpy()[0]
        chunks.append(a.astype(np.float32))
    return np.concatenate(chunks)

def norm_save(audio,name):
    audio=audio/max(np.abs(audio).max(),1e-6)*0.9
    w.write(f'{OUT}/{name}.wav',16000,audio.astype(np.float32))
    print(f'  {name}.wav rms={np.sqrt((audio**2).mean()):.3f}')

norm_save(hifigan(pred01), 'DIAG_firstfires_HIFIGAN_PRED')
norm_save(hifigan(gt01),   'DIAG_firstfires_HIFIGAN_GT')
norm_save(griffin(gt01),   'DIAG_firstfires_GRIFFIN_GT')
print('DONE')
