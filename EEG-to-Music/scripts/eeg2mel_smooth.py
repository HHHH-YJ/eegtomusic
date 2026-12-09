"""Denoise the PREDICTED mel (median + gaussian 2D filter) before HiFi-GAN vocoding,
to close the noise gap between predicted-mel and ground-truth-mel audio.
Original EEG2Mel.forward_encoder + HiFi-GAN vocoder; the smoothing filter is added by us."""
import torch, numpy as np, scipy.io.wavfile as w, os
import torch.nn.functional as Fn
from scipy.ndimage import median_filter, gaussian_filter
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

pred01=[]
for i in sel:
    it=ds[i]
    with torch.no_grad():
        p,_=model.forward_encoder(it['eeg_psd'].unsqueeze(0).to('cuda'))
    pred01.append(p.squeeze(0))

def smooth_db(m_db_np, med=3, sig=(1.0,1.0)):
    m=median_filter(m_db_np, size=med)
    m=gaussian_filter(m, sigma=sig)
    return m

def vocode(mel01_list, smooth=False, label=''):
    chunks=[]
    for m in mel01_list:
        m_db=to_db(m).cpu().numpy()            # (64,32)
        if smooth:
            m_db=smooth_db(m_db)
        mi=torch.from_numpy(m_db).float().unsqueeze(0).unsqueeze(0).to('cuda')
        mi=Fn.interpolate(mi,size=(64,TF),mode='bilinear',align_corners=False).squeeze(1)
        with torch.no_grad():
            a=vocoder(mi.transpose(1,2)).cpu().numpy()[0]
        chunks.append(a.astype(np.float32))
    audio=np.concatenate(chunks)
    audio=audio/max(np.abs(audio).max(),1e-6)*0.9
    outp=f'{OUT}/{label}.wav'
    w.write(outp,16000,audio.astype(np.float32))
    print(f'  {label}.wav rms={np.sqrt((audio**2).mean()):.3f}')

vocode(pred01, smooth=False, label='DIAG_firstfires_HIFIGAN_PRED')          # raw pred (reference)
vocode(pred01, smooth=True,  label='DIAG_firstfires_HIFIGAN_PRED_SMOOTH')   # denoised pred
print('DONE')
