"""[MY ADDITION] Generate audio from the EEG2MelTemporal model (raw-EEG input) via HiFi-GAN.
Produces, per song: TEMPORAL_PRED (brain reconstruction) and TEMPORAL_GT (real-mel reference).
Uses EEG2MelTemporal.forward_encoder (my model) + SpeechT5HifiGan vocoder; concat logic added."""
import torch, numpy as np, scipy.io.wavfile as w, os
import torch.nn.functional as Fn
from collections import Counter
from eegmusic.datasets.nmed import NMEDDataset_t
from eegmusic.models.eeg2mel_temporal import EEG2MelTemporal
from transformers import SpeechT5HifiGan

CKPT = 'C:/EEG_To_Music/eeg_music_work/results/eeg2mel_temporal_real_t/22-07-2026-12-52-28/pretrained'  # set after train
OUT = 'C:/EEG_To_Music/eeg_music_work/results/recon/songs/eeg2mel'
MIN_DB, MAX_DB = -70.0, 14.0
TF = 100
N_WIN = 60

model = EEG2MelTemporal.from_pretrained(CKPT).eval().to('cuda')
vocoder = SpeechT5HifiGan.from_pretrained('cvssp/audioldm-m-full', subfolder='vocoder').to('cuda').eval()
ds = NMEDDataset_t(data_path='C:/EEG_To_Music/data/NMED/T', window_size=125, stride=125, subject=None, eeg_psd=False, music_spec=True)

def to_db(m): return (m+1)*(MAX_DB-MIN_DB)/2 + MIN_DB

def vocode_seq(mel01_list):
    chunks=[]
    for m in mel01_list:
        m_db = to_db(m)
        mi = m_db.unsqueeze(0).unsqueeze(0).to('cuda')
        mi = Fn.interpolate(mi, size=(64,TF), mode='bilinear', align_corners=False).squeeze(1)
        with torch.no_grad():
            a = vocoder(mi.transpose(1,2)).cpu().numpy()[0]
        chunks.append(a.astype(np.float32))
    return np.concatenate(chunks)

def norm(audio):
    return audio/max(np.abs(audio).max(),1e-6)*0.9

for song in ['first_fires','lebanese_blonde','silent_shout']:
    idxs=[i for i,e in enumerate(ds.eeg) if e['song_name']==song]
    if not idxs: continue
    sub=Counter(ds.eeg[i]['sub'] for i in idxs).most_common(1)[0][0]
    sel=sorted([i for i in idxs if ds.eeg[i]['sub']==sub], key=lambda i: ds.eeg[i]['window_idx'])[:N_WIN]
    pred=[]; gt=[]
    for i in sel:
        it=ds[i]
        with torch.no_grad():
            p = model.forward_encoder(it['eeg'].unsqueeze(0).to('cuda')).squeeze(0)
        pred.append(p.cpu())
        gt.append(it['music_spec'])
    a_pred = norm(vocode_seq(pred)); a_gt = norm(vocode_seq(gt))
    w.write(f'{OUT}/TEMPORAL_PRED_{song}_{sub}.wav', 16000, a_pred.astype(np.float32))
    w.write(f'{OUT}/TEMPORAL_GT_{song}_{sub}.wav',   16000, a_gt.astype(np.float32))
    print(f'{song} sub={sub}: saved PRED+GT  pred_rms={np.sqrt((a_pred**2).mean()):.3f} gt_rms={np.sqrt((a_gt**2).mean()):.3f}')
print('DONE')
