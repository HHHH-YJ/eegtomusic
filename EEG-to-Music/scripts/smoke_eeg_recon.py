"""Full end-to-end smoke: EEG -> encoder -> Ridge -> AudioLDM -> wav.
Uses diffusers AudioLDMPipeline's CLAP (text_encoder) audio branch for music-feature targets
(the original audioldm .ckpt is Zenodo-only/slow; CLAP audio branch is functionally equivalent)."""
import os, pickle, numpy as np, torch, scipy.io.wavfile as wf
from torch.utils.data import DataLoader, ConcatDataset, Subset
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from tqdm import tqdm
from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t
from eegmusic.models.eeg_encoder import EEGEncoderLn
from diffusers import AudioLDMPipeline
from transformers import ClapModel, ClapFeatureExtractor

DATA='C:/EEG_To_Music/data/NMED'
ALIGN_CKPT='C:/EEG_To_Music/eeg_music_work/results/eeg_music_align_smoke/20-07-2026-17-32-45/pretrained'
EXP='C:/EEG_To_Music/eeg_music_work/experiments'; os.makedirs(EXP, exist_ok=True)
OUT='C:/EEG_To_Music/eeg_music_work/recon_smoke'; os.makedirs(OUT, exist_ok=True)

print("loading pipeline (cached)...")
pipe=AudioLDMPipeline.from_pretrained("cvssp/audioldm-m-full", torch_dtype=torch.float16).to("cuda")
print("loading full CLAP (laion/clap-htsat-unfused) for audio features...")
clap=ClapModel.from_pretrained("laion/clap-htsat-unfused").to('cuda').eval()
fe=ClapFeatureExtractor.from_pretrained("laion/clap-htsat-unfused")

print("loading EEG encoder...")
encoder=EEGEncoderLn.from_pretrained(ALIGN_CKPT).eval().to('cuda')

print("loading data...")
dataset=ConcatDataset([NMEDDataset_h(data_path=f'{DATA}/H',window_size=125,stride=125,subject=None),
                       NMEDDataset_t(data_path=f'{DATA}/T',window_size=125,stride=125,subject=None)])
tr,te=train_test_split(range(len(dataset)),test_size=0.05,random_state=42)
train_loader=DataLoader(Subset(dataset,tr),batch_size=32,shuffle=True,num_workers=0)
val_loader=DataLoader(Subset(dataset,te),batch_size=1,shuffle=False,num_workers=0)

def clap_audio(music_list):
    # music_list: list of 1D float numpy arrays @16kHz; CLAP needs 48kHz
    import torchaudio
    res = torchaudio.transforms.Resample(orig_freq=16000, new_freq=48000)
    padded=[]
    for m in music_list:
        m = m[:16000] if len(m)>=16000 else np.pad(m,(0,16000-len(m)))
        t48 = res(torch.tensor(m, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
        padded.append(t48)
    inp=fe(padded, sampling_rate=48000, return_tensors='pt').input_features.to('cuda')
    with torch.no_grad():
        return clap.get_audio_features(inp).cpu().numpy().astype(np.float32)

print("extracting train features...")
eefs,mufs=[],[]
for b in tqdm(train_loader):
    eeg=b['eeg'].to('cuda')
    with torch.no_grad():
        e=encoder(eeg).last_hidden_state.detach().cpu().numpy()
    m=clap_audio([mm.numpy() for mm in b['music']])
    eefs.append(e); mufs.append(m)
ef=np.concatenate(eefs); mf=np.concatenate(mufs)
print(f"  EEG {ef.shape}  music {mf.shape}")
clf=Ridge(alpha=0.1).fit(ef,mf)
print(f"  Ridge train MSE: {((clf.predict(ef)-mf)**2).mean():.5f}")

print("EEG-conditioned generation...")
n=0
for b in val_loader:
    if n>=3: break
    eeg=b['eeg'].to('cuda'); song=b['song_name'][0]; music=b['music'][0].numpy()
    with torch.no_grad():
        eeg_emb=encoder(eeg).last_hidden_state.detach().cpu().numpy()
    prompt=torch.tensor(clf.predict(eeg_emb)).to('cuda',torch.float16)
    audio=pipe(prompt_embeds=prompt, num_inference_steps=20, audio_length_in_s=2.5, guidance_scale=3.5).audios[0]
    wf.write(f'{OUT}/eeg_{song}_{n}.wav',16000,audio.astype(np.float32))
    wf.write(f'{OUT}/orig_{song}_{n}.wav',16000,music.astype(np.float32))
    print(f"  [{n}] {song}: gen+orig wav saved")
    n+=1
print(f"FULL PIPELINE DONE: {n} EEG-conditioned samples in {OUT}")
