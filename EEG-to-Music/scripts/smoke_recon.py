"""Smoke test: reconstruct music from EEG via Ridge + AudioLDM diffusion.
Loads ridge + EEG encoder + AudioLDM pipeline, generates a few .wav samples."""
import os, numpy as np, torch, scipy.io.wavfile, pickle
from torch.utils.data import DataLoader, ConcatDataset, Subset
from sklearn.model_selection import train_test_split
from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t
from eegmusic.models.eeg_encoder import EEGEncoderLn
from diffusers import AudioLDMPipeline

DATA = 'C:/EEG_To_Music/data/NMED'
ALIGN_CKPT = 'C:/EEG_To_Music/eeg_music_work/results/eeg_music_align_smoke/20-07-2026-17-32-45/pretrained'
EXP = 'C:/EEG_To_Music/eeg_music_work/experiments'
OUT = 'C:/EEG_To_Music/eeg_music_work/recon_smoke'
os.makedirs(OUT, exist_ok=True)

print("loading datasets (val split)...")
dataset = ConcatDataset([
    NMEDDataset_h(data_path=f'{DATA}/H', window_size=125, stride=125, subject=None),
    NMEDDataset_t(data_path=f'{DATA}/T', window_size=125, stride=125, subject=None)])
tr, te = train_test_split(range(len(dataset)), test_size=0.05, random_state=42)
val_loader = DataLoader(Subset(dataset, te), batch_size=1, shuffle=False, num_workers=0)

print("loading EEG encoder + ridge...")
encoder = EEGEncoderLn.from_pretrained(ALIGN_CKPT).eval().to('cuda')
clf = pickle.load(open(f'{EXP}/ridge.pkl', 'rb'))

print("loading AudioLDMPipeline (cvssp/audioldm-m-full)...")
pipeline = AudioLDMPipeline.from_pretrained("cvssp/audioldm-m-full", torch_dtype=torch.float16).to("cuda")

print("generating...")
n = 0
for b in val_loader:
    if n >= 3:
        break
    eeg = b['eeg'].to('cuda'); music = b['music']; song = b['song_name'][0]
    with torch.no_grad():
        eeg_emb = encoder(eeg).last_hidden_state.detach().cpu().numpy()
        prompt = torch.tensor(clf.predict(eeg_emb)).to('cuda')
    try:
        audio = pipeline(prompt_embeds=prompt, num_inference_steps=20,
                         audio_length_in_s=2.5, guidance_scale=5.0).audios[0]
    except Exception as e:
        print(f"  gen attempt1 failed ({e}); retrying with shape/dtype adjust")
        prompt = prompt.reshape(1, 1, -1).to(torch.float16)
        audio = pipeline(prompt_embeds=prompt, num_inference_steps=20,
                         audio_length_in_s=2.5, guidance_scale=5.0).audios[0]
    scipy.io.wavfile.write(f'{OUT}/{song}_{n}_gen.wav', rate=16000, data=audio.astype(np.float32))
    scipy.io.wavfile.write(f'{OUT}/{song}_{n}_orig.wav', rate=16000, data=music[0].cpu().numpy().astype(np.float32))
    print(f"  [{n}] {song}: wrote gen+orig wav")
    n += 1
print(f"DONE: generated {n} samples in {OUT}")
