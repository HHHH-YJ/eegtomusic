"""Smoke test: load diffusers AudioLDMPipeline (HF) and generate audio from a text prompt.
Proves AudioLDM generation works on the GPU. Downloads ~3.5GB from HF first time."""
import os, torch, numpy as np, scipy.io.wavfile as wf
from diffusers import AudioLDMPipeline

OUT = "C:/EEG_To_Music/eeg_music_work/recon_smoke"
os.makedirs(OUT, exist_ok=True)

print("loading AudioLDMPipeline cvssp/audioldm-m-full (downloads ~3.5GB from HF)...")
pipe = AudioLDMPipeline.from_pretrained("cvssp/audioldm-m-full", torch_dtype=torch.float16).to("cuda")
print("pipeline loaded. generating text-prompt audio...")
audio = pipe(prompt="electric guitar rock music beat", num_inference_steps=20,
             audio_length_in_s=2.5, guidance_scale=3.5).audios[0]
wf.write(f"{OUT}/text_test.wav", 16000, audio.astype(np.float32))
print(f"SAVED {OUT}/text_test.wav  shape={audio.shape}  range=[{audio.min():.3f},{audio.max():.3f}]")
print("AUDIOLDM GENERATION OK")
