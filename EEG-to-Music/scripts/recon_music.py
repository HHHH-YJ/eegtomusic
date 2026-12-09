"""从 EEG 重建音乐 wav（参数化版本，Task 1）。

--features_dir: generate_eeg_features.py 的输出目录（ridge.joblib 优先，否则用 *_features.npy 重 fit）
--align_ckpt:   align checkpoint（EEG 编码器，读 model.safetensors）
--gen:          audioldm | musicldm  生成器
--out_dir:      wav 输出目录
--n_samples:    生成段数（默认 30）
"""
import argparse
import os
import numpy as np
import torch
import scipy
from torch.utils.data import DataLoader, Subset, ConcatDataset
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
import joblib
from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t
from eegmusic.models.eeg_encoder import EEGEncoderForAlignLn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features_dir', required=True)
    ap.add_argument('--align_ckpt', required=True)
    ap.add_argument('--gen', choices=['audioldm', 'musicldm'], default='audioldm')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--n_samples', type=int, default=30)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- Ridge 映射 ----
    ridge_path = os.path.join(args.features_dir, 'ridge.joblib')
    if os.path.exists(ridge_path):
        clf = joblib.load(ridge_path)
        print('[ridge] loaded', ridge_path)
    else:
        eeg_f = np.load(os.path.join(args.features_dir, 'eeg_features.npy'))
        mus_f = np.load(os.path.join(args.features_dir, 'music_features.npy'))
        clf = Ridge(alpha=0.1)
        clf.fit(eeg_f, mus_f)
        print('[ridge] re-fit from npy')

    # ---- EEG 编码器（读 safetensors，用训练好的投影头）----
    encoder = EEGEncoderForAlignLn.from_pretrained_with_whisper(args.align_ckpt)
    encoder.eval().to('cuda')

    # ---- 生成器 ----
    if args.gen == 'audioldm':
        from diffusers import AudioLDMPipeline
        pipeline = AudioLDMPipeline.from_pretrained('cvssp/audioldm-m-full', torch_dtype=torch.float16).to('cuda')
    else:
        from diffusers import MusicLDMPipeline
        pipeline = MusicLDMPipeline.from_pretrained('cvssp/musicldm', torch_dtype=torch.float16).to('cuda')
    print(f'[gen] {args.gen}')

    # ---- val 数据（test split，与 generate 一致：seed=42, test_size=0.05）----
    data_path = 'C:/EEG_To_Music/data/NMED'
    _hdp = os.path.join(data_path, 'H', 'data_processed')
    _has_h = os.path.isdir(_hdp) and any(f.endswith('.mat') for f in os.listdir(_hdp))
    _ds = []
    if _has_h:
        _ds.append(NMEDDataset_h(data_path=os.path.join(data_path, 'H'), window_size=125, stride=125, subject=None))
    _ds.append(NMEDDataset_t(data_path=os.path.join(data_path, 'T'), window_size=125, stride=125, subject=None))
    dataset = ConcatDataset(_ds) if len(_ds) > 1 else _ds[0]
    indices = list(range(len(dataset)))
    _, test_idx = train_test_split(indices, test_size=0.05, random_state=42)
    val_loader = DataLoader(Subset(dataset, test_idx), batch_size=1, shuffle=False, num_workers=0, drop_last=True)

    for idx, batch in enumerate(val_loader):
        if idx >= args.n_samples:
            break
        eeg = batch['eeg']
        song_id = batch['song_name'][0]
        with torch.no_grad():
            eeg_emb = encoder.forward_eeg_encoder(eeg.to('cuda'), channel_dropout=0.0).cpu().numpy()
        prompt_emb = torch.tensor(clf.predict(eeg_emb)).to('cuda').to(torch.float16)
        audio = pipeline(prompt_embeds=prompt_emb, num_inference_steps=100, audio_length_in_s=2.5, guidance_scale=5.0).audios[0]
        scipy.io.wavfile.write(os.path.join(args.out_dir, f'{song_id}-{idx}_gen.wav'), rate=16000, data=audio)
        scipy.io.wavfile.write(os.path.join(args.out_dir, f'{song_id}-{idx}_orig.wav'), rate=16000, data=batch['music'][0].cpu().numpy())
        print(f'[{idx}] {song_id} generated')


if __name__ == '__main__':
    main()
