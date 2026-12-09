"""提取 EEG 特征 + 音乐特征，拟合 Ridge 映射 EEG→音频嵌入空间。

参数化版本（Task 1）：--align_ckpt / --out_dir / --gen {audioldm,clap}
- audioldm: ridge 目标 = AudioLDM-m-full 的 cond_stage_model（baseline 原配置）
- clap:     ridge 目标 = laion/clap-htsat-unfused（与 CLAP 对齐 / MusicLDM 同空间）

加载用 EEGEncoderForAlignLn.from_pretrained_with_whisper（读 model.safetensors），
EEG 特征取 forward_eeg_encoder()（用训练好的 StatHead 投影头）。
"""
import argparse
import os
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, ConcatDataset
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
import joblib
from tqdm import tqdm
from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t
from eegmusic.models.eeg_encoder import EEGEncoderForAlignLn


def build_audio_embedder(gen):
    """返回 (audio_embed_fn, music_sr)。audio_embed_fn(music_tensor[B,T]) -> np[B, D]"""
    if gen == 'audioldm':
        from audioldm import build_model
        pipe = build_model(model_name="audioldm-m-full")
        am = pipe.cond_stage_model.eval().to('cuda')
        am.embed_mode = 'audio'
        am.unconditional_prob = 0.0

        def fn(music):  # music: [B, T] @16kHz
            m = (music - music.mean(dim=1, keepdim=True)) / (torch.max(torch.abs(music), dim=1, keepdim=True).values + 1e-6)
            m = m * 0.5
            return am(m.to('cuda')).detach().cpu().numpy()[:, 0]
        return fn, 16000
    else:  # clap = laion/clap-htsat-unfused
        from transformers import ClapModel, AutoProcessor
        clap = ClapModel.from_pretrained('laion/clap-htsat-unfused').eval().to('cuda')
        proc = AutoProcessor.from_pretrained('laion/clap-htsat-unfused')

        def fn(music):  # music: [B, T] @48kHz
            inp = proc(audios=music.cpu().numpy(), return_tensors="pt", sampling_rate=48000).input_features.to('cuda')
            return clap.get_audio_features(input_features=inp).detach().cpu().numpy()
        return fn, 48000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--align_ckpt', required=True, help='align 阶段输出的 pretrained/ 目录')
    ap.add_argument('--out_dir', required=True, help='存放 eeg/music_features.npy 与 ridge.joblib')
    ap.add_argument('--gen', choices=['audioldm', 'clap'], default='audioldm', help='ridge 目标的音频嵌入空间')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    audio_embed, music_sr = build_audio_embedder(args.gen)
    print(f"[gen={args.gen}] music_sr={music_sr}")

    # ---- 数据集（条件包含 H）----
    data_path = 'C:/EEG_To_Music/data/NMED'
    _hdp = os.path.join(data_path, 'H', 'data_processed')
    _has_h = os.path.isdir(_hdp) and any(f.endswith('.mat') for f in os.listdir(_hdp))
    _ds = []
    if _has_h:
        _ds.append(NMEDDataset_h(data_path=os.path.join(data_path, 'H'), window_size=125, stride=125, subject=None, music_sr=music_sr))
    _ds.append(NMEDDataset_t(data_path=os.path.join(data_path, 'T'), window_size=125, stride=125, subject=None, music_sr=music_sr))
    dataset = ConcatDataset(_ds) if len(_ds) > 1 else _ds[0]

    indices = list(range(len(dataset)))
    train_idx, test_idx = train_test_split(indices, test_size=0.05, random_state=42)
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=100, shuffle=True, pin_memory=False, num_workers=0)
    val_loader = DataLoader(Subset(dataset, test_idx), batch_size=100, shuffle=False, pin_memory=False, num_workers=0)

    # ---- EEG 编码器（读 safetensors，用训练好的投影头）----
    encoder = EEGEncoderForAlignLn.from_pretrained_with_whisper(args.align_ckpt)
    encoder.eval().to('cuda')

    def extract(loader):
        ef, mf = [], []
        for batch in tqdm(loader):
            eeg = batch['eeg']
            music = batch['music']
            with torch.no_grad():
                eeg_f = encoder.forward_eeg_encoder(eeg.to('cuda'), channel_dropout=0.0).detach().cpu().numpy()
                mus_f = audio_embed(music)
            ef.append(eeg_f)
            mf.append(mus_f)
        return np.concatenate(ef, 0), np.concatenate(mf, 0)

    eeg_tr, mus_tr = extract(train_loader)
    np.save(os.path.join(args.out_dir, 'eeg_features.npy'), eeg_tr)
    np.save(os.path.join(args.out_dir, 'music_features.npy'), mus_tr)

    clf = Ridge(alpha=0.1)
    clf.fit(eeg_tr, mus_tr)
    print('train MSE:', float(((clf.predict(eeg_tr) - mus_tr) ** 2).mean()))

    eeg_val, mus_val = extract(val_loader)
    print('val MSE:', float(((clf.predict(eeg_val) - mus_val) ** 2).mean()))

    joblib.dump(clf, os.path.join(args.out_dir, 'ridge.joblib'))
    print('saved to', args.out_dir)


if __name__ == '__main__':
    main()
