"""GradCache align: 模拟 batch 500（chunk micro 64），单 GPU，去 accelerate。
GradCache 缓存 EEG/Whisper embedding（micro chunk），大 batch InfoNCE，解决 batch 128 负样本少。"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('WANDB_MODE', 'offline')
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, ConcatDataset
from sklearn.model_selection import train_test_split
from omegaconf import OmegaConf
from grad_cache import GradCache
from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t
from eegmusic.models.eeg_encoder import EEGEncoderForAlignLn


class EEGWrapper(nn.Module):
    """包装 EEG encoder：forward(eeg) → aligned_space embedding。"""
    def __init__(self, enc):
        super().__init__()
        self.enc = enc
    def forward(self, eeg):
        return self.enc.forward_eeg_encoder(eeg)


class AudioWrapper(nn.Module):
    """包装 Whisper：forward(music) → audio embedding（含 preprocess）。"""
    def __init__(self, enc):
        super().__init__()
        self.enc = enc
    def forward(self, music):
        return self.enc.forward_whisper(music)


def main(cfg):
    torch.manual_seed(cfg.seed)
    ds = []
    hdp = os.path.join(cfg.data_path, 'H', 'data_processed')
    if os.path.isdir(hdp) and any(f.endswith('.mat') for f in os.listdir(hdp)):
        ds.append(NMEDDataset_h(data_path=os.path.join(cfg.data_path, 'H'), window_size=125, stride=125, subject=None, music_sr=16000))
    ds.append(NMEDDataset_t(data_path=os.path.join(cfg.data_path, 'T'), window_size=125, stride=125, subject=None, music_sr=16000))
    dataset = ConcatDataset(ds) if len(ds) > 1 else ds[0]
    idx = list(range(len(dataset)))
    tr, te = train_test_split(idx, test_size=0.05, random_state=42)
    train_loader = DataLoader(Subset(dataset, tr), batch_size=cfg.batch_size, shuffle=True, num_workers=0, drop_last=True)
    print(f"train {len(tr)} | batch {cfg.batch_size} (GradCache chunk {cfg.chunk})", flush=True)

    model = EEGEncoderForAlignLn.from_pretrained(cfg.pretrain_model_path).cuda()
    eeg_wrapper = EEGWrapper(model)
    audio_wrapper = AudioWrapper(model)

    logit_scale = model.logit_scale  # 闭包引用（trainable）
    def infonce(eeg_emb, audio_emb):
        ls = logit_scale.exp()
        e = F.normalize(eeg_emb, dim=-1)
        a = F.normalize(audio_emb, dim=-1)
        logits = ls * e @ a.t()
        labels = torch.arange(logits.shape[0], device=eeg_emb.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2

    gc = GradCache(models=[eeg_wrapper, audio_wrapper], chunk_sizes=[cfg.chunk, cfg.chunk],
                   loss_fn=infonce, get_rep_fn=lambda x: x)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.learning_rate)
    out_dir = os.path.join(cfg.working_dir, 'results', cfg.group_name)
    os.makedirs(out_dir, exist_ok=True)

    step = 0
    for epoch in range(999):
        model.train()
        for batch in train_loader:
            eeg = batch['eeg'].cuda()
            music = batch['music'].cuda()
            loss = gc(eeg, music)  # GradCache cache_step: forward(chunk) + cache + loss + backward
            opt.step()
            opt.zero_grad()
            if step % 25 == 0:
                print(f"epoch{epoch} step {step}/{cfg.max_train_steps} loss {loss.item():.4f}", flush=True)
            if step % 1000 == 0 and step > 0:
                torch.save(model.state_dict(), os.path.join(out_dir, f'model_{step}.pt'))
            step += 1
            if step >= cfg.max_train_steps:
                break
        if step >= cfg.max_train_steps:
            break
    torch.save(model.state_dict(), os.path.join(out_dir, 'model_final.pt'))
    print("DONE", out_dir)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True)
    main(OmegaConf.load(ap.parse_args().config))
