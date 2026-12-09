"""LaBraM 对齐训练（labram env）。CLAP audio emb lazy cache（by global_id）：
第一 epoch 每 batch 首次 forward CLAP 并缓存，之后 epoch 直接查表——省掉重复的 CLAP CPU mel 预处理。"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('WANDB_MODE', 'offline')
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, ConcatDataset
from sklearn.model_selection import train_test_split
from omegaconf import OmegaConf
from eegmusic.datasets.nmed_labram import LaBraMDataset
from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t
from eegmusic.models.labram_encoder import EEGEncoderForLabramAlign


def clip_loss(eeg_emb, audio_emb, logit_scale):
    e = F.normalize(eeg_emb, dim=-1)
    a = F.normalize(audio_emb, dim=-1)
    logits = logit_scale * e @ a.t()
    labels = torch.arange(logits.shape[0], device=eeg_emb.device)
    loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2
    acc = (logits.argmax(-1) == labels).float().mean()
    return loss, acc


def main(cfg):
    torch.manual_seed(cfg.seed)
    ds = []
    hdp = os.path.join(cfg.data_path, 'H', 'data_processed')
    if os.path.isdir(hdp) and any(f.endswith('.mat') for f in os.listdir(hdp)):
        ds.append(LaBraMDataset(NMEDDataset_h, os.path.join(cfg.data_path, 'H'), cfg.window_size, cfg.stride, music_sr=cfg.music_sr))
    ds.append(LaBraMDataset(NMEDDataset_t, os.path.join(cfg.data_path, 'T'), cfg.window_size, cfg.stride, music_sr=cfg.music_sr))
    dataset = ConcatDataset(ds) if len(ds) > 1 else ds[0]
    idx = list(range(len(dataset)))
    tr, te = train_test_split(idx, test_size=cfg.validation_split, random_state=42)
    train_loader = DataLoader(Subset(dataset, tr), batch_size=cfg.batch_size, shuffle=True, num_workers=0, drop_last=True)
    print(f"train {len(tr)} val {len(te)} | batch {cfg.batch_size}", flush=True)

    model = EEGEncoderForLabramAlign(use_clap=cfg.use_clap).cuda()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.learning_rate)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_train_steps * cfg.gradient_accumulation_steps)
    out_dir = os.path.join(cfg.working_dir, 'results', cfg.group_name)
    os.makedirs(out_dir, exist_ok=True)

    clap_cache = {}  # global_id -> CLAP emb (cpu tensor)
    accum = 0
    for epoch in range(999):
        model.train()
        for batch in train_loader:
            eeg = batch['eeg'].cuda()
            music = batch['music'].cuda()
            gids = batch['global_id'].tolist()
            # lazy cache CLAP emb（batch forward 未缓存的样本）
            uncached = [i for i, g in enumerate(gids) if g not in clap_cache]
            if uncached:
                with torch.no_grad():
                    emb_unc = model.forward_whisper(music[uncached]).detach()
                for j, i in enumerate(uncached):
                    clap_cache[gids[i]] = emb_unc[j].cpu()
            clap_emb = torch.stack([clap_cache[g] for g in gids]).cuda()
            # EEG forward + loss（只这部分要 grad）
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                eeg_emb = model.forward_eeg_encoder(eeg)
                loss, acc = clip_loss(eeg_emb, clap_emb, model.logit_scale.exp())
            (loss / cfg.gradient_accumulation_steps).backward()
            accum += 1
            if accum % cfg.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad(); sched.step()
                step = accum // cfg.gradient_accumulation_steps
                if step % 25 == 0:
                    print(f"epoch{epoch} step {step}/{cfg.max_train_steps} loss {loss.item():.4f} acc {acc.item():.4f} cache {len(clap_cache)} lr {sched.get_last_lr()[0]:.2e}", flush=True)
                if step % cfg.save_every == 0 and step > 0:
                    torch.save(model.state_dict(), os.path.join(out_dir, f'model_{step}.pt'))
                if step >= cfg.max_train_steps:
                    break
        if accum // cfg.gradient_accumulation_steps >= cfg.max_train_steps:
            break
    torch.save(model.state_dict(), os.path.join(out_dir, 'model_final.pt'))
    print("DONE", out_dir)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True)
    main(OmegaConf.load(ap.parse_args().config))
