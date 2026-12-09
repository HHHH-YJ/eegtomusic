"""EEGEncoderForLabramAlign: LaBraM 预训练底座 + StatHead 投影 + CLIP 对齐 loss。

EEG 输入 [B,125,1875]@125Hz → Resample 200Hz [B,125,3000] → InterpolatedLaBraM → [B,200]
→ StatHead → aligned_space [B,512] → 与音频 embedding 做 InfoNCE。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as TT
from braindecode.models import InterpolatedLaBraM
from .stat_model import StatHead
from .whisper import WhisperEncoder, CLAPEncoder
from .common import ModelOutput
from ..datasets.nmed_labram import CHS_INFO_125


class EEGEncoderForLabramAlign(nn.Module):
    def __init__(self, use_clap=True, aligned_space_dim=512, freeze_backbone=False):
        super().__init__()
        self.resampler = TT.Resample(orig_freq=125, new_freq=200)
        # LaBraM 预训练底座 + EGI 125 通道插值
        self.backbone = InterpolatedLaBraM.from_pretrained(
            "braindecode/labram-pretrained",
            chs_info=CHS_INFO_125, n_times=3000, sfreq=200, n_chans=125,
            input_window_seconds=15.0, interpolation_mode='always',
        )
        if freeze_backbone:
            self.backbone.requires_grad_(False)
        emb = 200  # LaBraM embed_dim
        self.aligned_space_proj = nn.Linear(emb, aligned_space_dim)  # LaBraM mean-pool [B,200]，用 Linear（StatHead 需 seq 维度）
        self.out_norm_aligned_space = nn.LayerNorm(aligned_space_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.log(torch.tensor(1 / 0.07)))
        self.use_clap = use_clap
        if use_clap:
            self.whisper = CLAPEncoder(aligned_space_dim=aligned_space_dim)
        else:
            self.whisper = WhisperEncoder(model_name='openai/whisper-base', aligned_space_dim=aligned_space_dim)
        self.whisper.requires_grad_(False)  # 全冻结（含 aligned_space_proj），使 CLAP emb 可缓存

    def forward_eeg_encoder(self, eeg, channel_dropout=0.0):
        x = self.resampler(eeg)            # [B,125,3000] @200Hz
        x = self.backbone(x)               # [B,200] mean-pool
        aligned = self.out_norm_aligned_space(self.aligned_space_proj(x))
        return aligned

    def forward(self, eeg, music, music_preprocessed=None, channel_dropout=0.0):
        eeg_features = self.forward_eeg_encoder(eeg, channel_dropout)
        if music_preprocessed is not None:
            audio_features = self.whisper(music_preprocessed)
        else:
            audio_features = self.forward_whisper(music)
        logit_scale = self.logit_scale.exp()
        e = F.normalize(eeg_features, dim=-1)
        a = F.normalize(audio_features, dim=-1)
        logits = logit_scale * e @ a.t()
        labels = torch.arange(logits.shape[0], device=eeg.device)
        loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2
        with torch.no_grad():
            acc = (logits.argmax(-1) == labels).float().mean()
        return ModelOutput(loss=loss, acc=acc)

    def forward_whisper(self, x):
        inp = self.whisper.preprocess(x).to(x.device)
        return self.whisper(inp)
