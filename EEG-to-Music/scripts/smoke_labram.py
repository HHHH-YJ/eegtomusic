"""LaBraM 集成 smoke：验证 InterpolatedLaBraM + EGI 125 通道 + from_pretrained + forward。
NMED-T 是 EGI GES300（GSN-HydroCel，E1-E128），125 通道 montage。
用 MNE 的 GSN-HydroCel-129 montage 提供 chs_info（3D 坐标），InterpolatedLaBraM 插值到 LaBraM 规范通道。
"""
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_OFFLINE'] = '0'  # 首次要下载 LaBraM 权重
import torch
import mne
from braindecode.models import InterpolatedLaBraM

# ---- EGI GSN-HydroCel-129 montage → 125 通道 chs_info ----
montage = mne.channels.make_standard_montage('GSN-HydroCel-129')
ch_names_125 = montage.ch_names[:125]  # 取前 125（NMED-T 125 通道子集；精确映射后续核对 raw chanlocs）
info = mne.create_info(ch_names_125, sfreq=200, ch_types='eeg')
info.set_montage(montage)
chs_info = info['chs']
print(f"chs_info: {len(chs_info)} channels, sample[0]={chs_info[0]['ch_name']} loc[:3]={chs_info[0]['loc'][:3]}")

# ---- 加载 LaBraM 预训练 + InterpolatedLaBraM（EGI 通道插值）----
print("loading InterpolatedLaBraM from braindecode/labram-pretrained ...")
model = InterpolatedLaBraM.from_pretrained(
    "braindecode/labram-pretrained",
    chs_info=chs_info,
    n_times=3000,         # LaBraM-pretrained config 确认: n_times=3000
    sfreq=200,
    n_chans=125,
    input_window_seconds=15.0,
    # 其余用 default: patch_size=200, embed_dim=200, num_layers=12, num_heads=10(head_dim=20), mlp_ratio=4
    interpolation_mode='always',
)
model.eval()

# ---- forward ----
x = torch.randn(2, 125, 3000)  # [B, 125 ch, 3000 time] @200Hz = 15s (match LaBraM n_times)
with torch.no_grad():
    emb = model(x)  # InterpolatedLaBraM.forward 自动处理 EGI→规范通道插值 + input_chans
print("embedding shape:", tuple(emb.shape))
print("SMOKE LABRAM OK")
