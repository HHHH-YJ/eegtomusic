"""LaBraMDataset: 15 秒窗口 EEG + 对应音频 + EGI chs_info（给 InterpolatedLaBraM）。

基于 nmed.py 的 NMEDDataset（复用 window_generator/SONG2ID/music 加载），
window_size=1875（15s @125Hz）。EEG 返回 125Hz（encoder 内部重采样 200Hz）。
EGI GSN-HydroCel-129 montage 的 125 通道 chs_info（坐标插值到 LaBraM 规范通道）。
"""
import os
import mne
import torch
from torch.utils.data import Dataset
from eegmusic.datasets.nmed import convert_sr

# EGI GSN-HydroCel-129 montage → 125 通道 chs_info（全局缓存）
_MONTAGE = mne.channels.make_standard_montage('GSN-HydroCel-129')
_CH_NAMES_125 = _MONTAGE.ch_names[:125]
_INFO = mne.create_info(_CH_NAMES_125, sfreq=200, ch_types='eeg')
_INFO.set_montage(_MONTAGE)
CHS_INFO_125 = _INFO['chs']  # list of dict(ch_name, loc[3])


class LaBraMDataset(Dataset):
    """15 秒窗口 NMED-T/H。返回 eeg[125,1875]@125Hz + music[15s] + chs_info + song_name。"""

    def __init__(self, base_dataset_cls, data_path, window_size=1875, stride=1875,
                 subject=None, music_sr=48000):
        # 复用 NMEDDataset 的 EEG/music 加载（按 window_size 切窗口）
        tmp = base_dataset_cls(
            data_path=data_path, window_size=window_size, stride=stride,
            subject=subject, music_sr=music_sr)
        self.music = tmp.music            # list of {audio, song_id, song_name}
        self.eeg = tmp.eeg                # list of eeg_info（已按 1875 切窗口）
        self.EEG_SR = 125
        self.MUSIC_SR = music_sr

    def __len__(self):
        return len(self.eeg)

    def __getitem__(self, idx):
        info = self.eeg[idx]
        d = info['eeg']                       # loadmat dict
        song_id = info['song_id']
        repeat_id = info.get('repeat_id')
        eeg_data = d[f'data{song_id}_{repeat_id}'] if repeat_id is not None else d[f'data{song_id}']
        eeg = eeg_data[:, info['eeg_start']:info['eeg_end'], info['sub_idx']]  # [125, 1875]
        # 逐通道 z-score（与原 NMEDDataset 一致）
        eeg = (eeg - eeg.mean(axis=1, keepdims=True)) / (eeg.std(axis=1, keepdims=True) + 1e-6)
        # 对应音频段
        song_name = info['song_name']
        music = [m['audio'] for m in self.music if m['song_name'] == song_name][0]
        mu_start = convert_sr(info['eeg_start'], self.EEG_SR, self.MUSIC_SR)
        mu_end = convert_sr(info['eeg_end'], self.EEG_SR, self.MUSIC_SR)
        mu_end = min(mu_end, len(music))
        music_seg = music[mu_start:mu_end]
        # pad 若不足（边界窗口）
        target_len = convert_sr(info['eeg_end'] - info['eeg_start'], self.EEG_SR, self.MUSIC_SR)
        if len(music_seg) < target_len:
            music_seg = __import__('numpy').pad(music_seg, (0, target_len - len(music_seg)))
        return {
            'eeg': torch.FloatTensor(eeg),
            'music': torch.FloatTensor(music_seg),
            'chs_info': CHS_INFO_125,
            'song_name': song_name,
            'song_id': song_id,
            'global_id': idx,
        }
