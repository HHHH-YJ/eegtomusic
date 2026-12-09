import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticNMEDDataset(Dataset):
    """Loads pre-generated synthetic EEG paired with REAL music waveforms.

    Returns dicts identical in structure to NMEDDataset so align.py can
    ConcatDataset it with real data unchanged. Music is never synthesized --
    each synthetic EEG is paired with the real waveform of its conditioning
    sample."""

    def __init__(self, npz_path, audio_preprocessor=None, global_crop_scale=1.0):
        d = np.load(npz_path, allow_pickle=True)
        self.eeg = d["eeg"]                    # (M,125,125) float32
        self.music_audio = d["music_audio"]    # (M,) object: 1D float32 waveforms
        self.song_name = list(d["song_name"])
        self.sub = list(d["sub"])
        self.song_id = list(d["song_id"])
        self.audio_preprocessor = audio_preprocessor
        self.global_crop_scale = global_crop_scale

    def __len__(self):
        return len(self.eeg)

    def __getitem__(self, idx):
        data = {
            "eeg": torch.FloatTensor(self.eeg[idx]),
            "music": self.music_audio[idx],
            "song_id": self.song_id[idx],
            "song_name": self.song_name[idx],
            "sub": self.sub[idx],
            "global_id": idx,
            "window_idx": 0,
        }
        if self.audio_preprocessor is not None and self.global_crop_scale is not None:
            data["music_preprocessed_global"] = self.audio_preprocessor(
                data["music"], self.global_crop_scale, 0.0)
        return data
