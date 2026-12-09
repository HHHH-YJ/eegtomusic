"""[MY ADDITION - not part of the original repo]
EEG2MelTemporal: the SAME regression idea as the original EEG2Mel (eeg2mel.py) — map EEG to a
mel-spectrogram and vocode it — BUT the input is the RAW time-domain EEG (channels x time)
instead of the power-spectral-density (eeg_psd), which contains no timing information.

Why: the original EEG2Mel inputs EEG power-spectrum (time-averaged) so it cannot recover
melody/rhythm timing. Feeding raw EEG (with its time axis) lets the model see *when* things
happen, which is necessary to reconstruct melody.

The conv encoder architecture, the MSE loss, and the Griffin-Lim vocoder (to_wave) are kept
identical to the original EEG2Mel; only the input modality and the resulting flatten dimension
(115200 for 125x125 input) are changed.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel, PretrainedConfig
import torchaudio
from .common import ModelOutput


class EEG2MelTemporalConfig(PretrainedConfig):
    def __init__(self, **kwargs):
        super(EEG2MelTemporalConfig, self).__init__(**kwargs)
        self.spec_shape = kwargs.get("spec_shape", (64, 32))
        self.eeg_shape = kwargs.get("eeg_shape", (125, 125))  # (num_channels, time_samples)


class EEG2MelTemporal(PreTrainedModel):
    config_class = EEG2MelTemporalConfig

    def __init__(self, config: EEG2MelTemporalConfig):
        super(EEG2MelTemporal, self).__init__(config)
        self.MIN_DB = -70
        self.MAX_DB = 14
        self.spec_shape = config.spec_shape
        # identical conv stack to original EEG2Mel; input is (B,1,125,125)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=4, stride=1, padding=1), nn.ReLU(), nn.BatchNorm2d(8), nn.Dropout(0.1),
            nn.Conv2d(8, 16, kernel_size=4, stride=1, padding=1), nn.ReLU(), nn.BatchNorm2d(16), nn.Dropout(0.1),
            nn.Conv2d(16, 32, kernel_size=4, stride=1, padding=1), nn.ReLU(), nn.BatchNorm2d(32), nn.Dropout(0.1),
            nn.Conv2d(32, 64, kernel_size=4, stride=1, padding=1), nn.ReLU(), nn.BatchNorm2d(64), nn.Dropout(0.1),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), nn.ReLU(), nn.BatchNorm2d(128),
        )
        self.flatten = nn.Sequential(nn.MaxPool2d(kernel_size=2), nn.BatchNorm2d(128), nn.Flatten())
        # (B,1,125,125) -> conv5 out (60,60) -> maxpool (30,30) -> 128*30*30 = 115200
        self.linear = nn.Sequential(
            nn.Linear(115200, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.1),
            nn.Linear(128, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.1),
            nn.Linear(128, self.spec_shape[0] * self.spec_shape[1]),
        )
        # vocoder (same as original EEG2Mel)
        self.inverse_mel_transform = torchaudio.transforms.InverseMelScale(
            n_stft=1024 // 2 + 1, n_mels=64, sample_rate=16000)
        self.griffin_lim_transform = torchaudio.transforms.GriffinLim(n_fft=1024)

    def forward_encoder(self, eeg):
        # eeg: (batch_size, 125, 125) raw time-domain EEG (channels x time)
        x = self.encoder(eeg[:, None, :, :])
        x = self.flatten(x)
        x = self.linear(x).reshape(x.size(0), *self.spec_shape)
        return x

    @torch.no_grad()
    def to_wave(self, mel_spec):
        mel_spec = mel_spec.clamp(-1, 1)
        mel_spec = (mel_spec + 1) * (self.MAX_DB - self.MIN_DB) / 2 + self.MIN_DB
        mel_spec = 2 ** mel_spec
        return self.griffin_lim_transform(self.inverse_mel_transform(mel_spec))

    @torch.no_grad()
    def generate_wave(self, eeg, music_spec=None):
        return self.to_wave(self.forward_encoder(eeg))

    def forward(self, eeg, music_spec):
        pred = self.forward_encoder(eeg)
        return ModelOutput(loss=F.mse_loss(pred, music_spec), hidden_states=pred)
