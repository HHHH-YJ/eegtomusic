import torch
import torch.nn as nn


class ConditionalVAE(nn.Module):
    """Music+subject-conditioned VAE generating 1x125x125 EEG windows.

    Adapted from Concept2Brain (Santos-Mayo et al., Nat Commun 2026) ConditionalVAE,
    resized from 1x129x750 to 1x125x125 and simplified to single GPU.
    Condition c = [music(512) | subject_onehot(68)] = 580 dims; the first
    `music_cond_dim` dims can be zeroed via `zero_music_cond` for the
    subject-only control experiment.
    """

    def __init__(self, eeg_shape=(125, 125), cond_dim=580, latent_dim=256, music_cond_dim=512):
        super().__init__()
        self.eeg_shape = eeg_shape
        self.cond_dim = cond_dim
        self.latent_dim = latent_dim
        self.music_cond_dim = music_cond_dim
        h0, w0 = eeg_shape                                   # 125, 125
        # encoder: 3x stride-2 convs -> 63 -> 32 -> 16
        self.conv1 = nn.Conv2d(1, 32, 3, stride=2, padding=1)     # ->32x63x63
        self.conv2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)    # ->64x32x32
        self.conv3 = nn.Conv2d(64, 128, 3, stride=2, padding=1)   # ->128x16x16
        h3, w3 = (h0 + 1) // 2, (w0 + 1) // 2                     # 63
        h3, w3 = (h3 + 1) // 2, (w3 + 1) // 2                     # 32
        h3, w3 = (h3 + 1) // 2, (w3 + 1) // 2                     # 16
        self.enc_hw = (h3, w3)
        self.flat_dim = 128 * h3 * w3                             # 32768
        self.fc_mu = nn.Linear(self.flat_dim + cond_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flat_dim + cond_dim, latent_dim)
        self.fc_decode = nn.Linear(latent_dim + cond_dim, self.flat_dim)
        self.deconv1 = nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1)
        self.deconv2 = nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1)
        self.deconv3 = nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1)

    @staticmethod
    def zero_music_cond(c):
        """Control-experiment switch: zero the music dims, keep subject one-hot."""
        cz = c.clone()
        cz[:, :512] = 0.0
        return cz

    def encode(self, x, c):
        h = torch.relu(self.conv1(x))
        h = torch.relu(self.conv2(h))
        h = torch.relu(self.conv3(h))
        h = h.view(h.size(0), -1)
        hc = torch.cat([h, c], dim=1)
        return self.fc_mu(hc), self.fc_logvar(hc)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z, c):
        zc = torch.cat([z, c], dim=1)
        h = torch.relu(self.fc_decode(zc)).view(z.size(0), 128, *self.enc_hw)
        h = torch.relu(self.deconv1(h))
        h = torch.relu(self.deconv2(h))
        h = self.deconv3(h)
        return h[:, :, :self.eeg_shape[0], :self.eeg_shape[1]]   # crop 128->125

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        return {"recon": self.decode(z, c), "mu": mu, "logvar": logvar}

    def loss_fn(self, x, recon, mu, logvar, beta=1.0):
        """Reconstruction uses SUM scale (x 15625 vs mean) following Concept2Brain's
        original formulation -- mean-scale reconstruction let KL dominate and caused
        posterior collapse (val_loss==variance, constant output, QC all-fail)."""
        recon_mse = torch.sum((recon - x) ** 2, dim=(1, 2, 3)).mean()
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
        return recon_mse + beta * kl, recon_mse, kl
