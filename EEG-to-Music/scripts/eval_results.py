"""评估生成 wav 的 CLAP similarity / Genre 分类准确率 / mel 指标（参数化版本，Task 1）。

--gen_dir: 目录，含 *_orig.wav（原曲）与 *_gen.wav（生成）。由 recon_music.py 的 --out_dir 产出。
"""
import argparse
import os
import torch
import numpy as np
import torchaudio
from tqdm import tqdm
from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from audioldm import build_model

ap = argparse.ArgumentParser(description='CLAP similarity / Genre / mel metrics on generated wav')
ap.add_argument('--gen_dir', required=True, help='含 *_orig.wav 与 *_gen.wav 的目录')
args = ap.parse_args()

mel_spectrogram_transform = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=1024, n_mels=64)
resampler = torchaudio.transforms.Resample(orig_freq=16000 * 2.5, new_freq=16000)

# CLAP（用 AudioLDM 的 cond_stage_model，与原 eval_results 一致，保证 baseline 可比）
pipeline = build_model(model_name="audioldm-m-full")
clap_model = pipeline.cond_stage_model.eval().to('cuda')
clap_model.embed_mode = 'audio'
clap_model.unconditional_prob = 0.0

# Genre 分类器（10 类）
music_classifier = Wav2Vec2ForSequenceClassification.from_pretrained('dima806/music_genres_classification').to('cuda')
music_processor = AutoFeatureExtractor.from_pretrained('dima806/music_genres_classification')
music_classifier.eval()


def spec_mse(gt, gen):
    gt_norm = (gt - np.min(gt)) / (np.max(gt) - np.min(gt))
    gen_norm = (gen - np.min(gt)) / (np.max(gt) - np.min(gt))
    return np.mean((gt_norm - gen_norm) ** 2)


def spec_metrics(gt, gen):
    gt = torch.from_numpy(gt).unsqueeze(0)
    gen = torch.from_numpy(gen).unsqueeze(0)
    gt_mel = mel_spectrogram_transform(gt).numpy()[0]
    if len(gen.flatten()) > 16000:
        gen = resampler(gen)
    gen_mel = mel_spectrogram_transform(gen).numpy()[0]
    return {
        'mse': spec_mse(gt_mel, gen_mel),
        'ssim': ssim(gt_mel, gen_mel, data_range=gt_mel.max() - gt_mel.min()),
        'psnr': psnr(gt_mel, gen_mel, data_range=gt_mel.max() - gt_mel.min()),
    }


@torch.no_grad()
def get_clap_features(audio):
    audio = torch.from_numpy(audio).unsqueeze(0)
    audio = (audio - audio.mean(dim=1, keepdim=True)) / (torch.max(torch.abs(audio), dim=1).values + 1e-6)
    audio = audio * 0.5
    return clap_model(audio.to('cuda'))[:, 0, :]


@torch.no_grad()
def clap_metrics(gt_features, gen):
    gen_features = get_clap_features(gen)
    return torch.nn.functional.cosine_similarity(gt_features, gen_features, dim=-1).mean().item()


@torch.no_grad()
def do_classification(audio):
    inputs = music_processor(audio, return_tensors="pt", sampling_rate=16000)
    outputs = music_classifier(inputs.input_values.to('cuda'))
    return outputs.logits.argmax(dim=-1).item()


# ---- 建原曲 ground-truth ----
gt_music = {}
for f in tqdm(os.listdir(args.gen_dir), desc='gt'):
    if f.endswith('_orig.wav'):
        wave, sr = torchaudio.load(os.path.join(args.gen_dir, f))
        wave = wave[0].numpy()
        gt_music[f.replace('_orig.wav', '')] = {
            'wave': wave,
            'classification': do_classification(wave),
            'clap_features': get_clap_features(wave),
        }

# ---- 评估生成 ----
metrics = {'mse': [], 'ssim': [], 'psnr': [], 'clap_similarity': []}
classification_acc = 0
n_eval = 0
for gt_name, gt in tqdm(gt_music.items(), desc='eval'):
    test_path = os.path.join(args.gen_dir, f'{gt_name}_gen.wav')
    if not os.path.exists(test_path):
        continue
    test_wave, sr = torchaudio.load(test_path)
    test_wave = test_wave[0].numpy()
    if len(test_wave) < 16000:
        test_wave = np.pad(test_wave, (0, 16000 - len(test_wave)), mode='constant')
    out = spec_metrics(gt['wave'], test_wave)
    clap_sim = clap_metrics(gt['clap_features'], test_wave)
    for k, v in out.items():
        metrics[k].append(v)
    metrics['clap_similarity'].append(clap_sim)
    classification_acc += (do_classification(test_wave) == gt['classification'])
    n_eval += 1

print(f'\n[eval_results] {args.gen_dir}  (n={n_eval})')
print(f'MSE: {np.mean(metrics["mse"])}')
print(f'SSIM: {np.mean(metrics["ssim"])}')
print(f'PSNR: {np.mean(metrics["psnr"])}')
print(f'CLAP similarity: {np.mean(metrics["clap_similarity"])}')
print(f'Genre classification accuracy: {classification_acc / max(1, n_eval)}')
