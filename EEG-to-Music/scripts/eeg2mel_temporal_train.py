"""[MY ADDITION - based on the original eeg2mel_train.py]
Trains EEG2MelTemporal (raw time-domain EEG -> mel) on NMED-T. Differences from the original
eeg2mel_train.py (clearly): (1) uses EEG2MelTemporal instead of EEG2Mel; (2) feeds batch['eeg']
(raw EEG) instead of batch['eeg_psd']; (3) the CachedDataset caches raw eeg + music_spec instead
of eeg_psd. The training loop, MSE loss, optimizer, and accelerate logic are unchanged from the
original. T-only dataset (H conditional), Windows path/num_workers fixes carried over."""
import os
import numpy as np
import torch
import datetime
from datetime import timedelta
import wandb
from omegaconf import OmegaConf
import accelerate
from accelerate import Accelerator
from accelerate.utils import set_seed
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs
from typing import Optional
from tqdm.auto import tqdm
import math
from torch.utils.data import DataLoader, Subset, ConcatDataset, Dataset
import inspect
from eegmusic.utils.misc import add_weight_decay, gpu_mem_info
from diffusers.optimization import get_scheduler
from sklearn.model_selection import train_test_split
from eegmusic.datasets.nmed import NMEDDataset_h, NMEDDataset_t
from eegmusic.models.eeg2mel_temporal import EEG2MelTemporal, EEG2MelTemporalConfig
from eegmusic.utils.misc import block_train_test_split


class CachedDataset(Dataset):
    """[perf-only] memoize raw eeg + music_spec per index (computed once)."""
    def __init__(self, base):
        self.base = base
        n = len(base)
        self._eeg = [None] * n
        self._spec = [None] * n
        self._name = [None] * n
    def __len__(self):
        return len(self.base)
    def __getitem__(self, i):
        if self._eeg[i] is None:
            it = self.base[i]
            self._eeg[i] = it['eeg']
            self._spec[i] = it['music_spec']
            self._name[i] = it.get('song_name', '')
        return {'eeg': self._eeg[i], 'music_spec': self._spec[i], 'song_name': self._name[i]}


@torch.no_grad()
def validate(model, val_loader, accelerator, global_step):
    model.eval()
    loss_list = []
    for batch in val_loader:
        eeg = batch['eeg']
        music = batch['music_spec']
        output = model(eeg, music)
        loss_list.append(output.loss.item())
    accelerator.log({"val_loss": np.mean(loss_list)}, step=global_step)
    return {"val_loss": np.mean(loss_list)}


def main(
        eeg_window_size: int = 125,
        eeg_window_stride: int = 125,
        learning_rate: float = 1e-4,
        lr_scheduler: str = "cosine",
        lr_warmup_steps: int = 0,
        max_train_steps: int = 10000,
        resume_from_checkpoint: Optional[str] = None,
        max_grad_norm: float = 1.0,
        validation_steps: int = 1000,
        batch_size: int = 256,
        val_batch_size: int = 64,
        group_name: str = 'eeg2mel_temporal',
        data_path: str = './data',
        working_dir: str = './',
        seed: int = 622,
        cache_dir: str = './cache',
        gradient_accumulation_steps: int = 1,
        mixed_precision: str = 'bf16',
        save_every_steps: int = 1000,
        weight_decay: float = 0.05,
        data_split_type: str = 'block',
        **kwargs
):
    args_info = inspect.getargvalues(inspect.currentframe())
    config = {arg: args_info.locals[arg] for arg in args_info.args}
    set_seed(seed)
    os.environ['XDG_CACHE_HOME'] = cache_dir
    wandb.login()

    kwargs = [DistributedDataParallelKwargs(find_unused_parameters=True, static_graph=True),
              InitProcessGroupKwargs(timeout=timedelta(minutes=60))]
    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps,
        mixed_precision=mixed_precision, log_with="wandb", kwargs_handlers=kwargs)

    if accelerator.is_main_process:
        if resume_from_checkpoint is not None:
            output_path = resume_from_checkpoint
        else:
            output_path = os.path.join(working_dir, 'results', f'{group_name}',
                                       datetime.datetime.now().strftime("%d-%m-%Y-%H-%M-%S"))
            if os.path.exists(output_path):
                output_path = output_path + '_new'
        os.makedirs(output_path, exist_ok=True)
        config['output_path'] = output_path
        accelerator.init_trackers("eeg2mel-temporal", config=config,
            init_kwargs={"wandb": {"group": group_name, "reinit": True, 'save_code': True}})
        OmegaConf.save(config, os.path.join(output_path, 'config.yaml'))
    else:
        output_path = os.path.join(working_dir, 'results', f'{group_name}')

    def build_dataset():
        _hdp = os.path.join(data_path, 'H', 'data_processed')
        _has_h = os.path.isdir(_hdp) and any(f.endswith('.mat') for f in os.listdir(_hdp))
        _ds = []
        if _has_h:
            _ds.append(NMEDDataset_h(data_path=os.path.join(data_path, 'H'), window_size=eeg_window_size, stride=eeg_window_stride, subject=None, eeg_psd=False, music_spec=True))
        _ds.append(NMEDDataset_t(data_path=os.path.join(data_path, 'T'), window_size=eeg_window_size, stride=eeg_window_stride, subject=None, eeg_psd=False, music_spec=True))
        d = ConcatDataset(_ds) if len(_ds) > 1 else _ds[0]
        return CachedDataset(d)

    dataset = build_dataset()
    dataset_size = len(dataset)
    indices = list(range(dataset_size))
    if data_split_type == 'block':
        train_indices, test_indices = block_train_test_split(indices, block_size=5, random_state=42, test_size=0.05)
    else:
        train_indices, test_indices = train_test_split(indices, test_size=0.05, random_state=42)
    train_subset = Subset(dataset, train_indices)
    test_subset = Subset(dataset, test_indices)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False, drop_last=True)
    val_loader = DataLoader(test_subset, batch_size=val_batch_size, shuffle=False, num_workers=0, pin_memory=False, drop_last=True)
    print(f"train_dataset size: {len(train_loader) * batch_size}")
    print(f"val_dataset size: {len(val_loader) * batch_size}")

    model = EEG2MelTemporal(EEG2MelTemporalConfig(spec_shape=(64, 32), eeg_shape=(125, 125)))
    params = add_weight_decay(model, weight_decay=weight_decay)
    optimizer = torch.optim.AdamW(params, lr=learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)
    lr_scheduler = get_scheduler(lr_scheduler, optimizer=optimizer,
        num_warmup_steps=lr_warmup_steps * gradient_accumulation_steps,
        num_training_steps=max_train_steps * gradient_accumulation_steps)
    if accelerator.is_main_process:
        wandb.watch(model, log="all", log_freq=validation_steps)

    num_update_steps_per_epoch = math.ceil(len(train_loader) / gradient_accumulation_steps)
    num_train_epochs = math.ceil(max_train_steps / num_update_steps_per_epoch)
    model, optimizer, train_loader, val_loader, lr_scheduler = accelerator.prepare(model, optimizer, train_loader, val_loader, lr_scheduler)

    print("***** Running training *****")
    gpu_mem_info()
    global_step = 0
    first_epoch = 0
    val_loss_min = float('inf')
    pretrained_path = os.path.join(output_path, 'pretrained')
    if accelerator.is_main_process:
        os.makedirs(pretrained_path, exist_ok=True)

    progress_bar = tqdm(range(global_step, int(max_train_steps)), disable=not accelerator.is_local_main_process)
    progress_bar.set_description("Steps")
    for epoch in range(first_epoch, num_train_epochs):
        train_loss_list = []
        for step, batch in enumerate(train_loader):
            model.train()
            with accelerator.accumulate(model):
                eeg = batch['eeg']
                music = batch['music_spec']
                output = model(eeg, music)
                loss = output.loss
                accelerator.backward(loss)
                accelerator.clip_grad_norm_(list(model.parameters()), max_grad_norm)
                optimizer.step(); lr_scheduler.step(); optimizer.zero_grad()
                if accelerator.sync_gradients:
                    progress_bar.update(1); global_step += 1
                    train_loss_list.append(loss.item())
                progress_bar.set_postfix({"step_loss": loss.item(), "lr": lr_scheduler.get_last_lr()[0]})
            if (global_step % validation_steps == 0 or global_step == 0) and accelerator.is_main_process:
                global_step += 1
                val_loss = validate(model, val_loader, accelerator, global_step)
                print(val_loss)
                if val_loss['val_loss'] < val_loss_min:
                    val_loss_min = val_loss['val_loss']
                    model.save_pretrained(pretrained_path)
            if global_step >= max_train_steps:
                break
        accelerator.log({"train_loss": np.mean(train_loss_list) if train_loss_list else 0}, step=global_step)

    accelerator.wait_for_everyone()
    accelerator.end_training()
    model.save_pretrained(pretrained_path)


def get_args_parser():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/eeg2mel_temporal.yaml')
    return parser

if __name__ == '__main__':
    args = get_args_parser().parse_args()
    config = OmegaConf.load(args.config)
    main(**config)
