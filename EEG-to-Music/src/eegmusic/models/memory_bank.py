"""MemoryBank: FIFO 队列，存归一化的音频 embedding 作为 CLIP loss 的额外负样本（A2）。

小 batch 下用过去 batch 的音频特征扩充负样本，等效大 batch，不增加显存峰值。
入队的是 detach 的归一化特征（CLAP/Whisper 音频侧冻结，本就 no_grad）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MemoryBank(nn.Module):
    def __init__(self, dim, size=4096):
        super().__init__()
        self.size = size
        self.register_buffer("queue", F.normalize(torch.randn(size, dim), dim=-1))
        self.register_buffer("ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def enqueue(self, keys):
        """keys: [B, D]，须已 L2 归一化。FIFO 入队，满后回绕。"""
        b = keys.shape[0]
        ptr = int(self.ptr.item())
        for i in range(b):
            self.queue[ptr] = keys[i]
            ptr = (ptr + 1) % self.size
        self.ptr[0] = ptr

    def keys_with_queue(self, batch_keys):
        """batch_keys: [B, D] -> 拼接队列返回 [B+Q, D]，供 InfoNCE 当 keys。"""
        return torch.cat([batch_keys, self.queue.clone().detach()], dim=0)
