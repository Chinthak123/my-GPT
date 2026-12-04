import torch
import torch.nn as nn
from torch.nn import functional as F

class Head(nn.Module):
    """ One head of casual self-attention"""
    def __init__(self,head_size,n_embed,block_size,dropout):
        super().__init__()
        self.key=nn.Linear(n_embed,head_size,bias=False)
        self.query=nn.Linear(n_embed,head_size,bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)