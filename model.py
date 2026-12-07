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
    def forward(self,x):
        B,T,C=x.shape
        k=self.key(x)
        q=self.query(x)
        wei=q@k.transpose(-2,-1)*(k.shape[-1]**-0.5)
        wei=wei.masked_fill(self.tril[:T,:T]==0,float("-inf"))
        wei=F.softmax(wei,dim=1)
        wei=self.dropout(wei)
        v=self.value(x)
        out=wei@v
        return out
class MultiHeadAttention(nn.Module):
    """multiple heads of self attention running in parallel"""
    def __init__(self,n_head,head_size,n_embed,block_size,dropout):
        super().__init__() #register module
        self.heads=nn.ModuleList(
            [Head(head_size,n_embed,block_size,dropout) for _ in range(n_head)]
            0
        self.proj=nn.Linear(head_size * n_head,n_embed)
        self.dropout=nn.Dropout(dropout)
    def forward(self,x):
        out=torch.cat([h(x) for h in self.heads],dim=-1)
        out=self.dropout(self.proj(out))
        return out
class FeedForward(nn.Module):
    def --init--(selgf,n_embed,dropout):
        super().__init__()
        self.net=nn.Sequential(
            nn.Linear(n_embed,4*n_embed),
            nn.GELU(),
            nn.Linear(4*n_embed,n_embed),
            nn.Dropout(dropout),
        )
    def forward(self,x):
        return self.net(x)
            