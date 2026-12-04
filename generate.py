import torch

device="cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(1337) #to fix the random generator

vocab_size=50257
block_size=128 #max context length
n_embed=192
n_head=6
n_layer=6 #decoder blocks
dropout=0.1