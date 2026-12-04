import os
import requests
import tiktoken #for text to integer ID
import numpy as np

os.makedirs("data", exist_ok=True)
data_url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

response = requests.get(data_url, timeout=15)
response.raise_for_status()
text = str(response.text)
print(f"Downloaded {len(text):,} characters.")

enc = tiktoken.get_encoding("gpt2")
tokens = enc.encode(text)

n=int(0.9*len(tokens))
train_ids=np.array(tokens[:n],dtype=np.uint16)
val_ids=np.array(tokens[n:],dtype=np.uint16)

train_ids.tofile("data/train.bin")
val_ids.tofile("data/val.bin")
print(f"saved{len(train_ids):,} train and {len(val_ids):,} val tokens.")

