from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn as nn
from torch.nn import functional as F

# Change these values to quickly test different generation styles.
prompt = """人物：奥雷里亚诺、乌尔苏拉
地点：马孔多的厨房
事件：奥雷里亚诺收到一封迟到多年的信，信里提到家族隐藏的秘密
要求：只写一个场景，先写奥雷里亚诺读信，再写乌尔苏拉的反应，不要跳到其他人物
正文：
多年以后，奥雷里亚诺回想起那个下午，才明白那封信为何迟到了这么多年。"""
max_new_tokens = 100
temperature = 0.45
top_k = 10
repetition_penalty = 1.2
repeat_last_n = 64

device = 'cuda' if torch.cuda.is_available() else 'cpu'
checkpoint_path = Path('model.pt')

if not checkpoint_path.exists():
  raise FileNotFoundError('model.pt not found. Run `python3 main.py` first to train and save a model.')

checkpoint = torch.load(checkpoint_path, map_location=device)
vocab_size = checkpoint['vocab_size']
block_size = checkpoint['block_size']
n_embed = checkpoint['n_embed']
n_head = checkpoint['n_head']
n_layer = checkpoint['n_layer']
dropout = checkpoint['dropout']

sp = spm.SentencePieceProcessor(model_file=checkpoint['tokenizer_model'])
encode = lambda s: sp.encode(s, out_type=int)
decode = lambda l: sp.decode(l)


class Head(nn.Module):
  def __init__(self, head_size):
    super().__init__()
    self.key = nn.Linear(n_embed, head_size, bias=False)
    self.query = nn.Linear(n_embed, head_size, bias=False)
    self.value = nn.Linear(n_embed, head_size, bias=False)
    self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
    self.dropout = nn.Dropout(dropout)

  def forward(self, x):
    B, T, C = x.shape
    k = self.key(x)
    q = self.query(x)
    wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
    wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
    wei = F.softmax(wei, dim=-1)
    wei = self.dropout(wei)
    v = self.value(x)
    out = wei @ v
    return out


class MultiHeadAttention(nn.Module):
  def __init__(self, num_heads, head_size):
    super().__init__()
    self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
    self.proj = nn.Linear(n_embed, n_embed)
    self.dropout = nn.Dropout(dropout)

  def forward(self, x):
    out = torch.cat([h(x) for h in self.heads], dim=-1)
    out = self.dropout(self.proj(out))
    return out


class FeedForward(nn.Module):
  def __init__(self, n_embed):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(n_embed, 4 * n_embed),
      nn.ReLU(),
      nn.Linear(4 * n_embed, n_embed),
      nn.Dropout(dropout),
    )

  def forward(self, x):
    return self.net(x)


class Block(nn.Module):
  def __init__(self, n_embed, n_head):
    super().__init__()
    head_size = n_embed // n_head
    self.sa = MultiHeadAttention(n_head, head_size)
    self.ffwd = FeedForward(n_embed)
    self.ln1 = nn.LayerNorm(n_embed)
    self.ln2 = nn.LayerNorm(n_embed)

  def forward(self, x):
    x = self.sa(self.ln1(x)) + x
    x = self.ffwd(self.ln2(x)) + x
    return x


class BigramLanguageModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
    self.position_embedding_table = nn.Embedding(block_size, n_embed)
    self.blocks = nn.Sequential(*[Block(n_embed, n_head=n_head) for _ in range(n_layer)])
    self.ln_f = nn.LayerNorm(n_embed)
    self.lm_head = nn.Linear(n_embed, vocab_size)

  def forward(self, idx, targets=None):
    B, T = idx.shape
    tok_emb = self.token_embedding_table(idx)
    pos_emb = self.position_embedding_table(torch.arange(T, device=device))
    x = tok_emb + pos_emb
    x = self.blocks(x)
    x = self.ln_f(x)
    logits = self.lm_head(x)

    if targets is None:
      loss = None
    else:
      B, T, C = logits.shape
      logits = logits.view(B * T, C)
      targets = targets.view(B * T)
      loss = F.cross_entropy(logits, targets)
    return logits, loss

  def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, repetition_penalty=1.0, repeat_last_n=0):
    for _ in range(max_new_tokens):
      idx_cond = idx[:, -block_size:]
      logits, _ = self(idx_cond)
      logits = logits[:, -1, :] / temperature
      if repetition_penalty != 1.0 and repeat_last_n > 0:
        recent_tokens = idx[:, -repeat_last_n:]
        for batch_idx in range(logits.size(0)):
          for token_id in recent_tokens[batch_idx].unique():
            token_id = token_id.item()
            if logits[batch_idx, token_id] > 0:
              logits[batch_idx, token_id] /= repetition_penalty
            else:
              logits[batch_idx, token_id] *= repetition_penalty
      if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = float('-inf')
      probs = F.softmax(logits, dim=-1)
      idx_next = torch.multinomial(probs, num_samples=1)
      idx = torch.cat((idx, idx_next), dim=1)
    return idx


model = BigramLanguageModel().to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

with torch.no_grad():
  output = model.generate(
    context,
    max_new_tokens=max_new_tokens,
    temperature=temperature,
    top_k=top_k,
    repetition_penalty=repetition_penalty,
    repeat_last_n=repeat_last_n,
  )

print(decode(output[0].tolist()))
