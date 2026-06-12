from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperParameters
batch_size = 2
block_size = 256
max_iters = 2000
eval_interval = 200
learning_rate = 1e-3
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 5
n_embed = 192
n_head = 6
n_layer = 6
dropout = 0.2
early_stopping_patience = 4
sentencepiece_vocab_size = 5000
temperature = 0.6
top_k = 20
repetition_penalty = 1.15
repeat_last_n = 64
max_new_tokens = 160
prompt = """人物：奥雷里亚诺、乌尔苏拉
地点：马孔多
事件：一封迟到的信改变了家族命运
正文：
多年以后，奥雷里亚诺回想起那个下午，才明白自己为何离开马孔多。"""
# ---------------------

# The answer to the universe is 42
torch.manual_seed(1337)

# read all text files in data/
data_dir = Path('./data')
text_files = sorted(file for file in data_dir.glob('*.txt') if not file.name.startswith('_'))

if not text_files:
  raise FileNotFoundError(f'No .txt files found in {data_dir.resolve()}')

texts = []
for text_file in text_files:
  with open(text_file, 'r', encoding='utf-8') as f:
    texts.append(f.read())

text = '\n\n'.join(texts)

# train/load a BPE tokenizer. It is less sparse than jieba words and more compact than characters.
tokenizer_prefix = data_dir / 'spm_bpe'
tokenizer_model = tokenizer_prefix.with_suffix('.model')
corpus_path = data_dir / '_combined_corpus.txt'
corpus_path.write_text(text, encoding='utf-8')

if not tokenizer_model.exists():
  spm.SentencePieceTrainer.train(
    input=str(corpus_path),
    model_prefix=str(tokenizer_prefix),
    vocab_size=sentencepiece_vocab_size,
    model_type='bpe',
    character_coverage=0.9995,
    bos_id=-1,
    eos_id=-1,
    pad_id=-1,
  )

sp = spm.SentencePieceProcessor(model_file=str(tokenizer_model))
vocab_size = sp.get_piece_size()

encode = lambda s: sp.encode(s, out_type=int)
decode = lambda l: sp.decode(l)

# integerize
data=torch.tensor(encode(text),dtype=torch.long)

# 90% to train while 10% to validate
n = int(0.9*len(data))
train_data = data[:n]
valid_data = data[n:]

# data loading
def get_batches(split):
  data = train_data if split == 'train' else valid_data
  ix = torch.randint(len(data) - block_size, (batch_size,))
  x = torch.stack([data[i:i+block_size] for i in ix])
  y = torch.stack([data[i+1:i + block_size+1] for i in ix])
  x, y = x.to(device), y.to(device)
  return x,y

@torch.no_grad()
def estimate_loss():
  out={}
  model.eval()
  for split in ['train','valid']:
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
      X, Y = get_batches(split)
      logits, loss = model(X, Y)
      losses[k] = loss.item()
    out[split] = losses.mean()
  model.train()
  return out

# great self attention block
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

# multiple head attention
class MultiHeadAttention(nn.Module):
  def __init__(self, num_heads, head_size):
    super().__init__()
    self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
    self.proj =  nn.Linear(n_embed, n_embed)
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
  
# super bigram model
class BigramLanguageModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
    self.position_embedding_table = nn.Embedding(block_size, n_embed)
    self.blocks = nn.Sequential(*[Block(n_embed, n_head=n_head) for _ in range(n_layer)])
    self.ln_f = nn.LayerNorm(n_embed)
    self.lm_head = nn.Linear(n_embed, vocab_size)
  def forward(self, idx, targets=None):
    B,T = idx.shape
    tok_emb = self.token_embedding_table(idx)
    pos_emb = self.position_embedding_table(torch.arange(T, device=device))
    x = tok_emb + pos_emb
    x = self.blocks(x)
    x = self.ln_f(x)
    logits = self.lm_head(x)
    
    if targets is None:
      loss = None
    else:
      B,T,C = logits.shape
      logits = logits.view(B*T, C)
      targets = targets.view(B*T)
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

model = BigramLanguageModel()
m = model.to(device)

optimizer = torch.optim.Adam(m.parameters(), learning_rate)

print(f"Loaded {len(text_files)} text file(s): {', '.join(file.name for file in text_files)}")
print(f"char_count: {len(text)}")
print(f"Using device: {device}, vocab_size: {vocab_size}, token_count: {len(data)}")
print(f"tokenizer: SentencePiece BPE, max_iters: {max_iters}, dropout: {dropout}")
print(f"block_size: {block_size}, temperature: {temperature}, top_k: {top_k}, repetition_penalty: {repetition_penalty}")
print(f"prompt: {prompt}")

best_valid_loss = float('inf')
best_step = 0
best_state = None
steps_without_improvement = 0

for step in range(max_iters):
  xb, yb = get_batches('train')
  logits, loss= m(xb,yb)
  optimizer.zero_grad(set_to_none=True)
  loss.backward()
  optimizer.step()
  
  if step % eval_interval == 0 or step == max_iters - 1:
    losses = estimate_loss()
    print("step: {}, loss: {}".format(step, losses))

    valid_loss = losses['valid'].item()
    if valid_loss < best_valid_loss:
      best_valid_loss = valid_loss
      best_step = step
      best_state = {name: param.clone() for name, param in m.state_dict().items()}
      steps_without_improvement = 0
    else:
      steps_without_improvement += 1
      if steps_without_improvement >= early_stopping_patience:
        print(f"early stopping at step {step}; best valid loss {best_valid_loss:.4f} at step {best_step}")
        break

if best_state is not None:
  m.load_state_dict(best_state)
  print(f"loaded best model from step {best_step}")

checkpoint_path = 'model.pt'
torch.save({
  'model_state_dict': m.state_dict(),
  'best_step': best_step,
  'best_valid_loss': best_valid_loss,
  'vocab_size': vocab_size,
  'block_size': block_size,
  'n_embed': n_embed,
  'n_head': n_head,
  'n_layer': n_layer,
  'dropout': dropout,
  'tokenizer_model': str(tokenizer_model),
}, checkpoint_path)
print(f"saved model to {checkpoint_path}")

context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
print("\n--- generated text ---")
print(decode(m.generate(
  context,
  max_new_tokens=max_new_tokens,
  temperature=temperature,
  top_k=top_k,
  repetition_penalty=repetition_penalty,
  repeat_last_n=repeat_last_n,
)[0].tolist()))
