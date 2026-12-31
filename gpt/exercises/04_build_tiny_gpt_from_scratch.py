"""Train a tiny character-level GPT-style decoder using PyTorch.

This is a teaching-sized model, not a production language model.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(7)
device = "cuda" if torch.cuda.is_available() else "cpu"

text = (
    "the little model learns to predict the next character. "
    "a decoder reads earlier characters and predicts what comes next. "
) * 80
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long, device=device)

vocab_size = len(chars)
block_size = 32
batch_size = 32
embedding_size = 64
heads = 4
steps = 500

def get_batch():
    starts = torch.randint(0, len(data) - block_size - 1, (batch_size,), device=device)
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x, y

class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(embedding_size, 3 * embedding_size)
        self.proj = nn.Linear(embedding_size, embedding_size)
        self.register_buffer(
            "mask", torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        head_dim = c // heads
        q = q.view(b, t, heads, head_dim).transpose(1, 2)
        k = k.view(b, t, heads, head_dim).transpose(1, 2)
        v = v.view(b, t, heads, head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / (head_dim ** 0.5)
        scores = scores.masked_fill(self.mask[:t, :t] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(out)

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embedding_size)
        self.position_embedding = nn.Embedding(block_size, embedding_size)
        self.attention = CausalSelfAttention()
        self.norm1 = nn.LayerNorm(embedding_size)
        self.ff = nn.Sequential(
            nn.Linear(embedding_size, 4 * embedding_size),
            nn.GELU(),
            nn.Linear(4 * embedding_size, embedding_size),
        )
        self.norm2 = nn.LayerNorm(embedding_size)
        self.lm_head = nn.Linear(embedding_size, vocab_size)

    def forward(self, idx, targets=None):
        b, t = idx.shape
        positions = torch.arange(t, device=device)
        x = self.token_embedding(idx) + self.position_embedding(positions)
        x = x + self.attention(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
        return logits, loss

model = TinyGPT().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

for step in range(steps):
    xb, yb = get_batch()
    _, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (step + 1) % 100 == 0:
        print(f"step {step + 1:3d}/{steps} | loss {loss.item():.4f}")

@torch.no_grad()
def generate(start_text, new_chars=160):
    model.eval()
    context = torch.tensor(
        [[stoi.get(ch, 0) for ch in start_text]], dtype=torch.long, device=device
    )
    for _ in range(new_chars):
        context_crop = context[:, -block_size:]
        logits, _ = model(context_crop)
        next_logits = logits[:, -1, :]
        probs = F.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        context = torch.cat((context, next_id), dim=1)
    return "".join(itos[i] for i in context[0].tolist())

print("\nGenerated sample:\n", generate("the "))
