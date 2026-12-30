import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    n_embd: int
    heads_n: int
    dropout: float
    block_size: int
    blocks_n: int
    device: str
    min_lr: float


def RoPE(x, base=10_000, device="cpu"):
    seq_len = x.shape[-2]
    head_dim = x.shape[-1]
    pair_index = torch.arange(0, head_dim, 2, device=device).float()
    theta = 1.0 / (base ** (pair_index / head_dim))

    positions = torch.arange(seq_len, device=device).float()

    angles = torch.outer(positions, theta)
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    a = x[..., 0::2]
    b = x[..., 1::2]
    new_a = a * cos - b * sin
    new_b = a * sin + b * cos

    out = torch.stack((new_a, new_b), dim=-1)
    out = out.flatten(start_dim=-2)
    return out


class AttentionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_embd = config.n_embd
        self.heads_n = config.heads_n
        self.device = config.device
        head_size = int(self.n_embd / self.heads_n)
        self.head_size = head_size
        self.kqv = nn.Linear(self.n_embd, 3 * self.n_embd)
        # self.key = nn.Linear(n_embd,n_embd)
        # self.query = nn.Linear(n_embd,n_embd)
        # self.value = nn.Linear(n_embd,n_embd)
        self.dropout = nn.Dropout(config.dropout)
        # self.register_buffer("trils",torch.tril(torch.ones(block_size,block_size,device=device)))

    def forward(self, ins):
        # ins B T C
        kqv = self.kqv(ins)
        B, T, C = kqv.shape
        k, q, v = kqv.view(B, T, 3, self.n_embd).unbind(dim=2)

        B, T, C = k.shape

        k = k.view(B, T, self.heads_n, self.n_embd // self.heads_n)
        k = k.transpose(1, 2)
        k = RoPE(k, device=self.device)

        q = q.view(B, T, self.heads_n, self.n_embd // self.heads_n)
        q = q.transpose(1, 2)
        q = RoPE(q, device=self.device)

        v = v.view(B, T, self.heads_n, self.n_embd // self.heads_n)
        v = v.transpose(1, 2)

        r = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout.p if self.training else 0.0
        )
        r = r.transpose(1, 2)
        # kq = q @ k.transpose(-2,-1) * self.head_size**-0.5
        # # kq to softmax
        # trils=self.trils[:ins.shape[1],:ins.shape[1]]
        # masked_fills = kq.masked_fill(trils==0,float("-inf"))
        # soft_max = F.softmax(masked_fills,dim=-1)
        # soft_max = self.dropout(soft_max)
        # r=soft_max @ v
        return r


class AttentionHeads(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_embd = config.n_embd
        self.heads = AttentionHead(config)
        self.proj = nn.Linear(self.n_embd, self.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, ins):
        out = self.heads(ins)
        B, T, C = ins.shape
        out = out.reshape(B, T, -1)
        out = self.proj(out)
        out = self.dropout(out)
        return out


class FeedForwardWithSwiLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_embd = config.n_embd
        hidden = int(2 * (4 * self.n_embd) / 3)
        self.V = nn.Linear(self.n_embd, hidden)
        self.W = nn.Linear(self.n_embd, hidden)
        self.W_out = nn.Linear(hidden, self.n_embd)

    def forward(self, ins):
        res = self.W_out(F.silu(self.W(ins)) * self.V(ins))
        return res


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_embd = config.n_embd
        self.layers = nn.Sequential(
            nn.Linear(self.n_embd, 4 * self.n_embd),
            nn.GELU(),
            nn.Linear(4 * self.n_embd, self.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, ins):
        res = self.layers(ins)
        return res


class MoE(nn.Module):
    def __init__(self, config, n_experts=4, top_k=2):
        super().__init__()
        self.n_experts, self.top_k = n_experts, top_k
        self.router = nn.Linear(config.n_embd, n_experts)
        self.experts = nn.ModuleList(
            [FeedForwardWithSwiLU(config) for _ in range(n_experts)]
        )
        self.aux_loss = torch.tensor(0.0)

    def forward(self, x):
        B, T, C = x.shape
        flat = x.reshape(-1, C)

        router_logits = self.router(flat)
        probs = F.softmax(router_logits, dim=-1)
        topv, topi = probs.topk(self.top_k, dim=-1)
        topv = topv / topv.sum(-1, keepdim=True)

        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            sel = topi == e
            rows = sel.any(-1).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            w = (topv * sel)[rows].sum(-1, keepdim=True)
            out.index_add_(0, rows, expert(flat[rows]) * w)

        frac = F.one_hot(topi, self.n_experts).float().sum(1).mean(0)
        imp = probs.mean(0)
        self.aux_loss = self.n_experts * (frac * imp).sum() / self.top_k

        return out.view(B, T, C)


class Block(nn.Module):
    # sa and forward
    def __init__(self, config):
        super().__init__()
        self.ahs = AttentionHeads(config)
        self.fwd = MoE(config)
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

    def forward(self, ins):
        x = ins
        x = x + self.ahs(self.ln1(x))
        x = x + self.fwd(self.ln2(x))
        return x


class LLM(nn.Module):
    def __init__(self, vocab_size, config):
        super().__init__()
        self.config = config
        self.n_embd = config.n_embd
        self.emb = nn.Embedding(vocab_size, self.n_embd)
        # self.pos_emb = nn.Embedding(block_size,n_embd)
        self.blocks = nn.Sequential(
            *[Block(config) for i in range(config.blocks_n)], nn.LayerNorm(self.n_embd)
        )
        self.lm_head = nn.Linear(self.n_embd, vocab_size)
        self.drp = nn.Dropout(config.dropout)
        self.apply(self._init_weights)
        for n, m in self.named_parameters():
            if n.endswith("proj.weight") or n.endswith("W_out.weight"):
                nn.init.normal_(m, mean=0.0, std=0.02 / math.sqrt(2 * 3))

    def forward(self, ins, targets=None):
        embeds = self.emb(ins)
        # pos_emb = self.pos_emb(torch.arange(ins.shape[1],device=device))

        # final_emb = embeds + pos_emb
        final_emb = embeds
        final_emb = self.drp(final_emb)
        blocks_res = self.blocks(final_emb)
        logits = self.lm_head(blocks_res)

        if targets is None:
            return logits, None

        B, T, C = logits.shape
        logits = logits.view(B * T, C)
        targets = targets.view(B * T)
        aux = sum(b.fwd.aux_loss for b in self.blocks if isinstance(b, Block))
        loss = F.cross_entropy(logits, targets, ignore_index=-100)
        loss = loss + 0.01 * aux
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_t, eos_token_id=None, stop_sequences=None):
        if stop_sequences is not None:
            stop_sequences = [
                torch.as_tensor(seq, dtype=torch.long, device=idx.device)
                for seq in stop_sequences
            ]
        for _ in range(max_t):
            logits, losi = self(idx[:, -self.config.block_size :])
            probs = F.softmax(logits[:, -1, :], dim=-1)
            # print(logits)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            if eos_token_id is not None and torch.any(
                idx_next == eos_token_id
            ):
                break
            if stop_sequences and any(
                idx.shape[1] >= len(seq)
                and torch.equal(idx[0, -len(seq) :], seq)
                for seq in stop_sequences
            ):
                break

        return idx

    def otims(self):
        params = [p for n, p in self.named_parameters() if p.requires_grad]
        with_decay = {
            "params": [p for p in params if p.dim() >= 2],
            "weight_decay": 0.1,
        }
        without_decay = {
            "params": [p for p in params if p.dim() < 2],
            "weight_decay": 0,
        }

        return torch.optim.AdamW(
            [with_decay, without_decay], lr=self.config.min_lr, fused=True
        )

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        if isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
