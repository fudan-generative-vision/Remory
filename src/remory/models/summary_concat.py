"""Summary-conditioned residual rows for a frozen Qwen reader."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class SummaryWriteback(nn.Module):
    """Attention from frozen contextual summary features to causal history states.

    Inputs use batch-first layout. Boolean masks mark real positions with True.
    Each head sees the full memory even when queries are computed in chunks.
    """
    def __init__(self, hidden_size, num_heads, head_dim=None, *, query_chunk_size=None,
                 device=None, dtype=None):
        super().__init__()
        if hidden_size < 1 or num_heads < 1:
            raise ValueError("hidden_size and num_heads must be positive")
        if head_dim is None:
            if hidden_size % num_heads:
                raise ValueError("hidden_size must be divisible by num_heads when head_dim is omitted")
            head_dim = hidden_size // num_heads
        if head_dim < 1 or (query_chunk_size is not None and query_chunk_size < 1):
            raise ValueError("head_dim and query_chunk_size must be positive")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.query_chunk_size = query_chunk_size
        width = num_heads * head_dim
        factory = dict(bias=False, device=device, dtype=dtype)
        self.q_proj = nn.Linear(hidden_size, width, **factory)
        self.k_proj = nn.Linear(hidden_size, width, **factory)
        self.v_proj = nn.Linear(hidden_size, width, **factory)
        self.out_proj = nn.Linear(width, hidden_size, **factory)

    def _check_features(self, features, name):
        if features.ndim != 3 or features.size(-1) != self.hidden_size:
            raise ValueError(f"{name} must have shape [batch, length, {self.hidden_size}]")
        if not features.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor")

    @staticmethod
    def _mask(mask, features, name):
        if mask is None:
            return None
        if mask.dtype != torch.bool or mask.shape != features.shape[:2]:
            raise ValueError(f"{name} must be a boolean tensor of shape {tuple(features.shape[:2])}")
        return mask.to(features.device)

    def _heads(self, x):
        return x.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)

    def delta(self, summary_features, memory, *, summary_mask=None, memory_mask=None,
              query_chunk_size=None):
        """Compute the additive correction for the summary body, as [B,S,d]."""
        self._check_features(summary_features, "summary_features")
        self._check_features(memory, "memory")
        if memory.size(0) != summary_features.size(0):
            raise ValueError("summary_features and memory must have the same batch size")
        chunk = self.query_chunk_size if query_chunk_size is None else query_chunk_size
        if chunk is not None and chunk < 1:
            raise ValueError("query_chunk_size must be positive")

        # The frozen actor supplies its usual final hidden states; do not normalize
        # them a second time. Preserve the differentiable path through memory.
        device = self.q_proj.weight.device
        dtype = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else self.q_proj.weight.dtype
        summary_features = summary_features.to(device=device, dtype=dtype)
        memory = memory.to(device=device, dtype=dtype)
        smask = self._mask(summary_mask, summary_features, "summary_mask")
        mmask = self._mask(memory_mask, memory, "memory_mask")
        if not summary_features.size(1) or not memory.size(1):
            # Retain a zero-gradient path for an all-empty training batch.
            anchor = self.out_proj.weight[:0].sum() + memory[:, :0].sum()
            return summary_features.new_zeros(summary_features.shape) + anchor

        attn_mask = None
        if mmask is not None:
            # All-padding rows attend to a single zero value, avoiding a softmax
            # over all -inf logits. Bias-free V and output keep that delta zero.
            memory = memory.masked_fill(~mmask[..., None], 0)
            first_key = mmask[:, :1] | ~mmask.any(dim=1, keepdim=True)
            attn_mask = torch.cat((first_key, mmask[:, 1:]), dim=1)[:, None, None, :]
        if smask is not None:
            summary_features = summary_features.masked_fill(~smask[..., None], 0)

        k = self._heads(self.k_proj(memory))
        v = self._heads(self.v_proj(memory))
        pieces = []
        for part in summary_features.split(chunk or summary_features.size(1), dim=1):
            q = self._heads(self.q_proj(part))
            readout = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            merged = readout.transpose(1, 2).flatten(2)
            pieces.append(self.out_proj(merged))
        result = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)
        if smask is not None:
            result = result.masked_fill(~smask[..., None], 0)
        return result


class RefinementBlock(nn.Module):
    def __init__(self, hidden, intermediate, heads, head_dim, chunk, *, has_attention, device, dtype):
        super().__init__()
        options = dict(device=device, dtype=dtype)
        self.attention = None
        if has_attention:
            self.attention = SummaryWriteback(hidden, heads, head_dim, query_chunk_size=chunk, **options)
            self.query_norm = nn.RMSNorm(hidden, eps=1e-6, **options)
        self.ffn_norm = nn.RMSNorm(hidden, eps=1e-6, **options)
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False, **options)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False, **options)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False, **options)
        self.ffn_scale = nn.Parameter(torch.zeros(1, **options))

    def forward(self, summary, raw, delta):
        if self.attention is not None:
            query = self.query_norm(summary + delta)
            delta = delta + self.attention.delta(query, raw)
        query = self.ffn_norm(summary + delta)
        readout = self.down_proj(F.silu(self.gate_proj(query)) * self.up_proj(query))
        return delta + self.ffn_scale.to(delta.dtype).tanh() * readout


class DeepWriteback(nn.Module):
    def __init__(self, first, intermediate, depth, chunk):
        super().__init__()
        self.first = first
        weight = first.q_proj.weight
        self.blocks = nn.ModuleList(
            RefinementBlock(first.hidden_size, intermediate, first.num_heads, first.head_dim, chunk,
                            has_attention=i > 0, device=weight.device, dtype=weight.dtype)
            for i in range(depth)
        )

    def delta(self, summary, raw):
        weight = self.first.q_proj.weight
        device = weight.device
        dtype = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else weight.dtype
        summary = summary.detach().to(device=device, dtype=dtype)
        raw = raw.detach().to(device=device, dtype=dtype)
        delta = self.first.delta(summary, raw)
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                delta = checkpoint(block, summary, raw, delta, use_reentrant=False)
            else:
                delta = block(summary, raw, delta)
        return delta

    def forward(self, summary, history):
        """Return [batch, summary_tokens, hidden_size] for a fully visible history."""
        return self.delta(summary, history)


def build_writeback(config, *, device="meta", dtype=torch.float32):
    c = config["compressor"]
    expected = dict(architecture="DeepWriteback", target_hidden_size=5120, hidden_size=5120,
                    num_hidden_layers=5, intermediate_size=17408, num_attention_heads=40,
                    head_dim=128, query_chunk_size=256)
    if config["schema"] != "remory_summary_concat_v1" or c != expected:
        raise ValueError("unsupported summary-concat architecture")
    first = SummaryWriteback(c["hidden_size"], c["num_attention_heads"], c["head_dim"],
                             query_chunk_size=c["query_chunk_size"], device=device, dtype=dtype)
    return DeepWriteback(first, c["intermediate_size"], c["num_hidden_layers"], c["query_chunk_size"])
