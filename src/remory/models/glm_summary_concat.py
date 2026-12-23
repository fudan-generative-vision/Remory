"""One continuous residual per summary body token, using full-history cross-attention."""
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from .grouped_conv import DFlashGroupedConv

@dataclass(frozen=True)
class Geometry:
    width: int = 4096
    heads: int = 32
    kv_heads: int = 8
    dim: int = 128
    intermediate: int = 12288
    layers: int = 5
    eps: float = 1e-5
    conv_block: int = 8
    taps: int = 2
    conv_group: int = 16

class Read(nn.Module):
    def __init__(self,c,first):
        super().__init__()
        self.c = c
        def linear(a,b):
            return nn.Linear(a,b,bias=False)
        self.q_norm = nn.Identity() if first else nn.RMSNorm(c.width,eps=c.eps)
        self.q_proj = linear(c.width,c.heads*c.dim)
        self.k_proj = linear(c.width,c.kv_heads*c.dim)
        self.v_proj = linear(c.width,c.kv_heads*c.dim)
        self.out_proj = linear(c.heads*c.dim,c.width)
        self.ffn_norm = nn.RMSNorm(c.width,eps=c.eps)
        self.gate_proj = linear(c.width,c.intermediate)
        self.up_proj = linear(c.width,c.intermediate)
        self.down_proj = linear(c.intermediate,c.width)
        self.ffn_scale = nn.Parameter(torch.zeros(1))
        self.attn_conv = DFlashGroupedConv(c.width,c.conv_block,c.taps,c.conv_group)
        self.ffn_conv = DFlashGroupedConv(c.width,c.conv_block,c.taps,c.conv_group)

    def forward(self,x,h,delta):
        c = self.c
        query, coefficients = self.attn_conv.prepare(self.q_norm(x+delta))
        def split(t):
            return t.unflatten(-1,(-1,c.dim)).transpose(1,2)
        q,k,v = split(self.q_proj(query)),split(self.k_proj(h)),split(self.v_proj(h))
        if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
            # No dense S x H attention matrix, even on 226k histories.
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                values = F.scaled_dot_product_attention(q,k,v,enable_gqa=True)
        else:
            values = F.scaled_dot_product_attention(q,k,v,enable_gqa=True)
        read = self.out_proj(values.transpose(1,2).flatten(2))
        delta = delta + self.attn_conv.finish(read,coefficients)
        query, coefficients = self.ffn_conv.prepare(self.ffn_norm(x+delta))
        ffn = self.down_proj(F.silu(self.gate_proj(query))*self.up_proj(query))
        return delta + self.ffn_scale.to(delta.dtype).tanh()*self.ffn_conv.finish(ffn,coefficients)

class SummaryMemory(nn.Module):
    def __init__(self,c=Geometry()):
        super().__init__()
        if c.heads*c.dim!=c.width or c.heads%c.kv_heads or c.layers<1:
            raise ValueError('Invalid attention geometry')
        self.config=c
        self.layers=nn.ModuleList(Read(c,i==0) for i in range(c.layers))

    def forward(self,summary,history):
        if (summary.ndim!=3 or history.ndim!=3 or summary.shape[0]!=history.shape[0]
            or summary.size(-1)!=history.size(-1) or history.size(-1)!=self.config.width
            or min(summary.size(1),history.size(1))<1):
            raise ValueError('Expected nonempty [B,S,d] and [B,H,d]')
        weight = self.layers[0].q_proj.weight
        summary = summary.to(weight)
        history = history.to(weight)
        n=summary.size(1)
        # Only the convolution needs a complete block. No padding is used as
        # a key/value. Its causal taps cannot feed right padding into the body.
        x=F.pad(summary.detach(),(0,0,0,(-n)%self.config.conv_block))
        delta=torch.zeros_like(x)
        for read in self.layers:
            delta=read(x,history.detach(),delta)
        return delta[:,:n].contiguous()


def build_glm_writeback(config):
    c = config['compressor']
    if (config.get('schema') != 'remory_glm53_summary_concat_v1'
            or config.get('feature_view') != 'final_causal_hidden_states'
            or c != dict(architecture='SummaryMemory', target_hidden_size=4096,
                         geometry=vars(Geometry()))):
        raise ValueError('unsupported GLM summary-concat architecture')
    with torch.device('meta'):
        return SummaryMemory()
