import torch
from torch import nn

def round_ste(x: torch.Tensor):
    return (x.round() - x).detach() + x

class BaseQuantizer(nn.Module):
    def __init__(self, n_bits, granularity, symmetric, group_size, pack=False, round_zeros=True, ste=False):
        super().__init__()
        self.n_bits, self.symmetric, self.group_size = n_bits, symmetric, group_size
        self.qmin = 0 if not symmetric else -(2**(n_bits-1))
        self.qmax = 2**n_bits - 1 if not symmetric else 2**(n_bits-1) - 1
        self.round_zeros, self.round_func = round_zeros, (round_ste if ste else torch.round)

    def get_params(self, x):
        if not self.symmetric:
            mx, mn = x.amax(dim=-1, keepdim=True), x.amin(dim=-1, keepdim=True)
            s = torch.clamp((mx - mn) / self.qmax, min=1e-5)
            z = torch.clamp(torch.round(-mn / s), self.qmin, self.qmax) if self.round_zeros else -mn
        else:
            s = torch.clamp(x.abs().amax(dim=-1, keepdim=True) / self.qmax, min=1e-5)
            z = 0
        return s, z

    def fake_quant(self, x):
        if self.n_bits >= 16: return x
        shape = x.shape
        x = x.reshape(-1, self.group_size) if self.group_size > 0 else x.reshape(-1, shape[-1])
        s, z = self.get_params(x)
        if self.round_zeros:
            x = (torch.clamp(self.round_func(x / s) + z, self.qmin, self.qmax) - z) * s
        else:
            x = torch.clamp(self.round_func((x + z) / s), self.qmin, self.qmax) * s - z
        return x.reshape(shape).to(torch.bfloat16)

    def forward(self, x):
        return self.fake_quant(x)

class UntrainableQuantizer(BaseQuantizer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
