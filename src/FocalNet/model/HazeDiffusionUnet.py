import torch
import math
from thop import profile
from torch import einsum, nn
import torch.nn.functional as F
from functools import partial
from einops import rearrange, reduce
from einops.layers.torch import Rearrange
from .LatentEncoder import HazeEncoderV4, HazeEncoderV5

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d

class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        var = torch.var(x, dim=1, unbiased=False, keepdim=True)
        mean = torch.mean(x, dim=1, keepdim=True)
        return (x - mean) * (var + eps).rsqrt() * self.g
    
class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x


def Upsample(dim, dim_out=None):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.Conv2d(dim, default(dim_out, dim), 3, padding=1)
    )

def Downsample(dim, dim_out=None):
    return nn.Conv2d(dim, default(dim_out, dim), 4, 2, 1)


class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        var = torch.var(x, dim=1, unbiased=False, keepdim=True)
        mean = torch.mean(x, dim=1, keepdim=True)
        return (x - mean) * (var + eps).rsqrt() * self.g


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = LayerNorm(dim)

    def forward(self, x):
        x = self.norm(x)
        return self.fn(x)
    
class LinearAttention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)

        self.to_out = nn.Sequential(
            nn.Conv2d(hidden_dim, dim, 1),
            LayerNorm(dim)
        )

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: rearrange(
            t, 'b (h c) x y -> b h c (x y)', h=self.heads), qkv)

        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)

        q = q * self.scale
        v = v / (h * w)

        context = torch.einsum('b h d n, b h e n -> b h d e', k, v)

        out = torch.einsum('b h d e, b h d n -> b h e n', context, q)
        out = rearrange(out, 'b h c (x y) -> b (h c) x y',
                        h=self.heads, x=h, y=w)
        return self.to_out(out)


class Attention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads

        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: rearrange(
            t, 'b (h c) x y -> b h c (x y)', h=self.heads), qkv)

        q = q * self.scale

        sim = einsum('b h d i, b h d j -> b h i j', q, k)
        attn = sim.softmax(dim=-1)
        out = einsum('b h i j, b h d j -> b h i d', attn, v)

        out = rearrange(out, 'b h (x y) d -> b (h d) x y', x=h, y=w)
        return self.to_out(out)

class WeightStandardizedConv2d(nn.Conv2d):
    """
    https://arxiv.org/abs/1903.10520
    weight standardization purportedly works synergistically with group normalization
    """

    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3

        weight = self.weight
        mean = reduce(weight, 'o ... -> o 1 1 1', 'mean')
        var = reduce(weight, 'o ... -> o 1 1 1',
                     partial(torch.var, unbiased=False))
        normalized_weight = (weight - mean) * (var + eps).rsqrt()

        return F.conv2d(x, normalized_weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=8):
        super().__init__()
        self.proj = WeightStandardizedConv2d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)

        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift

        x = self.act(x)
        return x
    
class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, *, time_emb_dim=None, groups=8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, dim_out * 2)
        ) if exists(time_emb_dim) else None

        self.block1 = Block(dim, dim_out, groups=groups)
        self.block2 = Block(dim_out, dim_out, groups=groups)
        self.res_conv = nn.Conv2d(
            dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None):

        scale_shift = None
        if exists(self.mlp) and exists(time_emb):
            time_emb = self.mlp(time_emb)
            time_emb = rearrange(time_emb, 'b c -> b c 1 1')
            scale_shift = time_emb.chunk(2, dim=1)

        h = self.block1(x, scale_shift=scale_shift)

        h = self.block2(h)

        return h + self.res_conv(x)

class RandomOrLearnedSinusoidalPosEmb(nn.Module):
    """ following @crowsonkb 's lead with random (learned optional) sinusoidal pos emb """
    """ https://github.com/crowsonkb/v-diffusion-jax/blob/master/diffusion/models/danbooru_128.py#L8 """

    def __init__(self, dim, is_random=False):
        super().__init__()
        assert (dim % 2) == 0
        half_dim = dim // 2
        self.weights = nn.Parameter(torch.randn(
            half_dim), requires_grad=not is_random)

    def forward(self, x):
        x = rearrange(x, 'b -> b 1')
        freqs = x * rearrange(self.weights, 'd -> 1 d') * 2 * math.pi
        fouriered = torch.cat((freqs.sin(), freqs.cos()), dim=-1)
        fouriered = torch.cat((x, fouriered), dim=-1)
        return fouriered

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class Unet(nn.Module):
    def __init__(
        self,
        dim=32,
        init_dim=None,
        out_dim=None,
        dim_mults=(1, 2, 4, 4),
        channels=4,
        self_condition=False,
        resnet_block_groups=2,
        learned_variance=False,
        learned_sinusoidal_cond=False,
        random_fourier_features=False,
        learned_sinusoidal_dim=16,
    ):
        super().__init__()

        # determine dimensions

        self.channels = channels
        self.self_condition = self_condition
        # input_channels = channels*2
        input_channels = channels*2

        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv2d(input_channels, init_dim, 7, padding=3)

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        block_klass = partial(ResnetBlock, groups=resnet_block_groups)

        # time embeddings

        time_dim = dim * 4

        self.random_or_learned_sinusoidal_cond = learned_sinusoidal_cond or random_fourier_features

        if self.random_or_learned_sinusoidal_cond:
            sinu_pos_emb = RandomOrLearnedSinusoidalPosEmb(
                learned_sinusoidal_dim, random_fourier_features)
            fourier_dim = learned_sinusoidal_dim + 1
        else:
            sinu_pos_emb = SinusoidalPosEmb(dim)
            fourier_dim = dim

        self.time_mlp = nn.Sequential(
            sinu_pos_emb,
            nn.Linear(fourier_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        # layers

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)

            self.downs.append(nn.ModuleList([
                block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                Residual(PreNorm(dim_in, LinearAttention(dim_in))),
                Downsample(dim_in, dim_out) if not is_last else nn.Conv2d(
                    dim_in, dim_out, 3, padding=1)
            ]))

        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)
        self.mid_attn = Residual(PreNorm(mid_dim, Attention(mid_dim)))
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)

            self.ups.append(nn.ModuleList([
                block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim),
                block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim),
                Residual(PreNorm(dim_out, LinearAttention(dim_out))),
                Upsample(dim_out, dim_in) if not is_last else nn.Conv2d(
                    dim_out, dim_in, 3, padding=1)
            ]))

        default_out_dim = channels * (1 if not learned_variance else 2)
        self.out_dim = default(out_dim, default_out_dim)

        self.final_res_block = block_klass(dim * 2, dim, time_emb_dim=time_dim)
        self.final_conv = nn.Conv2d(dim, self.out_dim, 1)

    def forward(self, img1, img2, time):
        x = torch.cat([img1, img2], dim=1)
    # def forward(self, x, time):
        x = self.init_conv(x)
        r = x.clone()

        t = self.time_mlp(time)

        h = []

        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t)
            h.append(x)

            x = block2(x, t)
            x = attn(x)
            h.append(x)

            x = downsample(x)

        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)

        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, t)

            x = torch.cat((x, h.pop()), dim=1)
            x = block2(x, t)
            x = attn(x)

            x = upsample(x)

        x = torch.cat((x, r), dim=1)

        x = self.final_res_block(x, t)
        return self.final_conv(x)

class HazeDiffusion(nn.Module):
    def __init__(self, total_timestamps=5):
        super().__init__()
        self.tm_model = Unet()
        self.al_noise_model = Unet()
        self.condition_encoder = HazeEncoderV4()
        self.total_timestamps = total_timestamps
        alphas = torch.linspace(0, 1, self.total_timestamps, dtype=torch.float32)
        time_stamps_list = torch.tensor([torch.tensor(i) for i in range(self.total_timestamps-1, 0, -1)])

        self.register_buffer("alphas", alphas)                    # shape [T]
        self.register_buffer("time_stamps_list", time_stamps_list)

    def _compute_tm(
        self, tm_cofficient: torch.Tensor
    ) -> torch.Tensor:
        """r = exp(-α_t * γd). Shapes broadcast as [B, D]."""
        return torch.exp(-self.alphas[1] * tm_cofficient)
    
    def _beta_bar(
        self, r: torch.Tensor, t_int: torch.Tensor
    ) -> torch.Tensor:
        """
        β̄_t(x) = (1-r) * sqrt((1 - r^{2t}) / (1 - r^2)).
        t_scalar must be shape [B, 1]  (float).
        """
        # print(r.shape, t_int.shape)
        # t_float = t_int.float().unsqueeze(1) 
        r_pow_2t = r.pow(2 * t_int)                 # (r^{2t})
        num   = (1.0 - r) * (1.0 - r_pow_2t)
        denom = 1.0 + r
        return torch.sqrt(num / (denom + 1e-12) + 1e-12)
    
    def one_step_diffusion(self, hazy_feat):
        B, C, H, W = hazy_feat.shape
        device = hazy_feat.device
        # 1. sample random timestep per sample
        t_int = torch.full(
            (1,),                        # shape [B]
            self.total_timestamps - 1,   # 固定索引 = T‑1
            dtype=torch.long,
            device=device,
        )                                # [B]

        tm_coffecient = self.tm_model(hazy_feat, hazy_feat, t_int)   # [B,D]

        r = self._compute_tm(tm_coffecient)  

        beta_bar = self._beta_bar(r, t_int) 

        eps = torch.randn_like(hazy_feat)

        noisy_feat = hazy_feat + beta_bar * eps 

        return noisy_feat

    def forward(self, img):
        z_haze = self.condition_encoder(img)
        # print(z_haze.shape)
        # print(z_haze.shape)
        # Forward Process
        z_T = self.one_step_diffusion(z_haze)

        z_t = z_T
        # Reverse Process
        for i in self.time_stamps_list:
            # if i.item() == 4:
            #     # print("break")
            #     break
            t = i.unsqueeze(0)
            pred_tm = self.tm_model(z_t, z_haze, t)
            pred_noise = self.al_noise_model(z_t, z_haze, t)

            tm = self._compute_tm(pred_tm)
            z_t = (z_t - pred_noise*(1.0 - tm))/tm
        return z_t

class HazeOnlyDiffusion(nn.Module):
    def __init__(self, total_timestamps=5):
        super().__init__()
        self.tm_model = Unet()
        self.al_model = Unet()
        self.condition_encoder = HazeEncoderV4()
        self.total_timestamps = total_timestamps
        alphas = torch.linspace(0, 1, self.total_timestamps, dtype=torch.float32)
        time_stamps_list = torch.tensor([torch.tensor(i) for i in range(self.total_timestamps-1, 0, -1)])

        self.register_buffer("alphas", alphas)                    # shape [T]
        self.register_buffer("time_stamps_list", time_stamps_list)

    def _compute_tm(
        self, tm_cofficient: torch.Tensor
    ) -> torch.Tensor:
        """r = exp(-α_t * γd). Shapes broadcast as [B, D]."""
        return torch.exp(-self.alphas[1] * tm_cofficient)
    
    def _beta_bar(
        self, r: torch.Tensor, t_int: torch.Tensor
    ) -> torch.Tensor:
        """
        β̄_t(x) = (1-r) * sqrt((1 - r^{2t}) / (1 - r^2)).
        t_scalar must be shape [B, 1]  (float).
        """
        # print(r.shape, t_int.shape)
        # t_float = t_int.float().unsqueeze(1) 
        r_pow_2t = r.pow(2 * t_int)                 # (r^{2t})
        num   = (1.0 - r) * (1.0 - r_pow_2t)
        denom = 1.0 + r
        return torch.sqrt(num / (denom + 1e-12) + 1e-12)
    
    def one_step_diffusion(self, hazy_feat):
        B, C, H, W = hazy_feat.shape
        device = hazy_feat.device
        # 1. sample random timestep per sample
        t_int = torch.full(
            (1,),                        # shape [B]
            self.total_timestamps - 1,   # 固定索引 = T‑1
            dtype=torch.long,
            device=device,
        )                                # [B]

        tm_coffecient = self.tm_model(hazy_feat, hazy_feat, t_int)   # [B,D]

        r = self._compute_tm(tm_coffecient)  

        beta_bar = self._beta_bar(r, t_int) 

        eps = torch.randn_like(hazy_feat)

        noisy_feat = hazy_feat + beta_bar * eps 

        return noisy_feat

    def forward(self, img):
        z_haze = self.condition_encoder(img)
        # print(z_haze.shape)
        # print(z_haze.shape)
        # Forward Process

        z_t = z_haze
        # Reverse Process
        for i in self.time_stamps_list:
            # if i.item() == 2:
            #     # print("break")
            #     break
            t = i.unsqueeze(0)
            pred_tm = self.tm_model(z_t, z_haze, t)
            pred_al = self.tm_model(z_t, z_haze, t)
            tm = self._compute_tm(pred_tm)
            z_t = (z_t - pred_al*(1.0 - tm))/tm
        return z_t
    
class HazeDiffusionV5(nn.Module):
    def __init__(self, total_timestamps=5, grid_flag=False, train_size=256):
        super().__init__()
        self.grid_flag = grid_flag
        self.kernel_size = [train_size, train_size]
        self.overlap_size = [32, 32]
        self.tm_model = Unet()
        self.al_noise_model = Unet()
        self.condition_encoder = HazeEncoderV5()
        self.total_timestamps = total_timestamps
        alphas = torch.linspace(0, 1, self.total_timestamps, dtype=torch.float32)
        time_stamps_list = torch.tensor([torch.tensor(i) for i in range(self.total_timestamps-1, 0, -1)])

        self.register_buffer("alphas", alphas)                    # shape [T]
        self.register_buffer("time_stamps_list", time_stamps_list)

    def _compute_tm(
        self, tm_cofficient: torch.Tensor
    ) -> torch.Tensor:
        """r = exp(-α_t * γd). Shapes broadcast as [B, D]."""
        return torch.exp(-self.alphas[1] * tm_cofficient)
    
    def _beta_bar(
        self, r: torch.Tensor, t_int: torch.Tensor
    ) -> torch.Tensor:
        """
        β̄_t(x) = (1-r) * sqrt((1 - r^{2t}) / (1 - r^2)).
        t_scalar must be shape [B, 1]  (float).
        """
        # print(r.shape, t_int.shape)
        # t_float = t_int.float().unsqueeze(1) 
        r_pow_2t = r.pow(2 * t_int)                 # (r^{2t})
        num   = (1.0 - r) * (1.0 - r_pow_2t)
        denom = 1.0 + r
        return torch.sqrt(num / (denom + 1e-12) + 1e-12)
    
    def one_step_diffusion(self, hazy_feat):
        B, C, H, W = hazy_feat.shape
        device = hazy_feat.device
        # 1. sample random timestep per sample
        t_int = torch.full(
            (1,),                        # shape [B]
            self.total_timestamps - 1,   # 固定索引 = T‑1
            dtype=torch.long,
            device=device,
        )                                # [B]

        tm_coffecient = self.tm_model(hazy_feat, hazy_feat, t_int)   # [B,D]

        r = self._compute_tm(tm_coffecient)  

        beta_bar = self._beta_bar(r, t_int) 

        eps = torch.randn_like(hazy_feat)

        noisy_feat = hazy_feat + beta_bar * eps 

        return noisy_feat

    def grids(self, x):
        b, c, h, w = x.shape
        self.original_size = (b, c, h, w)
        assert b == 1
        k1, k2 = self.kernel_size
        k1 = min(h, k1)
        k2 = min(w, k2)
        overlap_size = self.overlap_size  # (64, 64)

        stride = (k1 - overlap_size[0], k2 - overlap_size[1])
        self.stride = stride
        num_row = (h - overlap_size[0] - 1) // stride[0] + 1
        num_col = (w - overlap_size[1] - 1) // stride[1] + 1
        self.nr = num_row
        self.nc = num_col

        # import math
        step_j = k2 if num_col == 1 else stride[1]  # math.ceil((w - stride[1]) / (num_col - 1) - 1e-8)
        step_i = k1 if num_row == 1 else stride[0]  # math.ceil((h - stride[0]) / (num_row - 1) - 1e-8)

        parts = []
        idxes = []
        i = 0  # 0~h-1
        last_i = False
        self.ek1, self.ek2 = None, None
        while i < h and not last_i:
            j = 0
            if i + k1 >= h:
                # if not self.ek1:
                #     # print(step_i, i, k1, h)
                #     self.ek1 = i + k1 - h # - self.overlap_size[0]
                i = h - k1
                last_i = True

            last_j = False
            while j < w and not last_j:
                if j + k2 >= w:
                    # if not self.ek2:
                    #     self.ek2 = j + k2 - w # + self.overlap_size[1]
                    j = w - k2
                    last_j = True
                parts.append(x[:, :, i:i + k1, j:j + k2])
                idxes.append({'i': i, 'j': j})
                j = j + step_j
            i = i + step_i

        parts = torch.cat(parts, dim=0)
        self.idxes = idxes
        return parts

    def forward(self, img):
        if self.grid_flag:
            img = self.grids(img)
        z_haze = self.condition_encoder(img)
        # print(z_haze.shape)
        # print(z_haze.shape)
        # Forward Process
        z_T = self.one_step_diffusion(z_haze)

        z_t = z_T
        # Reverse Process
        for i in self.time_stamps_list:
            # if i.item() == 2:
            #     # print("break")
            #     break
            t = i.unsqueeze(0)
            pred_tm = self.tm_model(z_t, z_haze, t)
            pred_noise = self.al_noise_model(z_t, z_haze, t)

            tm = self._compute_tm(pred_tm)
            z_t = (z_t - pred_noise*(1.0 - tm))/tm
        return z_t

class HazeDiffusionV6(nn.Module):
    def __init__(self, total_timestamps=5):
        super().__init__()
        self.tm_model = Unet()
        self.al_noise_model = Unet()
        self.condition_encoder = HazeEncoderV6()
        self.total_timestamps = total_timestamps
        alphas = torch.linspace(0, 1, self.total_timestamps, dtype=torch.float32)
        time_stamps_list = torch.tensor([torch.tensor(i) for i in range(self.total_timestamps-1, 0, -1)])

        self.register_buffer("alphas", alphas)                    # shape [T]
        self.register_buffer("time_stamps_list", time_stamps_list)

    def _compute_tm(
        self, tm_cofficient: torch.Tensor
    ) -> torch.Tensor:
        """r = exp(-α_t * γd). Shapes broadcast as [B, D]."""
        return torch.exp(-self.alphas[1] * tm_cofficient)
    
    def _beta_bar(
        self, r: torch.Tensor, t_int: torch.Tensor
    ) -> torch.Tensor:
        """
        β̄_t(x) = (1-r) * sqrt((1 - r^{2t}) / (1 - r^2)).
        t_scalar must be shape [B, 1]  (float).
        """
        # print(r.shape, t_int.shape)
        # t_float = t_int.float().unsqueeze(1) 
        r_pow_2t = r.pow(2 * t_int)                 # (r^{2t})
        num   = (1.0 - r) * (1.0 - r_pow_2t)
        denom = 1.0 + r
        return torch.sqrt(num / (denom + 1e-12) + 1e-12)
    
    def one_step_diffusion(self, hazy_feat):
        B, C, H, W = hazy_feat.shape
        device = hazy_feat.device
        # 1. sample random timestep per sample
        t_int = torch.full(
            (1,),                        # shape [B]
            self.total_timestamps - 1,   # 固定索引 = T‑1
            dtype=torch.long,
            device=device,
        )                                # [B]

        tm_coffecient = self.tm_model(hazy_feat, hazy_feat, t_int)   # [B,D]

        r = self._compute_tm(tm_coffecient)  

        beta_bar = self._beta_bar(r, t_int) 

        eps = torch.randn_like(hazy_feat)

        noisy_feat = hazy_feat + beta_bar * eps 

        return noisy_feat

    def forward(self, img):
        z_haze = self.condition_encoder(img)
        # print(z_haze.shape)
        # print(z_haze.shape)
        # Forward Process
        z_T = self.one_step_diffusion(z_haze)

        z_t = z_T
        # Reverse Process
        for i in self.time_stamps_list:
            # if i.item() == 4:
            #     # print("break")
            #     break
            t = i.unsqueeze(0)
            pred_tm = self.tm_model(z_t, z_haze, t)
            pred_noise = self.al_noise_model(z_t, z_haze, t)

            tm = self._compute_tm(pred_tm)
            z_t = (z_t - pred_noise*(1.0 - tm))/tm
        return z_t
    

class HazeDiffusionAbBeta(nn.Module):
    def __init__(self, total_timestamps=5):
        super().__init__()
        self.tm_model = Unet()
        self.al_noise_model = Unet()
        self.condition_encoder = HazeEncoderV4()
        self.total_timestamps = total_timestamps
        alphas = torch.linspace(0, 1, self.total_timestamps, dtype=torch.float32)
        time_stamps_list = torch.tensor([torch.tensor(i) for i in range(self.total_timestamps-1, 0, -1)])

        self.register_buffer("alphas", alphas)                    # shape [T]
        self.register_buffer("time_stamps_list", time_stamps_list)

    def _compute_tm(
        self, tm_cofficient: torch.Tensor
    ) -> torch.Tensor:
        """r = exp(-α_t * γd). Shapes broadcast as [B, D]."""
        return torch.exp(-self.alphas[1] * tm_cofficient)
    
    def _beta_bar(
        self, r: torch.Tensor, t_int: torch.Tensor
    ) -> torch.Tensor:
        """
        β̄_t(x) = (1-r) * sqrt((1 - r^{2t}) / (1 - r^2)).
        t_scalar must be shape [B, 1]  (float).
        """
        # print(r.shape, t_int.shape)
        # t_float = t_int.float().unsqueeze(1) 
        r_pow_2t = r.pow(2 * t_int)                 # (r^{2t})
        num   = (1.0 - r) * (1.0 - r_pow_2t)
        denom = 1.0 + r
        return torch.sqrt(num / (denom + 1e-12) + 1e-12)
    
    def one_step_diffusion(self, hazy_feat):
        B, C, H, W = hazy_feat.shape
        device = hazy_feat.device
        # 1. sample random timestep per sample
        # t_int = torch.full(
        #     (1,),                        # shape [B]
        #     self.total_timestamps - 1,   # 固定索引 = T‑1
        #     dtype=torch.long,
        #     device=device,
        # )                                # [B]

        # tm_coffecient = self.tm_model(hazy_feat, hazy_feat, t_int)   # [B,D]

        # r = self._compute_tm(tm_coffecient)  

        # beta_bar = self._beta_bar(r, t_int) 

        eps = torch.randn_like(hazy_feat)

        noisy_feat = hazy_feat + 0.30*eps 

        return noisy_feat

    def forward(self, img):
        z_haze = self.condition_encoder(img)
        # print(z_haze.shape)
        # print(z_haze.shape)
        # Forward Process
        z_T = self.one_step_diffusion(z_haze)

        z_t = z_T
        # Reverse Process
        for i in self.time_stamps_list:
            # if i.item() == 2:
            #     # print("break")
            #     break
            t = i.unsqueeze(0)
            pred_tm = self.tm_model(z_t, z_haze, t)
            pred_noise = self.al_noise_model(z_t, z_haze, t)

            tm = self._compute_tm(pred_tm)
            z_t = (z_t - pred_noise*(1.0 - tm))/tm
        return z_t

if __name__ == '__main__':
    net = HazeDiffusion(
    ).cuda()

    input = torch.randn((1, 3, 800, 1200)).cuda()
    b, c, h, w = input.shape
    h_n = (32 - h % 32) % 32
    w_n = (32 - w % 32) % 32
    input = torch.nn.functional.pad(input, (0, w_n, 0, h_n), mode='reflect')
    print(input.shape)
    flops, params = profile(net, (input,))
    print('FLOPs = ' + str(flops / 1000 ** 3) + 'G')
    print('Params = ' + str(params / 1000 ** 2) + 'M')
    output = net(input)
    print(output.shape)