import torch
import torch.nn as nn
import sys
# sys.path.append('/home/jthe/FFTformer')
from thop import profile
from einops import rearrange

def default_conv(in_channels, out_channels, kernel_size, bias=True):
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=(kernel_size//2), bias=bias)

class ResBlock(nn.Module):
    def __init__(
        self, conv, n_feats, kernel_size,
        bias=True, bn=False, act=nn.GELU(), res_scale=1):

        super(ResBlock, self).__init__()
        m = []
        for i in range(2):
            m.append(conv(n_feats, n_feats, kernel_size, bias=bias))
            if bn:
                m.append(nn.BatchNorm2d(n_feats))
            if i == 0:
                m.append(act)

        self.body = nn.Sequential(*m)
        # self.res_scale = res_scale

    def forward(self, x):
        res = self.body(x)
        res += x
        return res
    

class HazeEncoder(nn.Module):
    def __init__(self,n_feats = 64, n_encoder_res = 6, bn = False):
        super(HazeEncoder, self).__init__()
        E1=[nn.Conv2d(48, n_feats, kernel_size=3, padding=1),
            nn.GELU()]
        E2=[
            ResBlock(
                default_conv, n_feats, kernel_size=3, bn=bn
            ) for _ in range(n_encoder_res)
        ]
        E3=[
            nn.Conv2d(n_feats, n_feats * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(n_feats * 2, n_feats * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(n_feats * 2, n_feats * 4, kernel_size=3, padding=1),
            nn.GELU(),
        ]
        E=E1+E2+E3
        self.E = nn.Sequential(
            *E
        )
        
        self.pixel_unshuffle = nn.PixelUnshuffle(4)

    def forward(self, x):
        x = self.pixel_unshuffle(x)
        fea = self.E(x)
        # print(fea.shape)
        return fea

class LE_arch(nn.Module):
    def __init__(self,n_feats = 64, n_encoder_res = 6, bn = False):
        super(LE_arch, self).__init__()
        E1=[nn.Conv2d(96, n_feats, kernel_size=3, padding=1),
            nn.GELU()]
        E2=[
            ResBlock(
                default_conv, n_feats, kernel_size=3, bn=bn
            ) for _ in range(n_encoder_res)
        ]
        E3=[
            nn.Conv2d(n_feats, n_feats * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(n_feats * 2, n_feats * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(n_feats * 2, n_feats * 4, kernel_size=3, padding=1),
            nn.GELU(),
        ]
        E=E1+E2+E3
        self.E = nn.Sequential(
            *E
        )
        
        self.pixel_unshuffle = nn.PixelUnshuffle(4)

    def forward(self, x,gt):
        gt0 = self.pixel_unshuffle(gt)
        x0 = self.pixel_unshuffle(x)
        x = torch.cat([x0, gt0], dim=1)
        fea = self.E(x)
        # print(fea.shape)
        return fea
    
class CleanEncoderV4(nn.Module):
    def __init__(self,n_feats = 64, n_encoder_res = 6, bn = False):
        super(CleanEncoderV4, self).__init__()
        E1=[nn.Conv2d(96, n_feats, kernel_size=3, padding=1),
            nn.GELU()]
        E2=[
            ResBlock(
                default_conv, n_feats, kernel_size=3, bn=bn
            ) for _ in range(n_encoder_res)
        ]
        E3=[
            nn.Conv2d(n_feats, n_feats * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(n_feats * 2, n_feats * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(n_feats * 2, 4, kernel_size=3, padding=1),
            nn.GELU(),
        ]
        E=E1+E2+E3
        self.E = nn.Sequential(
            *E
        )
        
        self.pixel_unshuffle = nn.PixelUnshuffle(4)

    def forward(self, x,gt):
        gt0 = self.pixel_unshuffle(gt)
        x0 = self.pixel_unshuffle(x)
        x = torch.cat([x0, gt0], dim=1)
        fea = self.E(x)
        return fea

class CleanEncoderV5(nn.Module):
    def __init__(self,n_feats = 64, n_encoder_res = 6, bn = False):
        super(CleanEncoderV5, self).__init__()
        E1=[nn.Conv2d(96, n_feats, kernel_size=3, padding=1),
            nn.GELU()]
        E2=[
            ResBlock(
                default_conv, n_feats, kernel_size=3, bn=bn
            ) for _ in range(n_encoder_res)
        ]
        E3=[
            nn.Conv2d(n_feats, n_feats * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(n_feats * 2, n_feats * 2, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(n_feats * 2, 4, kernel_size=3, padding=1),
            nn.GELU(),
        ]
        E=E1+E2+E3
        self.E = nn.Sequential(
            *E
        )
        
        self.pixel_unshuffle = nn.PixelUnshuffle(4)

    def forward(self, x,gt):
        gt0 = self.pixel_unshuffle(gt)
        x0 = self.pixel_unshuffle(x)
        x = torch.cat([x0, gt0], dim=1)
        fea = self.E(x)
        return fea

# class CleanEncoderV6(nn.Module):
#     def __init__(self,n_feats = 64, n_encoder_res = 4, bn = False):
#         super(CleanEncoderV6, self).__init__()
#         E1=[nn.Conv2d(96, n_feats, kernel_size=3, padding=1),
#             nn.GELU()]
#         E2=[
#             MambaBlock(dim=n_feats, idx=1),
#             MambaBlock(dim=n_feats, idx=2),
#             MambaBlock(dim=n_feats, idx=3),
#             MambaBlock(dim=n_feats, idx=4),
#             MambaBlock(dim=n_feats, idx=1),
#             MambaBlock(dim=n_feats, idx=2),
#             MambaBlock(dim=n_feats, idx=3),
#             MambaBlock(dim=n_feats, idx=4),
#         ]
#         E3=[
#             nn.Conv2d(n_feats, n_feats * 2, kernel_size=3, padding=1),
#             nn.GELU(),
#             nn.Conv2d(n_feats * 2, n_feats * 2, kernel_size=3, stride=2, padding=1),
#             nn.GELU(),
#             nn.Conv2d(n_feats * 2, 4, kernel_size=3, padding=1),
#             nn.GELU(),
#         ]
#         E=E1+E2+E3
#         self.E = nn.Sequential(
#             *E
#         )
        
#         self.pixel_unshuffle = nn.PixelUnshuffle(4)

#     def forward(self, x,gt):
#         gt0 = self.pixel_unshuffle(gt)
#         x0 = self.pixel_unshuffle(x)
#         x = torch.cat([x0, gt0], dim=1)
#         fea = self.E(x)
#         return fea
    
class HazeEncoderV4(nn.Module):
    def __init__(self,n_feats = 64, n_encoder_res = 6, bn = False):
        super(HazeEncoderV4, self).__init__()
        E1=[nn.Conv2d(48, n_feats, kernel_size=3, padding=1),
            nn.GELU()]
        E2=[
            ResBlock(
                default_conv, n_feats, kernel_size=3, bn=bn
            ) for _ in range(n_encoder_res)
        ]
        E3=[
            nn.Conv2d(n_feats, n_feats * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(n_feats * 2, n_feats * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(n_feats * 2,  4, kernel_size=3, padding=1),
            nn.GELU(),
        ]
        E=E1+E2+E3
        self.E = nn.Sequential(
            *E
        )
        
        self.pixel_unshuffle = nn.PixelUnshuffle(4)

    def forward(self, x):
        x = self.pixel_unshuffle(x)
        fea = self.E(x)
        # print(fea.shape)
        return fea

class HazeEncoderV5(nn.Module):
    def __init__(self,n_feats = 64, n_encoder_res = 6, bn = False):
        super(HazeEncoderV5, self).__init__()
        E1=[nn.Conv2d(48, n_feats, kernel_size=3, padding=1),
            nn.GELU()]
        E2=[
            ResBlock(
                default_conv, n_feats, kernel_size=3, bn=bn
            ) for _ in range(n_encoder_res)
        ]
        E3=[
            nn.Conv2d(n_feats, n_feats * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(n_feats * 2, n_feats * 2, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(n_feats * 2,  4, kernel_size=3, padding=1),
            nn.GELU(),
        ]
        E=E1+E2+E3
        self.E = nn.Sequential(
            *E
        )
        
        self.pixel_unshuffle = nn.PixelUnshuffle(4)

    def forward(self, x):
        x = self.pixel_unshuffle(x)
        fea = self.E(x)
        # print(fea.shape)
        return fea
    
# class HazeEncoderV6(nn.Module):
#     def __init__(self,n_feats = 64, n_encoder_res = 6, bn = False):
#         super(HazeEncoderV6, self).__init__()
#         E1=[nn.Conv2d(48, n_feats, kernel_size=3, padding=1),
#             nn.GELU()]
#         E2=[
#             MambaBlock(dim=n_feats, idx=1),
#             MambaBlock(dim=n_feats, idx=2),
#             MambaBlock(dim=n_feats, idx=3),
#             MambaBlock(dim=n_feats, idx=4),
#             MambaBlock(dim=n_feats, idx=1),
#             MambaBlock(dim=n_feats, idx=2),
#             MambaBlock(dim=n_feats, idx=3),
#             MambaBlock(dim=n_feats, idx=4),
#         ]
#         E3=[
#             nn.Conv2d(n_feats, n_feats * 2, kernel_size=3, padding=1),
#             nn.GELU(),
#             nn.Conv2d(n_feats * 2, n_feats * 2, kernel_size=3, stride=2, padding=1),
#             nn.GELU(),
#             nn.Conv2d(n_feats * 2,  4, kernel_size=3, padding=1),
#             nn.GELU(),
#         ]
#         E=E1+E2+E3
#         self.E = nn.Sequential(
#             *E
#         )
        
#         self.pixel_unshuffle = nn.PixelUnshuffle(4)

#     def forward(self, x):
#         x = self.pixel_unshuffle(x)
#         fea = self.E(x)
#         # print(fea.shape)
#         return fea
    
if __name__ == '__main__':
    net = CleanEncoderV6(
    ).cuda()

    input = torch.randn((1, 3, 256, 256)).cuda()
    flops, params = profile(net, (input, input))
    print('FLOPs = ' + str(flops / 1000 ** 3) + 'G')
    print('Params = ' + str(params / 1000 ** 2) + 'M')

    out = net(input, input)
    print(out.shape)
