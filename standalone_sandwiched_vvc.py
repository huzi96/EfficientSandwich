import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Callable, Optional, Literal
import argparse
import os
import sys
import subprocess as sp
import shutil

######################## Color Conversion Utils ##############################

BT601_RGB2YUV_MAT = np.array(
    [[0.299, 0.587, 0.114],
     [-0.168736, -0.331264, 0.5],
     [0.5, -0.418688, -0.081312]])

BT601_YUV2RGB_MAT = np.array(
    [[1.0, 0.0, 1.402],
     [1.0, -0.344136, -0.714136],
     [1.0, 1.772, 0.0]])

class RGB2YUV(nn.Module):
    """RGB to YUV conversion module.
    
    Assume input is torch Tensor in range [0, 255]."""
    def __init__(self, bit_depth=8):
        super(RGB2YUV, self).__init__()
        self.bit_depth = bit_depth
        rgb2yuv_mat = torch.from_numpy(BT601_RGB2YUV_MAT).float()
        if self.bit_depth == 10:
            uv_offset = torch.tensor([0, 512, 512]).float()
        else:
            uv_offset = torch.tensor([0, 128, 128]).float()
        self.register_buffer('rgb2yuv_mat', rgb2yuv_mat)
        self.register_buffer('uv_offset', uv_offset)
    
    def forward(self, x):
        '''Convert RGB image to YUV image.'''
        yuv = torch.einsum('bchw,cd->bdhw', x, self.rgb2yuv_mat.t())
        return yuv + self.uv_offset.view(1, 3, 1, 1)
    
class YUV2RGB(nn.Module):
    """YUV to RGB conversion module.
    
    Assume input is torch Tensor in range [0, 255]."""
    def __init__(self):
        super(YUV2RGB, self).__init__()
        yuv2rgb_mat = torch.from_numpy(BT601_YUV2RGB_MAT).float()
        uv_offset = torch.tensor([0, 128, 128]).float()
        self.register_buffer('yuv2rgb_mat', yuv2rgb_mat)
        self.register_buffer('uv_offset', uv_offset)
    
    def forward(self, x):
        '''Convert YUV image to RGB image.'''
        rgb = torch.einsum('bchw,cd->bdhw', x - self.uv_offset.view(1, 3, 1, 1), self.yuv2rgb_mat.t())
        return rgb

##############################################################################

########################## YUV Data Structure ################################
    
class YUVFrames(object):
    """Returns mmap-ed yuv frames"""
    def __init__(self, fn, height, width,bit_depth:int = 8):
        self.bit_depth = bit_depth
        if self.bit_depth == 10:
            self.yuv = np.memmap(fn, dtype=np.int16, mode='r')
        else:
            self.yuv = np.memmap(fn, dtype=np.uint8, mode='r')
        self.frame_size = height * width
        self.height = height
        self.width = width
    
    def __getitem__(self, idx: int
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        start = idx * self.frame_size * 3 // 2
        y = self.yuv[start:start+self.frame_size]
        u = self.yuv[start+self.frame_size:start+self.frame_size+self.frame_size//4]
        v = self.yuv[start+self.frame_size+self.frame_size//4:start+self.frame_size+self.frame_size//2]
        y = y.reshape((self.height, self.width))
        u = u.reshape((self.height // 2, self.width // 2))
        v = v.reshape((self.height // 2, self.width // 2))
        return y, u, v

class YUV420FramesBuffer(object):
    """Writable yuv 4:2:0 frames buffer."""
    def __init__(self, height, width, num_frames,bit_depth:int = 8) -> None:
        self.height = height
        self.width = width
        self.num_frames = num_frames
        frame_size = height * width
        self.frame_size = frame_size
        self.bit_depth = bit_depth
        if self.bit_depth == 10:
            self.data = np.zeros((num_frames * frame_size * 3 // 2), dtype=np.int16)
        else:
            self.data = np.zeros((num_frames * frame_size * 3 // 2), dtype=np.uint8)

    def __getitem__(self, idx: int
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        start = idx * self.frame_size * 3 // 2
        y = self.data[start:start+self.frame_size]
        u = self.data[start+self.frame_size:start+self.frame_size+self.frame_size//4]
        v = self.data[start+self.frame_size+self.frame_size//4:start+self.frame_size+self.frame_size//2]
        y = y.reshape((self.height, self.width))
        u = u.reshape((self.height // 2, self.width // 2))
        v = v.reshape((self.height // 2, self.width // 2))
        return y, u, v

    def __setitem__(self, idx: int, value: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        y, u, v = value
        start = idx * self.frame_size * 3 // 2
        self.data[start:start+self.frame_size] = y.reshape(-1)
        self.data[start+self.frame_size:start+self.frame_size+self.frame_size//4] = u.reshape(-1)
        self.data[start+self.frame_size+self.frame_size//4:start+self.frame_size+self.frame_size//2] = v.reshape(-1)
    
    def save(self, fn):
        self.data.tofile(fn)
    
    def __len__(self):
        return self.num_frames

class YUV444FramesBuffer(object):
    """Writable yuv 4:4:4 frames buffer."""
    def __init__(self, height, width, num_frames, bottleneck_bit_depth:int = 8 ) -> None:
        self.height = height
        self.width = width
        self.num_frames = num_frames
        frame_size = height * width
        self.frame_size = frame_size
        self.bottleneck_bit_depth = bottleneck_bit_depth
        if self.bottleneck_bit_depth == 10:
            self.data = np.zeros((num_frames * frame_size * 3), dtype=np.int16)
        else:
            self.data = np.zeros((num_frames * frame_size * 3), dtype=np.uint8)

    def __getitem__(self, idx: int
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        start = idx * self.frame_size * 3
        y = self.data[start:start+self.frame_size]
        u = self.data[
            start+self.frame_size:start+self.frame_size*2]
        v = self.data[
            start+self.frame_size*2:start+self.frame_size*3]
        y = y.reshape((self.height, self.width))
        u = u.reshape((self.height, self.width))
        v = v.reshape((self.height, self.width))
        return y, u, v

    def __setitem__(self, idx: int, value: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        y, u, v = value
        start = idx * self.frame_size * 3
        self.data[start:start+self.frame_size] = y.reshape(-1)
        self.data[start+self.frame_size:start+self.frame_size*2] = u.reshape(-1)
        self.data[start+self.frame_size*2:start+self.frame_size*3] = v.reshape(-1)
    
    def save(self, fn):
        self.data.tofile(fn)
    
    def __len__(self):
        return self.num_frames

class YUV444Frames(object):
    """Returns mmap-ed yuv frames"""
    def __init__(self, fn, height, width,bit_depth:int = 8):
        self.bit_depth = bit_depth
        if self.bit_depth == 10:
            self.yuv = np.memmap(fn, dtype=np.int16, mode='r')
        else:
            self.yuv = np.memmap(fn, dtype=np.uint8, mode='r')
        self.frame_size = height * width
        self.height = height
        self.width = width
    
    def __getitem__(self, idx: int
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        start = idx * self.frame_size * 3
        y = self.yuv[start:start+self.frame_size]
        u = self.yuv[start+self.frame_size:start+self.frame_size*2]
        v = self.yuv[start+self.frame_size*2:start+self.frame_size*3]
        y = y.reshape((self.height, self.width))
        u = u.reshape((self.height, self.width))
        v = v.reshape((self.height, self.width))
        return y, u, v

##############################################################################

########################## Sandwiched Coder ##################################
    
class UNetEncoder(nn.Module):
    """Standard UNet encoder."""
    def __init__(self,
                 filters: Tuple[int, ...],
                 activation: str = 'relu'):
        super().__init__()
        self.conv1 = nn.Conv2d(
            filters[0], filters[1], kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(
            filters[1], filters[1], kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(
            filters[1], filters[2], kernel_size=5, stride=2, padding=2)
        self.conv4 = nn.Conv2d(
            filters[2], filters[2], kernel_size=3, stride=1, padding=1)
        self.conv5 = nn.Conv2d(
            filters[2], filters[3], kernel_size=5, stride=2, padding=2)
        self.conv6 = nn.Conv2d(
            filters[3], filters[3], kernel_size=3, stride=1, padding=1)
        self.conv7 = nn.Conv2d(
            filters[3], filters[4], kernel_size=5, stride=2, padding=2)
        self.conv8 = nn.Conv2d(
            filters[4], filters[4], kernel_size=3, stride=1, padding=1)
        self.conv9 = nn.Conv2d(
            filters[4], filters[5], kernel_size=5, stride=2, padding=2)
        self.conv10 = nn.Conv2d(
            filters[5], filters[5], kernel_size=3, stride=1, padding=1)

        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'leaky_relu':
            self.activation = nn.LeakyReLU()
        else:
            raise NotImplementedError('Activation not implemented.')
    
    def forward(self, x):
        x1 = self.activation(self.conv1(x))
        x2 = self.activation(self.conv2(x1))
        x3 = self.activation(self.conv3(x2))
        x4 = self.activation(self.conv4(x3))
        x5 = self.activation(self.conv5(x4))
        x6 = self.activation(self.conv6(x5))
        x7 = self.activation(self.conv7(x6))
        x8 = self.activation(self.conv8(x7))
        x9 = self.activation(self.conv9(x8))
        x10 = self.activation(self.conv10(x9))
        linked_x = [x2, x4, x6, x8, x10]
        return linked_x

class UNetDecoder(nn.Module):
    """UNet Decoder with options to remove/add one additional upsampling layer."""
    def __init__(self,
                 filters: Tuple[int, ...],
                 out_dim: int,
                 activation: str = 'relu',
                 rescale_mode: Literal['up', 'none', 'down'] = 'none'):
        super().__init__()
        self.conv_9 = nn.ConvTranspose2d(
            filters[5], filters[4],
            kernel_size=5, stride=2, padding=2, output_padding=1)
        self.conv_8 = nn.Conv2d(
            filters[4] * 2, filters[4], kernel_size=3, stride=1, padding=1)
        self.conv_7 = nn.ConvTranspose2d(
            filters[4], filters[3],
            kernel_size=5, stride=2, padding=2, output_padding=1)
        self.conv_6 = nn.Conv2d(
            filters[3] * 2, filters[3], kernel_size=3, stride=1, padding=1)
        self.conv_5 = nn.ConvTranspose2d(
            filters[3], filters[2],
            kernel_size=5, stride=2, padding=2, output_padding=1)
        self.conv_4 = nn.Conv2d(
            filters[2] * 2, filters[2], kernel_size=3, stride=1, padding=1)
        if rescale_mode == 'none':
            self.conv_3 = nn.ConvTranspose2d(
                filters[2], filters[1],
                kernel_size=5, stride=2, padding=2, output_padding=1)
            self.conv_2 = nn.Conv2d(
                filters[1] * 2, filters[1], kernel_size=3, stride=1, padding=1)
            self.conv_1 = nn.Conv2d(
                filters[1], out_dim, kernel_size=1, stride=1, padding=0)
        elif rescale_mode == 'up':
            self.conv_3 = nn.ConvTranspose2d(
                filters[2], filters[1],
                kernel_size=5, stride=2, padding=2, output_padding=1)
            self.conv_2 = nn.ConvTranspose2d(
                filters[1] * 2, filters[1],
                kernel_size=5, stride=2, padding=2, output_padding=1)
            self.conv_1 = nn.Conv2d(
                filters[1], out_dim, kernel_size=1, stride=1, padding=0)
        elif rescale_mode == 'down':
            self.conv_3 = nn.Conv2d(
                filters[2], filters[1], kernel_size=3, stride=1, padding=1)
            self.conv_2 = nn.Conv2d(
                filters[1], filters[1], kernel_size=3, stride=1, padding=1)
            self.conv_1 = nn.Conv2d(
                filters[1], out_dim, kernel_size=1, stride=1, padding=0)

        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'leaky_relu':
            self.activation = nn.LeakyReLU()
        else:
            raise NotImplementedError('Activation not implemented.')
        
        self.rescale_mode = rescale_mode
    
    def forward(self, linked_x):
        x2, x4, x6, x8, x10 = linked_x
        y_9 = self.activation(self.conv_9(x10))
        y_8 = self.activation(self.conv_8(torch.cat([y_9, x8], dim=1)))
        y_7 = self.activation(self.conv_7(y_8))
        y_6 = self.activation(self.conv_6(torch.cat([y_7, x6], dim=1)))
        y_5 = self.activation(self.conv_5(y_6))
        y_4 = self.activation(self.conv_4(torch.cat([y_5, x4], dim=1)))
        y_3 = self.activation(self.conv_3(y_4))
        if self.rescale_mode == 'none' or self.rescale_mode == 'up':
            y_2 = self.activation(self.conv_2(torch.cat([y_3, x2], dim=1)))
        else:
            y_2 = self.activation(self.conv_2(y_3))
        y_1 = self.conv_1(y_2)
        return y_1

class UNet(nn.Module):
    """Standard UNet structure with skip connections."""
    def __init__(self,
                 filters: Tuple[int, ...] = (3, 64, 128, 256, 512, 512),
                 out_dim: int = 3,
                 activation: str = 'relu',
                 rescale_mode: Literal['up', 'none', 'down'] = 'none'):
        super().__init__()
        self.encoder = UNetEncoder(filters, activation)
        self.decoder = UNetDecoder(filters, out_dim, activation, rescale_mode)
    
    def forward(self, x):
        linked_x = self.encoder(x)
        y = self.decoder(linked_x)
        return y

class ConvMLP(nn.Module):
    """MLP made up of 1x1 Convs."""
    def __init__(self,
                 in_dim: int = 3,
                 out_dim: int = 3,
                 inner_dim: int = 192,
                 activation: str = 'relu'):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_dim, inner_dim, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(
            inner_dim, inner_dim, kernel_size=1, stride=1, padding=0)
        self.conv3 = nn.Conv2d(
            inner_dim, out_dim, kernel_size=1, stride=1, padding=0)
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'leaky_relu':
            self.activation = nn.LeakyReLU()
        elif activation == 'sin':
            self.activation = torch.sin
        else:
            raise NotImplementedError('Activation not implemented.')
    
    def forward(self, x):
        x = self.activation(self.conv1(x))
        x = self.activation(self.conv2(x))
        x = self.conv3(x)
        return x    

class DepthWiseShallowUNetEncoder(nn.Module):
    """Standard UNet encoder."""
    def __init__(self,
                 filters: Tuple[int, ...] = (3, 16, 16, 16, 32, 32),
                 activation: str = 'relu'):
        super().__init__()
        # skip connections at x2, x4, x8, x10
        # dimensions: filters [2, 3, 4, 5]
        self.conv1 = nn.Conv2d(
            filters[0], filters[1], kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(
            filters[1], filters[2], kernel_size=3, stride=1, padding=1,
            groups=filters[1])
        self.conv3 = nn.Conv2d(
            filters[2], filters[2], kernel_size=5, stride=2, padding=2,
            groups=filters[1])
        
        self.conv4 = nn.Conv2d(
            filters[2], filters[3], kernel_size=1, stride=1, padding=0)
        self.conv5 = nn.Conv2d(
            filters[3], filters[3], kernel_size=5, stride=2, padding=2,
            groups=filters[2])
        
        self.conv6 = nn.Conv2d(
            filters[3], filters[4], kernel_size=1, stride=1, padding=0)
        self.conv7 = nn.Conv2d(
            filters[4], filters[4], kernel_size=5, stride=2, padding=2,
            groups=filters[4])
        self.conv8 = nn.Conv2d(
            filters[4], filters[5], kernel_size=3, stride=1, padding=1,
            groups=filters[4])

        if activation == 'relu':
            self.activations = [nn.ReLU(),] * 8
        elif activation == 'leaky_relu':
            self.activations = [nn.LeakyReLU(),] * 8
        elif activation == 'sin':
            self.activations = [torch.sin,] * 8
        elif activation == 'prelu':
            prelus = [PReLU() for i in range(8)]
            self.activations = nn.ModuleList(prelus)
        else:
            raise NotImplementedError('Activation not implemented.')
    
    def forward(self, x):
        x1 = self.activations[0](self.conv1(x))
        x2 = self.activations[1](self.conv2(x1))
        x3 = self.activations[2](self.conv3(x2))
        x4 = self.activations[3](self.conv4(x3))
        x5 = self.activations[4](self.conv5(x4))
        x6 = self.activations[5](self.conv6(x5))
        x7 = self.activations[6](self.conv7(x6))
        x8 = self.activations[7](self.conv8(x7))
        linked_x = [x2, x4, x6, x8]
        return linked_x

class DepthWiseShallowUNetDecoder(nn.Module):
    """UNet Decoder with options to remove/add one additional upsampling layer."""
    def __init__(self,
                 filters: Tuple[int, ...] = (3, 16, 16, 16, 32, 32),
                 out_dim: int = 3,
                 activation: str = 'relu',
                 rescale_mode: Literal['up', 'none', 'down'] = 'none'):
        super().__init__()

        self.conv_8 = nn.Conv2d(
            filters[5], filters[4], kernel_size=1, stride=1, padding=0)
        self.conv_7 = nn.ConvTranspose2d(
            filters[4], filters[4],
            kernel_size=5, stride=2, padding=2, output_padding=1,
            groups=filters[4])
        
        self.conv_6 = nn.Conv2d(
            filters[4] * 2, filters[3], kernel_size=1, stride=1, padding=0)
        self.conv_5 = nn.ConvTranspose2d(
            filters[3], filters[3],
            kernel_size=5, stride=2, padding=2, output_padding=1,
            groups=filters[3])

        self.conv_4 = nn.Conv2d(
            filters[3] * 2, filters[2], kernel_size=1, stride=1, padding=0)
        
        if rescale_mode == 'none':
            self.conv_3 = nn.ConvTranspose2d(
                filters[2], filters[2],
                kernel_size=5, stride=2, padding=2, output_padding=1,
                groups=filters[2])
        elif rescale_mode == 'down':
            self.conv_3 = nn.Conv2d(
                filters[2], filters[2],
                kernel_size=3, stride=1, padding=1,
                groups=filters[2])
        
        cat_factor = 2
        if rescale_mode == 'down':
            cat_factor = 1
        self.conv_2 = nn.Conv2d(
            filters[2] * cat_factor, filters[1], kernel_size=1, stride=1,
            padding=0)
        
        self.conv_1 = nn.Conv2d(
            filters[1], filters[1], kernel_size=3, stride=1, padding=1,
            groups=filters[1])
        self.conv_0 = nn.Conv2d(
            filters[1], out_dim, kernel_size=1, stride=1, padding=0)
            
        if activation == 'relu':
            self.activations = [nn.ReLU(),] * 8
        elif activation == 'leaky_relu':
            self.activations = [nn.LeakyReLU(),] * 8
        elif activation == 'sin':
            self.activations = [torch.sin,] * 8
        elif activation == 'prelu':
            prelus = [PReLU() for i in range(8)]
            self.activations = nn.ModuleList(prelus)
        else:
            raise NotImplementedError('Activation not implemented.')
        
        self.rescale_mode = rescale_mode
    
    def forward(self, linked_x):
        x2, x4, x6, x8 = linked_x
        y_8 = self.activations[0](self.conv_8(x8))
        y_7 = self.activations[1](self.conv_7(y_8))
        y_6 = self.activations[2](self.conv_6(torch.cat([y_7, x6], dim=1)))
        y_5 = self.activations[3](self.conv_5(y_6))
        y_4 = self.activations[4](self.conv_4(torch.cat([y_5, x4], dim=1)))
        y_3 = self.activations[5](self.conv_3(y_4))
        if self.rescale_mode == 'none':
            y_2 = self.activations[6](self.conv_2(torch.cat([y_3, x2], dim=1)))
        else:
            y_2 = self.activations[6](self.conv_2(y_3))
        y_1 = self.activations[7](self.conv_1(y_2))
        y_0 = self.conv_0(y_1)
        return y_0

class DepthWiseUNet(nn.Module):
    """Standard UNet structure with skip connections."""
    def __init__(self,
                 filters: Tuple[int, ...] = (3, 16, 16, 16, 32, 32),
                 out_dim: int = 3,
                 activation: str = 'relu',
                 yuv420_output: bool = False,
                 rescale_mode: Literal['none', 'down'] = 'none'):
        super().__init__()
        self.encoder = DepthWiseShallowUNetEncoder(
            filters, activation)
        if yuv420_output:
            out_dim = 6
        self.decoder = DepthWiseShallowUNetDecoder(
            filters, out_dim, activation, rescale_mode)
        self.yuv420_output = yuv420_output
        self.depth2space = nn.PixelShuffle(2)

    def forward(self, x):
        linked_x = self.encoder(x)
        out = self.decoder(linked_x)        
        if self.yuv420_output:
            y_out = out[:, :4, :, :]
            y_out = self.depth2space(y_out)
            uv_out = out[:, 4:, :, :]
            return y_out, uv_out
        else:
            return out

class SimpleDepthWiseUNetPostprocessNet(nn.Module):
    '''UNet based postprocess net with the postprocess interface.
    
    The module takes only the bottlenecks as input.
    '''
    def __init__(self,
                 activation='relu',
                 bottleneck_channel=3,
                 upsample=True) -> None:
        super().__init__()
        out_dim = 6 if upsample else 3

        self.unet = DepthWiseUNet(
            filters=(bottleneck_channel, 8, 16, 16, 32, 32),
            out_dim=out_dim,
            activation=activation,
            yuv420_output=False,
            rescale_mode='none')

        self.depth2space = nn.PixelShuffle(2)
        self.space2depth = nn.PixelUnshuffle(2)
        self.input_dim = bottleneck_channel
        self.upsample = upsample
    
    def forward(self, bottleneck: torch.Tensor) -> torch.Tensor:
        '''DenoiseNet forward pass'''
        out = self.unet(bottleneck)

        if self.upsample:
            # Upsample Y
            y_out = out[:, 0:4, :, :]
            uv_out = out[:, 4:6, :, :]
            y_out = self.depth2space(y_out)
        else:
            # Downsample UV
            y_out = out[:, 0:1, :, :]
            u_out = out[:, 1:2, :, :]
            v_out = out[:, 2:3, :, :]
            u_out = self.space2depth(u_out)[:, :1]
            v_out = self.space2depth(v_out)[:, :1]
            uv_out = torch.cat([u_out, v_out], dim=1)
        return y_out, uv_out

class YPreserveLearnedShortcut(nn.Module):
    def __init__(self, in_dim=2, kernel_size=5):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_dim, in_dim, kernel_size, padding=kernel_size // 2)
    
    def forward(self, x):
        y_chan = x[:, 0:1, ...]
        uv_chan = x[:, 1:, ...]
        uv_chan = self.conv1(uv_chan)
        return torch.cat([y_chan, uv_chan], dim=1)
    
class AsymmetricYUV420SandwichedCoder(nn.Module):
    def __init__(self,
                 bottleneck_channel: int = 3,
                 bit_depth: int = 8,
                 bottleneck_bit_depth: int = 8,
                 qstep_init: float = 1.0,
                 main_activation: str = 'relu',
                 norm_range: int = 2,
                 pre_scaler_init: float = 1.0,
                 post_scaler_init: float = 1.0,
                 use_qstep: bool = False) -> None:
        super().__init__()
        self.pre_unet = UNet(
            filters=(3, 64, 128, 256, 512, 512),
            out_dim=bottleneck_channel, rescale_mode='down')
        self.pre_mlp = ConvMLP(
            in_dim=3, out_dim=bottleneck_channel, activation='sin')

        self.post_unet = SimpleDepthWiseUNetPostprocessNet(
            activation=main_activation,
            bottleneck_channel=bottleneck_channel,
            upsample=True)
        
        assert bottleneck_channel == 3
        self.short_cut = YPreserveLearnedShortcut(in_dim=2)
        self.peak_signal = 2 ** bit_depth - 1
        self.bottleneck_peak_signal = 2**bottleneck_bit_depth - 1
        pre_unet_scaler = nn.parameter.Parameter(torch.tensor(pre_scaler_init), requires_grad=True)
        self.register_parameter('pre_unet_scaler', pre_unet_scaler)
        post_unet_scaler = nn.parameter.Parameter(torch.tensor(post_scaler_init), requires_grad=True)
        self.register_parameter('post_unet_scaler', post_unet_scaler)

        self.use_qstep = use_qstep
        if use_qstep:
            qstep = nn.parameter.Parameter(torch.tensor(qstep_init), requires_grad=True)
            self.register_parameter('qstep', qstep)
            self.qf = None
        else:
            qf = nn.parameter.Parameter(torch.tensor(qstep_init), requires_grad=True)
            self.register_parameter('qf', qf)
            self.qstep = None
        self.norm_range = norm_range

    def normalize(self, x: torch.Tensor, peak_signal) -> torch.Tensor:
        norm_x = x / peak_signal # (0, 1)
        norm_x = norm_x * float(self.norm_range) - float(self.norm_range // 2)
        return norm_x
    
    def denormalize(self, x: torch.Tensor, peak_signal) -> torch.Tensor:
        denorm_x = x / float(self.norm_range) + float(self.norm_range // 2) / 2
        denorm_x = denorm_x * peak_signal
        return denorm_x
    
    def map_to_255(self, x: torch.Tensor) -> torch.Tensor:
        denorm_x = x / float(self.norm_range) + float(self.norm_range // 2) / 2
        denorm_x = denorm_x * 255
        return denorm_x

    def map_to_1023(self, x: torch.Tensor) -> torch.Tensor:
        denorm_x = x / float(self.norm_range) + float(self.norm_range // 2) / 2
        denorm_x = denorm_x * 1023
        return denorm_x

    def run_preprocessor(
            self, hr_rgb
            ) -> torch.Tensor:

        input_x = self.normalize(hr_rgb, self.peak_signal)

        unet_out = self.pre_unet(input_x)
        down_input_x = bicubic_upsampler(input_x, 0.5)
        pre_mlp_out = self.pre_mlp(down_input_x)
        bottleneck = unet_out * self.pre_unet_scaler + pre_mlp_out
        bottleneck = self.denormalize(bottleneck,self.bottleneck_peak_signal)

        return bottleneck
    
    def run_postprocessor(
            self, compressed_bottleneck: torch.Tensor
            ) -> Tuple[torch.Tensor, ...]:
        norm_compressed_bottleneck = self.normalize(compressed_bottleneck, self.bottleneck_peak_signal)
        up_bottleneck_yuv = bicubic_upsampler(norm_compressed_bottleneck, 2)
        short_cut_yuv = self.short_cut(up_bottleneck_yuv)
        short_cut_y = short_cut_yuv[:, 0:1, ...]
        short_cut_uv = F.interpolate(
            short_cut_yuv[:, 1:3, ...], scale_factor=0.5,
            mode='bicubic', align_corners=False)
        y_out, uv_out = self.post_unet(norm_compressed_bottleneck)
        y_out = y_out * self.post_unet_scaler + short_cut_y
        uv_out = uv_out * self.post_unet_scaler + short_cut_uv
        y_out = self.denormalize(y_out,self.peak_signal)
        uv_out = self.denormalize(uv_out,self.peak_signal)
        return y_out, uv_out

##############################################################################

########################## MISC Utilities ####################################
def bilinear_upsampler(img):
    img_up = F.interpolate(img, scale_factor=2, mode='bilinear', align_corners=False)
    return img_up

def bilinear_downsampler(img):
    img_up = F.interpolate(img, scale_factor=0.5, mode='bilinear', align_corners=False)
    return img_up

def bicubic_upsampler(img, scale_factor=2):
    img_up = F.interpolate(img, scale_factor=scale_factor, mode='bicubic', align_corners=False)
    return img_up

def get_total_bits(likelihoods):
    return (-1) * torch.log(likelihoods).sum() / np.log(2.)

##############################################################################

def parse_args(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--hr', type=str,
        default='./Bosphorus_3840x2160_120F.yuv')
    parser.add_argument(
        '--num_frames', type=int, default=120)
    parser.add_argument(
        '--bottleneck_fn', type=str, default='Bosphorus_1920x1080_120F_bottleneck.yuv')
    parser.add_argument(
        '--recon_fn', type=str, default='Bosphorus_3840x2160_120F_recon.yuv')
    parser.add_argument('--resume', type=str, default='model_weight_x2.pt')
    parser.add_argument('--K', type=int, default=8, help='Padding size for postprocessor')
    parser.add_argument('--bottleneck_bit_depth', type=int, default=10)
    parser.add_argument('--bit_depth', type=int, default=8)
    parser.add_argument('--no-bottleneck420', dest='bottleneck420', action='store_false', help='Use 4:4:4 bottleneck (default is 4:2:0).')
    parser.set_defaults(bottleneck420=True)
    args = parser.parse_args(argv)
    return args


def _require_file(path: str, description: str) -> None:
    if not os.path.isfile(path):
        print(f'Missing {description}: {path}')
        sys.exit(1)


def _require_executable(path: str, description: str) -> str:
    resolved = shutil.which(path) if not os.path.isabs(path) else path
    if resolved and os.path.isfile(resolved) and os.access(resolved, os.X_OK):
        return resolved
    print(f'Missing executable for {description}: {path}')
    sys.exit(1)


def _run_cmd(cmd, description: str):
    try:
        ret = sp.run(cmd, check=True, capture_output=True, text=True)
        if ret.stdout:
            print(ret.stdout)
        if ret.stderr:
            print(ret.stderr)
    except sp.CalledProcessError as exc:
        print(f'{description} failed with code {exc.returncode}')
        if exc.stdout:
            print(exc.stdout)
        if exc.stderr:
            print(exc.stderr)
        sys.exit(exc.returncode)

def main(argv):
    print('Running command ', ' '.join(sys.argv))
    args = parse_args(argv)
    if args.num_frames <= 0:
        print('num_frames must be positive')
        sys.exit(1)
    qp_list = [37, 42]
    data_result = np.zeros((len(qp_list), 5), dtype=np.float32)

    ####################### Define and load model ##############################
    model = AsymmetricYUV420SandwichedCoder(
        bit_depth=args.bit_depth,
        bottleneck_bit_depth=args.bottleneck_bit_depth)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    _require_file(args.resume, 'checkpoint (--resume)')
    ckpt = torch.load(args.resume, map_location=device)
    ret = model.load_state_dict(ckpt, strict=False)
    print(ret)
    ############################################################################

    hr_path = args.hr
    _require_file(hr_path, 'input YUV (--hr)')
    hr_yuv = YUVFrames(hr_path, 2160, 3840, args.bit_depth)
    if args.bottleneck420:
        btnck_buffer = YUV420FramesBuffer(1080, 1920, args.num_frames,args.bottleneck_bit_depth)
    else:
        btnck_buffer = YUV444FramesBuffer(1080, 1920, args.num_frames,args.bottleneck_bit_depth)

    with torch.no_grad():
        # Run preprocessing --> store in bottleneck YUV file
        for i in range(args.num_frames):
            y_hr, u_hr, v_hr = hr_yuv[i]
            y_hr = torch.from_numpy(y_hr).float().unsqueeze(0).unsqueeze(0).to(device)
            u_hr = torch.from_numpy(u_hr).float().unsqueeze(0).unsqueeze(0).to(device)
            v_hr = torch.from_numpy(v_hr).float().unsqueeze(0).unsqueeze(0).to(device)
            up_hr_u = bicubic_upsampler(u_hr, 2)
            up_hr_v = bicubic_upsampler(v_hr, 2)
            yuv_hr = torch.cat([y_hr, up_hr_u, up_hr_v], dim=1) # YUV 4:4:4

            bottleneck = model.run_preprocessor(yuv_hr)

            # Downsample to generate YUV 4:2:0 bottleneck
            downsampled_bottleneck = bilinear_downsampler(bottleneck)
            bottleneck_np = bottleneck.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
            downsampled_bottleneck_np = downsampled_bottleneck.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
            if args.bottleneck_bit_depth == 10:
                bottleneck_np = np.clip(
                    np.round(bottleneck_np), 0, 1023
                    ).astype(np.int16)
                downsampled_bottleneck_np = np.clip(
                    np.round(downsampled_bottleneck_np), 0, 1023
                    ).astype(np.int16)
            else:
                bottleneck_np = np.clip(
                    np.round(bottleneck_np), 0, 255
                    ).astype(np.uint8)
                downsampled_bottleneck_np = np.clip(
                    np.round(downsampled_bottleneck_np), 0, 255
                    ).astype(np.uint8)

            # Choose channel with highest var as Y
            if i == 0:
                chan_variance = np.var(bottleneck_np, axis=(0, 1))
                chan_order = np.argsort(chan_variance)[::-1]
                print('Channel order: ', chan_order)
                chan_reorder = np.argsort(chan_order)
                print('Channel reorder: ', chan_reorder)

            yuv444_bottleneck = (
                bottleneck_np[..., chan_order[0]],
                downsampled_bottleneck_np[..., chan_order[1]],
                downsampled_bottleneck_np[..., chan_order[2]])

            btnck_buffer[i] = yuv444_bottleneck

        btnck_buffer.save(args.bottleneck_fn)

        enc_bin = _require_executable('./vvencapp', 'vvenc encoder')
        for q in range(len(qp_list)):
            # Run vvenc to encode the bottleneck
            data_result[q,0] = qp_list[q]
            if args.bottleneck420:
                if args.bottleneck_bit_depth == 10:
                    cmd = [enc_bin, '-i', args.bottleneck_fn, '-s', '1920x1080', '-r', '60', '-c', 'yuv420_10', '-o',  f'{args.bottleneck_fn[:-4]}_qp{qp_list[q]}.266', '-q', str(qp_list[q])]
                else:
                    raise ValueError('VVC does not support 8bit 420')
            else:
                raise ValueError('VVC does not support 444')
            _run_cmd(cmd, 'vvenc encoding')

            # Run vvdec to decode the bottleneck
            dec_bin = _require_executable('./vvdecapp', 'vvdec decoder')
            cmd = [dec_bin, '-b', f'{args.bottleneck_fn[:-4]}_qp{qp_list[q]}.266', '-o', f'{args.bottleneck_fn[:-4]}_qp{qp_list[q]}.yuv']

            print('Running command: ', ' '.join(cmd))
            _run_cmd(cmd, 'vvdec decoding')

            # Run postprocessor
            if args.bottleneck420:
                btnck_recon = YUVFrames(f'{args.bottleneck_fn[:-4]}_qp{qp_list[q]}.yuv', 1080, 1920,args.bottleneck_bit_depth)
            else:
                btnck_recon = YUV444Frames(f'{args.bottleneck_fn[:-4]}_qp{qp_list[q]}.yuv', 1080, 1920, args.bottleneck_bit_depth)
            recon_buffer = YUV420FramesBuffer(2160, 3840, args.num_frames,args.bit_depth)
            for i in range(args.num_frames):
                btnck_y, btnck_u, btnck_v = btnck_recon[i]
                if args.bottleneck420:
                    btnck_y = torch.from_numpy(btnck_y).float().unsqueeze(0).unsqueeze(0).to(device)
                    btnck_u = torch.from_numpy(btnck_u).float().unsqueeze(0).unsqueeze(0).to(device)
                    btnck_v = torch.from_numpy(btnck_v).float().unsqueeze(0).unsqueeze(0).to(device)
                    btnck_u = bilinear_upsampler(btnck_u)
                    btnck_v = bilinear_upsampler(btnck_v)
                else:
                    btnck_y = torch.from_numpy(btnck_y).float().unsqueeze(0).unsqueeze(0).to(device)
                    btnck_u = torch.from_numpy(btnck_u).float().unsqueeze(0).unsqueeze(0).to(device)
                    btnck_v = torch.from_numpy(btnck_v).float().unsqueeze(0).unsqueeze(0).to(device)

                input_z = torch.cat(
                    [btnck_y, btnck_u, btnck_v], dim=1)
                a, b, c = chan_reorder
                input_z = torch.stack(
                    [input_z[:, a, ...], input_z[:, b, ...], input_z[:, c, ...]], dim=1)
                # pad to multiple of K
                K = args.K
                h, w = input_z.shape[2:]
                pad_h = (K - h % K) % K
                pad_w = (K - w % K) % K
                input_z = F.pad(input_z, (0, pad_w, 0, pad_h), mode='reflect')

                recon = model.run_postprocessor(input_z)
                recon_y, recon_uv = recon
                recon_y = recon_y[:, :, :h*2, :w*2]
                recon_uv = recon_uv[:, :, :h, :w]
                recon_u = recon_uv[:, :1, :, :]
                recon_v = recon_uv[:, 1:, :, :]
                

                recon_y = recon_y.squeeze(0).squeeze(0).detach().cpu().numpy()
                recon_u = recon_u.squeeze(0).squeeze(0).detach().cpu().numpy()
                recon_v = recon_v.squeeze(0).squeeze(0).detach().cpu().numpy()
                if args.bottleneck_bit_depth == 10:
                    recon_y = np.clip(np.round(recon_y), 0, 1023).astype(np.int16)
                    recon_u = np.clip(np.round(recon_u), 0, 1023).astype(np.int16)
                    recon_v = np.clip(np.round(recon_v), 0, 1023).astype(np.int16)
                else:
                    recon_y = np.clip(np.round(recon_y), 0, 255).astype(np.uint8)
                    recon_u = np.clip(np.round(recon_u), 0, 255).astype(np.uint8)
                    recon_v = np.clip(np.round(recon_v), 0, 255).astype(np.uint8)
                recon_buffer[i] = (recon_y, recon_u, recon_v)

            recon_buffer.save(f'{args.recon_fn}')

            if args.bit_depth == 10:
                max_value = 1023
            else:
                max_value = 255
            mses = []

            # Calculate sequence R-D performance
            for i in range(args.num_frames):
                gt_y, gt_u, gt_v = hr_yuv[i]
                rc_y, rc_u, rc_v = recon_buffer[i]
                mse_y = np.mean((gt_y.astype(float) - rc_y)**2)
                mse_u = np.mean((gt_u.astype(float) - rc_u)**2)
                mse_v = np.mean((gt_v.astype(float) - rc_v)**2)
                mses.append([mse_y, mse_u, mse_v])
                psnr_y = 10 * np.log10(max_value**2 / mse_y)
                psnr_u = 10 * np.log10(max_value**2 / mse_u)
                psnr_v = 10 * np.log10(max_value**2 / mse_v)
            mses = np.array(mses)
            video_mse = np.mean(mses, axis=0)
            psnr_y = 10 * np.log10(max_value**2 / video_mse[0])
            psnr_u = 10 * np.log10(max_value**2 / video_mse[1])
            psnr_v = 10 * np.log10(max_value**2 / video_mse[2])
            data_result[q,1] = psnr_y
            data_result[q,2] = psnr_u
            data_result[q,3] = psnr_v
            # Get bit-rate
            bin_fn = f'{args.bottleneck_fn[:-4]}_qp{qp_list[q]}.266'
            bin_size = os.path.getsize(bin_fn)
            data_result[q,4] = bin_size
            print('{} has been done'.format(qp_list[q]))
            print('PSNR Y: {:.2f}, PSNR U: {:.2f}, PSNR V: {:.2f}'.format(psnr_y, psnr_u, psnr_v))
            print('Bytes: {:.2f}'.format(bin_size))
        np.save('result.npy', data_result)
if __name__ == '__main__':
    main(sys.argv[1:])


