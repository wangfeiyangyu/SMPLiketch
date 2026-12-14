import numpy as np
import torch
from einops import rearrange
import sys
import math
sys.path.append("/home/dell/lxy/sketch_3D")
 
import config
import constants
from utils.geometry import rot6d_to_rotmat

"""
This file contains the definitions of the various ResNet models.
Code adapted from https://github.com/pytorch/vision/blob/master/torchvision/models/resnet.py.
Forward pass was modified to discard the last fully connected layer
"""
import torch.nn as nn
import torch.utils.model_zoo as model_zoo

sys.path.append(r'/home/dell/lxy/sketch_3D/models/fpnet/fcn_stn_s800_224.py')
from models.fpnet.fcn_stn_s800_224 import fcn

sys.path.append('/home/dell/lxy/sketch_3D/models/pifm/model/encoder.py')
from models.pifm.model.encoder import resnetv2_50x1_bitm_in21k, ResNetV2

sys.path.append('/home/dell/lxy/sketch_3D/models/CVPR/STVIT.py')
from models.CVPR.STVIT import StokenAttention

from models.CVPR.SimAM import Simam_module

from models.CVPR.CBAM import CBAM

import torch.nn as nn
# from torchvision.models import ResNet
sys.path.append('/home/dell/lxy/sketch_3D/models/stu')
from layer2 import MultiSpectralAttentionLayer



model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
}

class eca_layer(nn.Module):
    """Constructs a ECA module.
    Args:
        channel: Number of channels of the input feature map
        k_size: Adaptive selection of kernel size
    """
    def __init__(self, channel, k_size=3):
        super(eca_layer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: input features with shape [b, c, h, w]
        b, c, h, w = x.size()

        # feature descriptor on the global spatial information
        y = self.avg_pool(x)

        # Two different branches of ECA module
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)

        # Multi-scale information fusion
        y = self.sigmoid(y)

        return x * y.expand_as(x)
class StdPool(nn.Module):
    def __init__(self):
        super(StdPool, self).__init__()

    def forward(self, x):
        b, c, _, _ = x.size()

        std = x.view(b, c, -1).std(dim=2, keepdim=True)
        std = std.reshape(b, c, 1, 1)

        return std
    
class MCAGate(nn.Module):
    def __init__(self, k_size, pool_types=['avg', 'std']):
        """Constructs a MCAGate module.
        Args:
            k_size: kernel size
            pool_types: pooling type. 'avg': average pooling, 'max': max pooling, 'std': standard deviation pooling.
        """
        super(MCAGate, self).__init__()

        self.pools = nn.ModuleList([])
        for pool_type in pool_types:
            if pool_type == 'avg':
                self.pools.append(nn.AdaptiveAvgPool2d(1))
            elif pool_type == 'max':
                self.pools.append(nn.AdaptiveMaxPool2d(1))
            elif pool_type == 'std':
                self.pools.append(StdPool())
            else:
                raise NotImplementedError

        self.conv = nn.Conv2d(1, 1, kernel_size=(1, k_size), stride=1, padding=(0, (k_size - 1) // 2), bias=False)
        self.sigmoid = nn.Sigmoid()

        self.weight = nn.Parameter(torch.rand(2))

    def forward(self, x):
        feats = [pool(x) for pool in self.pools]

        if len(feats) == 1:
            out = feats[0]
        elif len(feats) == 2:
            weight = torch.sigmoid(self.weight)
            out = 1 / 2 * (feats[0] + feats[1]) + weight[0] * feats[0] + weight[1] * feats[1]
        else:
            assert False, "Feature Extraction Exception!"

        out = out.permute(0, 3, 2, 1).contiguous()
        out = self.conv(out)
        out = out.permute(0, 3, 2, 1).contiguous()

        out = self.sigmoid(out)
        out = out.expand_as(x)

        return x * out
class MCALayer(nn.Module):
    def __init__(self, inp, no_spatial=False):
        """Constructs a MCA module.
        Args:
            inp: Number of channels of the input feature maps
            no_spatial: whether to build channel dimension interactions
        """
        super(MCALayer, self).__init__()

        lambd = 1.5
        gamma = 1
        temp = round(abs((math.log2(inp) - gamma) / lambd))
        kernel = temp if temp % 2 else temp - 1

        self.h_cw = MCAGate(3)
        self.w_hc = MCAGate(3)
        self.no_spatial = no_spatial
        if not no_spatial:
            self.c_hw = MCAGate(kernel)

    def forward(self, x):
        x_h = x.permute(0, 2, 1, 3).contiguous()
        x_h = self.h_cw(x_h)
        x_h = x_h.permute(0, 2, 1, 3).contiguous()

        x_w = x.permute(0, 3, 2, 1).contiguous()
        x_w = self.w_hc(x_w)
        x_w = x_w.permute(0, 3, 2, 1).contiguous()

        if not self.no_spatial:
            x_c = self.c_hw(x)
            x_out = 1 / 3 * (x_c + x_h + x_w)
        else:
            x_out = 1 / 2 * (x_h + x_w)

        return x_out
    
    
class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNet(nn.Module):

    def __init__(self, block, layers, num_classes=1000):
        self.inplanes = 64
        super(ResNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AvgPool2d(7, stride=1)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self.se = StokenAttention(64, stoken_size=[6, 6])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)
    def layer1_for(self):
        x = self.layer1
        return x
    def layer2_for(self):
        x = self.layer2
        return x
    def layer3_for(self):
        x = self.layer3
        return x
    def layer4_for(self):
        x = self.layer4
        return x
    
    def For512To2048(self, x):
        layer3 = self.layer3_for()
        layer4 = self.layer4_for()
        x_1024 = layer3(x)
        x_2048 = layer4(x_1024)
        
        x = self.avgpool(x_2048)
        x = x.view(x.size(0), -1)
        return x
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x0 = self.maxpool(x)

        # x_64 = x #(bs,64,56,56)
        # x_stvit = self.se(x)
        # x = x + x_stvit

        x1 = self.layer1(x0)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        x = self.avgpool(x4)
        x = x.view(x.size(0), -1)
        # remove final fully connected layer
        # x = self.fc(x)

        return x0, x1, x2, x


def resnet50(pretrained=False, **kwargs):
    """Constructs a ResNet-50 model.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    model = ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
    model_dict = model.state_dict()
    if pretrained:
        # model.load_state_dict(model_zoo.load_url(model_urls['resnet50']))
        pretrained_params = model_zoo.load_url(model_urls['resnet50'])
        pretrained_params = {k: v for k, v in pretrained_params.items() if
                             k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained_params)
        model.load_state_dict(model_dict)
    return model
class FcaBottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None,
                 *, reduction=16):
        global _mapper_x, _mapper_y
        super(FcaBottleneck, self).__init__()
        # assert fea_h is not None
        # assert fea_w is not None
        c2wh = dict([(64,56), (128,28), (256,14) ,(512,7)])
        self.planes = planes
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.eca = eca_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.att = MultiSpectralAttentionLayer(planes * 4, c2wh[planes], c2wh[planes],  reduction=reduction, freq_sel_method = 'top16')

        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)
        out = self.eca(out)
        out = self.att(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class FcaBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None,
                 *, reduction=16, ):
        global _mapper_x, _mapper_y
        super(FcaBasicBlock, self).__init__()
        # assert fea_h is not None
        # assert fea_w is not None
        c2wh = dict([(64,56), (128,28), (256,14) ,(512,7)])
        self.planes = planes
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.att = MultiSpectralAttentionLayer(planes, c2wh[planes], c2wh[planes],  reduction=reduction, freq_sel_method = 'top16')
        # self.att1 = ChannelAttention(planes * self.expansion, reduction=reduction)
        # self.att2 = SpatialAttention()

        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = self.att1(out) * out
        out = self.att2(out) * out

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

def fcanet50(num_classes=2048, pretrained=False):
    """Constructs a FcaNet-50 model.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    model = ResNet(FcaBottleneck, [3, 4, 6, 3], num_classes=num_classes)
    model.avgpool = nn.AdaptiveAvgPool2d(1)
    model_dict = model.state_dict()
    if pretrained:
        # model.load_state_dict(model_zoo.load_url(model_urls['resnet50']))
        # pretrained_params = model_zoo.load_url(model_urls['resnet50'])
        pretrained_params = torch.load("/home/dell/lxy/sketch_3D/models/pretrained_model/fca50.pth")
        pretrained_params = {k: v for k, v in pretrained_params.items() if
                             k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained_params)
        model.load_state_dict(model_dict)
    return model

class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super(Attention, self).__init__()
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Sketch_Body_Net(nn.Module):
    def __init__(self, smpl_mean_params=None, type='all'):
        super(Sketch_Body_Net, self).__init__()
        self.cam_size = 3
        self.pose_size = 144
        self.shape_size = 10
        self.npose_per_joint = 6
        self.type = type

        self.fcn_stn = FPNet(prestrained=True)

        self.conv = nn.Conv2d(13, 3, 1)
        self.bm2d = nn.BatchNorm2d(3)
        self.mca_net = MCALayer(inp=4096)
        self.resnetv2 = resnetv2_50x1_bitm_in21k(pretrained=True)
        # self.feature_net = resnet50(pretrained=True)
        self.feature_net_2 = fcanet50(pretrained=True)
        self.layer1 = fcanet50(pretrained=True).layer1_for()
        self.layer2 = fcanet50(pretrained=True).layer2_for()
        self.SimAM = Simam_module()

        self.stvit = StokenAttention(4096, stoken_size=[5, 5])
        self.stvit_64_1 = StokenAttention(64, stoken_size=[5, 5])
        self.stvit_64_2 = StokenAttention(64, stoken_size=[5, 5])
        self.stvit_256_1 = StokenAttention(256, stoken_size=[5, 5])
        self.stvit_256_2 = StokenAttention(256, stoken_size=[5, 5])
        self.stvit_512_1 = StokenAttention(512, stoken_size=[5, 5])
        self.stvit_512_2 = StokenAttention(512, stoken_size=[5, 5])

        

        self.stvit_64_r1 = StokenAttention(64, stoken_size=[5, 5])
        self.stvit_64_r2 = StokenAttention(64, stoken_size=[5, 5])

        self.bm2d_64 = nn.BatchNorm2d(64)
        self.bm2d_256 = nn.BatchNorm2d(256)
        self.bm2d_512 = nn.BatchNorm2d(512)

        self.cbam64_1 = CBAM(64)
        self.cbam64_2 = CBAM(64)
        self.cbam256_1 = CBAM(256)
        self.cbam256_2 = CBAM(256)
        self.cbam512_1 = CBAM(512)
        self.cbam512_2 = CBAM(512)

        self.cbam64_r1 = CBAM(64)
        self.cbam64_r2 = CBAM(64)

        self.avgpool = nn.AvgPool2d(7, stride=1)
        # self.attention = Attention(dim=2048, heads=8, dim_head=64)

        self.regressor = nn.Sequential(
            nn.Linear(4096 + self.pose_size + self.shape_size + self.cam_size, 1024),
            nn.Dropout(),
            nn.Linear(1024, 1024),
            nn.Dropout(),
            nn.Linear(1024, self.pose_size + self.shape_size + self.cam_size)
        )

        mean_params = np.load(smpl_mean_params)
        init_pose = torch.from_numpy(mean_params['pose'][:]).unsqueeze(0)
        init_shape = torch.from_numpy(mean_params['shape'][:].astype('float32')).unsqueeze(0)
        init_cam = torch.from_numpy(mean_params['cam']).unsqueeze(0)
        self.register_buffer('init_pose', init_pose)
        self.register_buffer('init_shape', init_shape)
        self.register_buffer('init_cam', init_cam)

    def forward(self, x, init_pose=None, init_shape=None, init_cam=None):
        """
        :param image:
        :return:
        """
        batch_size = x.shape[0]

        if init_pose is None:
            init_pose = self.init_pose.expand(batch_size, -1)
        if init_shape is None:
            init_shape = self.init_shape.expand(batch_size, -1)
        if init_cam is None:
            init_cam = self.init_cam.expand(batch_size, -1)

        x1 = self.fcn_stn(x)

        x1 = self.conv(x1)
        x1 = self.bm2d(x1)
        x1 = self.SimAM(x1)
        
        x_64, x_256, x_512, feature_resnet = self.feature_net_2(x1)
        x_64_r2, feature_img = self.resnetv2(x)
        
        #X_64分枝
        x_64 = self.stvit_64_1(x_64)
        x_64 = self.bm2d_64(x_64)
        x_64 = self.SimAM(x_64)
        x_64 = self.cbam64_1(x_64)
        x_64 = self.bm2d_64(x_64)
        x_64 = self.SimAM(x_64)
        x_64 = self.stvit_64_2(x_64)
        x_64 = self.bm2d_64(x_64)
        x_64 = self.SimAM(x_64)
        x_64 = self.cbam64_2(x_64) #(bs,64,56,56) -> A
        x_64 = self.SimAM(x_64)

        #X_256分枝    
        x_256 = self.stvit_256_1(x_256)
        x_256 = self.bm2d_256(x_256)
        x_256 = self.SimAM(x_256)
        x_256 = self.cbam256_1(x_256)
        x_256 = self.bm2d_256(x_256)
        x_256 = self.SimAM(x_256)
        x_256 = self.stvit_256_1(x_256)
        x_256 = self.bm2d_256(x_256)
        x_256 = self.SimAM(x_256)
        x_256 = self.cbam256_2(x_256) #(bs,256,56,56) -> B
        x_256 = self.bm2d_256(x_256)
        x_256 = self.SimAM(x_256)

        #X_512分枝    
        x_512 = self.stvit_512_1(x_512)
        x_512 = self.bm2d_512(x_512)
        x_512 = self.SimAM(x_512)
        x_512 = self.cbam512_1(x_512)
        x_512 = self.bm2d_512(x_512)
        x_512 = self.SimAM(x_512)
        x_512 = self.stvit_512_2(x_512)
        x_512 = self.bm2d_512(x_512)
        x_512 = self.SimAM(x_512)
        x_512 = self.cbam512_2(x_512) #(bs,512,28,28) -> C 
        x_512 = self.bm2d_512(x_512)
        x_512 = self.SimAM(x_512)

        #resnetV2 X_64分枝
        x_64_r2 = self.stvit_64_r1(x_64_r2)
        x_64_r2 = self.bm2d_64(x_64_r2)
        x_64_r2 = self.SimAM(x_64_r2)
        x_64_r2 = self.cbam64_r1(x_64_r2)
        x_64_r2 = self.bm2d_64(x_64_r2)
        x_64_r2 = self.SimAM(x_64_r2)
        x_64_r2 = self.stvit_64_r2(x_64_r2)
        x_64_r2 = self.bm2d_64(x_64_r2)
        x_64_r2 = self.SimAM(x_64_r2)
        x_64_r2 = self.cbam64_r2(x_64_r2) #(bs,64,56,56) -> D
        x_64_r2 = self.bm2d_64(x_64_r2)
        x_64_r2 = self.SimAM(x_64_r2)

        #A + D -> E
        x_64_AaddD_E = x_64 + x_64_r2 #(bs, 64, 56, 56) -> E        
        #E经过CNN变成(bs,256,56,56)
        x_256_56 = self.layer1(x_64_AaddD_E) #(bs,256,56,56) -> F
        #F + B -> F
        x_256_56 = x_256_56 + x_256 #(bs,256,56,56) -> F
        #F经过CNN变成(bs,512,28,28)
        x_512_28 = self.layer2(x_256_56) #(bs,512,28,28) -> G
        #G + C -> G
        x_512_28 = x_512_28 + x_512 #G
        #G经过CNN变成(bsfeature_net_2,2048)
        feature = self.feature_net_2.For512To2048(x_512_28)
        # feature = feature + feature_resnet + feature_img #(bs, 2048)
        feature = feature.unsqueeze(2).unsqueeze(2)
        feature = feature.repeat(1,2,1,1)

        # feature = feature + feature_resnet + feature_img #(bs, 2048)
        feature_1 = torch.cat([feature_resnet,feature_img], 1)
        feature_tmp = feature_1
        for i in range(4):
            feature_1 = self.mca_net(feature_1)
        feature_1 = feature_tmp + self.stvit(feature_1)
        feature_1 = self.avgpool(feature_1) #(bs,2048,1,1)
        # feature_1 = feature_1.squeeze(2).squeeze(2) #(bs,2048)
        feature = feature + feature_1
        feature = feature.squeeze(2).squeeze(2)
        # feature_tmp_2 = feature

        # for i in range(4):
        #     feature = feature_tmp_2 + self.stvit(feature)
        # # x1 = feature + self.stvit(feature)# x1  (bs,2048,7,7) 
        # x1 = feature
        # x1 = self.avgpool(x1) #(bs,2048,1,1)
        # x1 = x1.squeeze(2).squeeze(2) #(bs,2048)

        out = self.regressor(torch.cat([feature, init_pose, init_shape, init_cam], dim=1))

        pred_pose = out[:, :self.pose_size].clone()
        pred_shape = out[:, self.pose_size:self.pose_size + self.shape_size].clone()
        pred_cam = out[:, self.pose_size + self.shape_size: self.pose_size + self.shape_size + self.cam_size].clone()

        pred_pose = rot6d_to_rotmat(pred_pose).view(batch_size, 24, 3, 3)
        return pred_pose, pred_shape, pred_cam


def FPNet(prestrained=False, **kwargs):

    model = fcn(num_classes=13)
    model_dict = model.state_dict()
    if prestrained:
        pretrained_params = torch.load(
            "/home/dell/lxy/sketch_3D/models/fpnet/pretrain_model/fpnet_224_seg_model_15_0754.pth")
        pretrained_params = {k: v for k, v in pretrained_params.items() if
                             k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained_params)
        model.load_state_dict(model_dict)
    return model


def sketch_body_net(smpl_mean_params=None,
                    pretrained=False,
                    checkpoint_file=None,
                    type='all'):
    """ Constructs an HMR model with ResNet50 backbone.
        Args:
            pretrained (bool): If True, returns a model pre-trained on ImageNet
            :param checkpoint_file:
            :param smpl_mean_params:
        """
    model = Sketch_Body_Net(smpl_mean_params, type)
    model_dict = model.state_dict()
    
    if pretrained:
        pretrained_params = torch.load(checkpoint_file)['model']
        pretrained_params = {k: v for k, v in pretrained_params.items() if
                             k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained_params)
        model['model'].load_state_dict(model_dict)
        checkpoint = torch.load(checkpoint_file)
        model.load_state_dict(checkpoint['model'], strict=False)
    return model


if __name__ == "__main__":
    net = sketch_body_net(smpl_mean_params="/home/dell/lxy/sketch_3D/data/smpl_mean_params.npz")
    images = torch.ones((1, 3, 224, 224))
    out = net(images)
    print(out)


###
# 这个是把较好结果(STVIt)改为hpr_single的情况,并且将Attention改为了sVIT,并把骨干网络改为了fcanet+mca
# ###