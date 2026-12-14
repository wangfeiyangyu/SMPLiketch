import cv2
import numpy as np
import torch
import torch.nn as nn
from einops import repeat, rearrange
from torch.nn import init

import config
import constants
from models.feature_net import get_resnet50, get_senet
from models.smpl import SMPL
from models.transformer import Transformer
from models.uper_head import UPerHead
from utils.geometry import rot6d_to_rotmat
from utils.pointnetEncoder import PointNet, get_image_pointset, PointFNet, SketchSeg
from inplace_abn import InPlaceABNSync
"""
This file contains the definitions of the various ResNet models.
Code adapted from https://github.com/pytorch/vision/blob/master/torchvision/models/resnet.py.
Forward pass was modified to discard the last fully connected layer
"""
import torch.nn as nn
import torch.utils.model_zoo as model_zoo
'''
This code is borrowed from Serge-weihao/CCNet-Pure-Pytorch
'''
import torch.nn.functional as F
from torch.nn import Softmax

import functools
# from inplace_abn import InPlaceABN, InPlaceABNSync
# BatchNorm2d = functools.partial(InPlaceABNSync, activation='identity')

def INF(B,H,W):

    return -torch.diag(torch.tensor(float("inf")).repeat(H), 0).unsqueeze(0).repeat(B * W, 1, 1)


class CrissCrossAttention(nn.Module):
    """ Criss-Cross Attention Module"""
    def __init__(self, in_dim):
        super(CrissCrossAttention,self).__init__()
        self.query_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim//8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim//8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.softmax = Softmax(dim=3)
        self.INF = INF
        self.gamma = nn.Parameter(torch.zeros(1))


    def forward(self, x):
        m_batchsize, _, height, width = x.size()
        proj_query = self.query_conv(x)
        proj_query_H = proj_query.permute(0,3,1,2).contiguous().view(m_batchsize*width,-1,height).permute(0, 2, 1)
        proj_query_W = proj_query.permute(0,2,1,3).contiguous().view(m_batchsize*height,-1,width).permute(0, 2, 1)
        proj_key = self.key_conv(x)
        proj_key_H = proj_key.permute(0,3,1,2).contiguous().view(m_batchsize*width,-1,height)
        proj_key_W = proj_key.permute(0,2,1,3).contiguous().view(m_batchsize*height,-1,width)
        proj_value = self.value_conv(x)
        proj_value_H = proj_value.permute(0,3,1,2).contiguous().view(m_batchsize*width,-1,height)
        proj_value_W = proj_value.permute(0,2,1,3).contiguous().view(m_batchsize*height,-1,width)
        energy_H = (torch.bmm(proj_query_H, proj_key_H)+self.INF(m_batchsize, height, width)).view(m_batchsize,width,height,height).permute(0,2,1,3)
        energy_W = torch.bmm(proj_query_W, proj_key_W).view(m_batchsize,height,width,width)
        concate = self.softmax(torch.cat([energy_H, energy_W], 3))

        att_H = concate[:,:,:,0:height].permute(0,2,1,3).contiguous().view(m_batchsize*width,height,height)
        #print(concate)
        #print(att_H)
        att_W = concate[:,:,:,height:height+width].contiguous().view(m_batchsize*height,width,width)
        out_H = torch.bmm(proj_value_H, att_H.permute(0, 2, 1)).view(m_batchsize,width,-1,height).permute(0,2,3,1)
        out_W = torch.bmm(proj_value_W, att_W.permute(0, 2, 1)).view(m_batchsize,height,-1,width).permute(0,2,1,3)
        #print(out_H.size(),out_W.size())
        return self.gamma*(out_H + out_W) + x

class RCCAModule(nn.Module):
    def __init__(self, in_channels, out_channels, num_classes):
        super(RCCAModule, self).__init__()
        inter_channels = in_channels // 4
        self.conva = nn.Sequential(nn.Conv2d(in_channels, inter_channels, 3, padding=1, bias=False),
                                   InPlaceABNSync(inter_channels))
        self.cca = CrissCrossAttention(inter_channels)
        self.convb = nn.Sequential(nn.Conv2d(inter_channels, inter_channels, 3, padding=1, bias=False),
                                   InPlaceABNSync(inter_channels))

        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels+inter_channels, out_channels, kernel_size=3, padding=1, dilation=1, bias=False),
            InPlaceABNSync(out_channels),
            nn.Dropout2d(0.1),
            # nn.Conv2d(512, num_classes, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Conv2d(2048, 2048, kernel_size=1, stride=1, padding=0, bias=True),
            nn.AdaptiveAvgPool2d((1,1))
            )

    def forward(self, x, recurrence=2):
        output = self.conva(x)
        for i in range(recurrence):
            output = self.cca(output)
        output = self.convb(output)

        output = self.bottleneck(torch.cat([x, output], 1))
        return output
model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
}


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

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        x = self.avgpool(x4)
        # x = x.view(x.size(0), -1)
        # remove final fully connected layer
        # x = self.fc(x)

        return x


def resnet50(pretrained=False, **kwargs):
    """Constructs a ResNet-50 model.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    model = ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls['resnet50']))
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

def SketchSegNet(num_points, pretrained=False, **kwargs):
    model = SketchSeg(num_points=num_points)
    model_dict = model.state_dict()
    if pretrained:
        pretrained_params = torch.load("./pretrained_model/seg_model_57.pth")
        pretrained_params = {k: v for k, v in pretrained_params.items() if
                             k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained_params)
        model.load_state_dict(model_dict)
    return model


class HPR(nn.Module):
    def __init__(self, smpl_mean_params=None, type='all', point_num=[128, 256, 512, 1024]):
        super(HPR, self).__init__()
        self.cam_size = 3
        self.pose_size = 144
        self.shape_size = 10
        self.type = type
        self.npose_per_joint = 6
        # self.smpl = SMPL(config.SMPL_MODEL_DIR,
        #                  create_transl=False)
        self.feature_net = resnet50(pretrained=True)

        self.ccnet = RCCAModule(2048, 2048, 1)

        self.pointfnet = PointFNet(point_num=point_num[2])

        # self.sketchseg1 = SketchSeg(num_points=point_num[0])
        # self.sketchseg2 = SketchSeg(num_points=point_num[1])
        # self.sketchseg3 = SketchSeg(num_points=point_num[2])
        # self.sketchseg4 = SketchSeg(num_points=point_num[3])

        self.sketchseg1 = SketchSegNet(num_points=point_num[0],pretrained=False)
        self.sketchseg2 = SketchSegNet(num_points=point_num[1],pretrained=False)
        self.sketchseg3 = SketchSegNet(num_points=point_num[2],pretrained=False)
        self.sketchseg4 = SketchSegNet(num_points=point_num[3],pretrained=False)

        self.point_net_1 = PointNet(point_num=point_num[0]) #128
        self.point_net_2 = PointNet(point_num=point_num[1]) #256
        self.point_net_3 = PointNet(point_num=point_num[2]) #512
        self.point_net_4 = PointNet(point_num=point_num[3]) #1024

        self.point_docoder = UPerHead(in_channels=[point_num[0],point_num[1],point_num[2],point_num[3]],
                                      in_index=[0,1,2,3],
                                      pool_scales=(1, 2, 3, 6),
                                      channels=1088,
                                      dropout_ratio=0.2,
                                      num_classes=1,
                                      norm_cfg=dict(type='BN', requires_grad=True),
                                      align_corners=False)

        self.pose_attention = Attention(dim=3136, heads=8, dim_head=64)

        self.shape_attention = Attention(dim=2048, heads=8, dim_head=64)

        self.cam_attention = Attention(dim=2048, heads=8, dim_head=64)

        self.pose_regressor = nn.Sequential(
            nn.Linear(1088 + 2048 + self.pose_size, 2048),
            nn.Dropout(),
            nn.Linear(2048, 1024),
            nn.Dropout(),
            # nn.Linear(1024, self.pose_size)
        )
        self.joint_regs = nn.ModuleList()
        for joint_idx, ancestor_idx in enumerate(constants.ANCESTOR_INDEX):
            regressor = nn.Linear(1024 + self.npose_per_joint * len(ancestor_idx), self.npose_per_joint)
            nn.init.xavier_uniform_(regressor.weight, gain=0.01)
            self.joint_regs.append(regressor)

        self.shape_regressor = nn.Sequential(
            nn.Linear(2048 + self.shape_size, 1024),
            nn.Dropout(),
            nn.Linear(1024, 1024),
            nn.Dropout(),
            nn.Linear(1024, self.shape_size)
        )
        self.cam_regressor = nn.Sequential(
            nn.Linear(2048 + self.cam_size, 1024),
            nn.Dropout(),
            nn.Linear(1024, 1024),
            nn.Dropout(),
            nn.Linear(1024, self.cam_size)
        )

        mean_params = np.load(smpl_mean_params)
        init_pose = torch.from_numpy(mean_params['pose'][:]).unsqueeze(0)
        init_shape = torch.from_numpy(mean_params['shape'][:].astype('float32')).unsqueeze(0)
        init_cam = torch.from_numpy(mean_params['cam']).unsqueeze(0)
        self.register_buffer('init_pose', init_pose)
        self.register_buffer('init_shape', init_shape)
        self.register_buffer('init_cam', init_cam)

    def forward(self, x, point, init_pose=None, init_shape=None, init_cam=None):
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

        feature = self.feature_net(x)  #(bs,2048,1,1)


        feature =self.ccnet(feature).squeeze(2).squeeze(2) #ccnet-> (bs,2048,1,1)  feature(bs,2048)
        # lxy test
        point4 = point.squeeze(1) #point4 (16,512,2)

        p1 = self.pointfnet(point4)
        point1 = p1[0]
        point2 = p1[1]
        point3 = p1[2]
        #上面这一步的目的是为了把产生point1-point4的数据传入UperHead，但是point4是原数据，point1-3是特征图


        pointFeat_1 = self.sketchseg1(point1.transpose(1, 2)).unsqueeze(1).permute(0,3,1,2)
        pointFeat_2 = self.sketchseg2(point2.transpose(1, 2)).unsqueeze(1).permute(0,3,1,2)
        pointFeat_3 = self.sketchseg3(point3.transpose(1, 2)).unsqueeze(1).permute(0,3,1,2)
        pointFeat_4 = self.sketchseg4(point4.transpose(1, 2)).unsqueeze(1).permute(0,3,1,2)

        # point_feature_1 = self.point_net_1(point1).unsqueeze(2).transpose(1, 3)
        # point_feature_2 = self.point_net_2(point2).unsqueeze(2).transpose(1, 3)
        # point_feature_3 = self.point_net_3(point3).unsqueeze(2).transpose(1, 3)
        # point_feature_4 = self.point_net_4(point4).unsqueeze(2).transpose(1, 3)
        #传入point_net_1的张量形状应该是（batch_size,point_num,2)
        #self.point_net_1(point1)返回的结果数据形状为(batch_size, 1088)


        # point_feature = self.point_docoder(
        #     [point_feature_1, point_feature_2, point_feature_3, point_feature_4]).squeeze()
        point_feature = self.point_docoder(
            [pointFeat_1, pointFeat_2, pointFeat_3, pointFeat_4]).squeeze()
        #point_docoder接收4个(bs,c,1,1088)形状的数据 返回的point_feature为(bs.1088)形状

        global_feature = torch.cat([feature, point_feature], dim=1).unsqueeze(1)
        #global_feature为（bs,1,3136) feature是经过resnetheccnet提取的特征图，作用于图像数据，把图像数据于点云数据做一个融合再传入回归器

        feature = feature.unsqueeze(1)

        x1 = global_feature + self.pose_attention(global_feature)


        x1 = self.pose_regressor(torch.cat([x1.squeeze(1), init_pose], dim=1))
        pose = []
        for ancestor_idx, reg in zip(constants.ANCESTOR_INDEX, self.joint_regs):
            ances = torch.cat([x1] + [pose[i] for i in ancestor_idx], dim=1)
            pose.append(reg(ances))
        pred_pose = torch.cat(pose, dim=1)


        if self.type == 'all':
            # x2 = feature + self.shape_attention(feature.unsqueeze(1)).squeeze(1)
            # x3 = feature + self.cam_attention(feature.unsqueeze(1)).squeeze(1)
            x2 = feature.squeeze(1) + self.shape_attention(feature).squeeze(1)
            x3 = feature.squeeze(1) + self.cam_attention(feature).squeeze(1)
        else:
            with torch.no_grad():
                # x2 = feature + self.shape_attention(feature.unsqueeze(1)).squeeze(1)
                # x3 = feature + self.cam_attention(feature.unsqueeze(1)).squeeze(1)
                x2 = feature.squeeze(1) + self.shape_attention(feature).squeeze(1)
                x3 = feature.squeeze(1) + self.cam_attention(feature).squeeze(1)


        pred_shape = init_shape
        pred_cam = init_cam

        if self.type == 'all':
            pred_shape = self.shape_regressor(torch.cat([x2, pred_shape], dim=1))
            pred_cam = self.cam_regressor(torch.cat([x3, pred_cam], dim=1))
        else:
            with torch.no_grad():
                pred_shape = self.shape_regressor(torch.cat([x2, pred_shape], dim=1))
                pred_cam = self.cam_regressor(torch.cat([x3, pred_shape], dim=1))

        pred_pose = rot6d_to_rotmat(pred_pose).view(batch_size, 24, 3, 3)
        return pred_pose, pred_shape, pred_cam



def hpr_pointnet_net(smpl_mean_params=None,
                     pretrained=False,
                     checkpoint_file=None,
                     type='all',
                     point_num=[64, 128, 256, 512]):
    """ Constructs an HMR model with ResNet50 backbone.
        Args:
            pretrained (bool): If True, returns a model pre-trained on ImageNet
            :param checkpoint_file:
            :param smpl_mean_params:
        """
    if type != 'all':
        type = 'pose'
    model = HPR(smpl_mean_params=smpl_mean_params, type=type, point_num=point_num)
    if pretrained:
        checkpoint = torch.load(checkpoint_file)
        model.load_state_dict(checkpoint['model'], strict=False)
    return model


if __name__ == "__main__":
    net = hpr_pointnet_net(smpl_mean_params='../data/smpl_mean_params.npz',)

    images = torch.randn((16,3,224,224))
    points = torch.randn(16,1,512,2)

    net(images, points)
