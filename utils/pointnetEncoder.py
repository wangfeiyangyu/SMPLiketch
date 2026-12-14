import cv2
import torch
import torch.nn.parallel
import torch.utils.data
from torch.autograd import Variable
import numpy as np
import torch.nn.functional as F


# import models.pointnet.pointnet_utils as utils
class PointFNet(torch.nn.Module):
    def __init__(self, channel=2, point_num=512):
        super(PointFNet, self).__init__()

        self.layer1  = torch.nn.Sequential(
            torch.nn.Conv1d(in_channels=channel,out_channels=64,kernel_size=1),
            torch.nn.BatchNorm1d(64),
            torch.nn.ReLU()
        )
        self.layer2 = torch.nn.Sequential(
            torch.nn.Conv1d(in_channels=64, out_channels=64, kernel_size=1),
            torch.nn.BatchNorm1d(64),
            torch.nn.ReLU()
        )
        self.layer3 = torch.nn.Sequential(
            torch.nn.Conv1d(in_channels=64, out_channels=128, kernel_size=1),
            torch.nn.BatchNorm1d(128),
            torch.nn.ReLU()
        )
        self.layer4 = torch.nn.Sequential(
            torch.nn.Conv1d(in_channels=128, out_channels=256, kernel_size=1),
            torch.nn.BatchNorm1d(256),
            torch.nn.ReLU()
        )
        self.avgpool = torch.nn.AvgPool1d(point_num, stride=1)

    def forward(self, points):
        B, N, C = points.size()
        points = points.transpose(2, 1) #(B,2,pointnum)
        local_feature1 = self.layer1(points) #(B,64,pointnum)
        local_feature2 = self.layer2(local_feature1) #(B,64,pointnum)
        local_feature3 = self.layer3(local_feature2) #(B,128,pointnum)
        local_feature4 = self.layer4(local_feature3) #(B,256,point)
        global_feature1 = torch.max(local_feature2, 2, keepdim=True)[0]
        global_feature2 = torch.max(local_feature3, 2, keepdim=True)[0]
        global_feature3 = torch.max(local_feature4, 2, keepdim=True)[0]

        global_feature1 = global_feature1.view(-1, 64, 1).repeat(1,1,C)
        global_feature2 = global_feature2.view(-1, 128, 1).repeat(1,1,C)
        global_feature3 = global_feature3.view(-1, 256, 1).repeat(1,1,C)
        return [global_feature1, global_feature2, global_feature3]





class PointNet(torch.nn.Module):
    def __init__(self, channel=2, point_num=64):
        super(PointNet, self).__init__()

        self.layer1 = torch.nn.Sequential(
            torch.nn.Conv1d(in_channels=channel, out_channels=64, kernel_size=1),
            torch.nn.BatchNorm1d(64),
            torch.nn.ReLU()
        )

        self.layer2 = torch.nn.Sequential(
            torch.nn.Conv1d(in_channels=64, out_channels=64, kernel_size=1),
            torch.nn.BatchNorm1d(64),
            torch.nn.ReLU()
        )

        self.layer3 = torch.nn.Sequential(
            torch.nn.Conv1d(in_channels=64, out_channels=128, kernel_size=1),
            torch.nn.BatchNorm1d(128),
            torch.nn.ReLU()
        )

        self.layer4 = torch.nn.Sequential(
            torch.nn.Conv1d(in_channels=128, out_channels=1024, kernel_size=1),
            torch.nn.BatchNorm1d(1024),
            torch.nn.ReLU()
        )

        # self.avgpool = torch.nn.AvgPool1d(point_num, stride=1)
        self.avgpool = torch.nn.MaxPool1d(512, stride=1)

    def forward(self, points):
        B, N, C = points.size()
        points = points.transpose(2, 1)
        # print(points.size())    # torch.Size([batch_size, point_num, 2])
        #layer1传入的参数形状应该是（batch_size, 2, point_num)
        local_fetures_1 = self.layer1(points)
        # print(features.size())    # torch.Size([batch_size, 64, point_num])
        local_fetures_2 = self.layer2(local_fetures_1)
        # print(features.size())    # torch.Size([batch_size, 64, point_num])
        local_fetures_3 = self.layer3(local_fetures_2)
        # print(features.size())    # torch.Size([batch_size, 128, point_num])
        global_fetures = self.layer4(local_fetures_3)
        # print(features.size())    # torch.Size([batch_size, 1024, point_num])
        global_fetures = torch.max(global_fetures, 2, keepdim=True)[0]
        # print(global_fetures.size())    # torch.Size([batch_size, 1024, 1])
        global_fetures = global_fetures.view(-1, 1024, 1).repeat(1, 1, N)
        # print(features.size())    # torch.Size([batch_size, 1024, point_num])
        fetures = torch.cat([local_fetures_2, global_fetures], 1)
        # print(features.size())    # torch.Size([batch_size, 1088, point_num])
        # fetures = self.avgpool(fetures).view(B, -1)
        # fetures = self.avgpool(fetures).view(B, -1).unsqueeze(2).repeat(1,1,N)
        # print(features.size())    # torch.Size([batch_size, 1088])
        return fetures


'''
# classification
class PointNetEncoder(torch.nn.Module):
    def __init__(self, cfg):
        super(PointNetEncoder, self).__init__()
        self.cfg = cfg

        self.feat = PointNet(channel=2)
        self.layer1 = torch.nn.Sequential(
            torch.nn.Linear(1024, 512),
            torch.nn.BatchNorm1d(512),
            torch.nn.ReLU()
        )

        self.layer2 = torch.nn.Sequential(
            torch.nn.Linear(512, 256),
            torch.nn.Dropout(p=0.4),
            torch.nn.BatchNorm1d(256),
            torch.nn.ReLU()
        )

        self.layer3 = torch.nn.Sequential(
            torch.nn.Linear(256, self.cfg.CONST.FEATURE_DIM),
            torch.nn.Sigmoid()
        )

    def forward(self, x):
        x = self.feat(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x
'''

# segmentation
class PointNetEncoder(torch.nn.Module):
    def __init__(self):
        super(PointNetEncoder, self).__init__()

        self.feat = PointNet(channel=2)
        self.layer1 = torch.nn.Sequential(
            torch.nn.Conv1d(1088, 512, 1),
            torch.nn.BatchNorm1d(512),
            torch.nn.ReLU()
        )

        self.layer2 = torch.nn.Sequential(
            torch.nn.Conv1d(512, 256, 1),
            torch.nn.BatchNorm1d(256),
            torch.nn.ReLU()
        )

        self.layer3 = torch.nn.Sequential(
            torch.nn.Conv1d(256, 64, 1),
            torch.nn.BatchNorm1d(64),
            torch.nn.ReLU()
        )

        # self.avgpool = torch.nn.AvgPool2d(8, stride=1)

    def forward(self, points):
        # batch_size, point_num, channel = points.size()
        point_features = self.feat(points)
        # print(features.size())    # torch.Size([batch_size, 1088, point_num])
        point_features = self.layer1(point_features)
        # print(features.size())    # torch.Size([batch_size, 512, point_num])
        point_features = self.layer2(point_features)
        # print(features.size())    # torch.Size([batch_size, 256, point_num])
        point_features = self.layer3(point_features)
        # print(features.size())    # torch.Size([batch_size, 64, point_num])
        point_features = point_features.transpose(2, 1)
        # print(features.size())    # torch.Size([batch_size, point_num, 64])
        # point_features = point_features.reshape((point_features.shape[0], point_features.shape[1], 8, 8))
        # point_features = self.avgpool(point_features).view(point_features.shape[0], -1)
        return point_features

class get_loss(torch.nn.Module):
    def __init__(self, mat_diff_loss_scale=0.001):
        super(get_loss, self).__init__()
        self.mat_diff_loss_scale = mat_diff_loss_scale

    def forward(self, pred, target, trans_feat):
        loss = F.nll_loss(pred, target)
        mat_diff_loss = feature_transform_reguliarzer(trans_feat)

        total_loss = loss + mat_diff_loss * self.mat_diff_loss_scale
        return total_loss


def feature_transform_reguliarzer(trans):
    d = trans.size()[1]
    I = torch.eye(d)[None, :, :]
    if trans.is_cuda:
        I = I.cuda()
    loss = torch.mean(torch.norm(torch.bmm(trans, trans.transpose(2, 1)) - I, dim=(1, 2)))
    return loss

def get_image_pointset(image, npoint=64):
    """
    Input:
        image: images data, [height, width, channel]
        npoint: number of samples
    Return:
        all_points: sampled points, [npoint, 2]
    """
    # height, width, channel = image.shape
    # search_value = torch.tensor(data=[1.0, 1.0, 1.0], dtype=torch.float32)
    # all_points = torch.zeros(size=(batch_size, npoint, 2), dtype=torch.float32)
    image_points = torch.where(torch.mean(input=image, dim=2) > 0.5)
    image_points = torch.stack(image_points, dim=1)
    sample_points = farthest_point_sample(image_points, npoint)
    return image_points[sample_points]


def farthest_point_sample(xy, npoint=32):
    """
    Input:
        xy: pointcloud data, [N, 2]
        npoint: number of samples
    Return:
        centroids: sampled point index, [npoint]
    """
    N, C = xy.shape
    centroids = torch.zeros(size=(npoint,), dtype=torch.long).to(xy.device)
    distance = (torch.ones(N) * 1e10).long().to(xy.device)
    farthest = torch.randint(low=0, high=N, size=(1,), dtype=torch.long).to(xy.device)
    if N > npoint:  # 2D图像的有效像素点数超过取样点数
        for i in range(npoint):
            centroids[i] = farthest
            centroid = xy[farthest, :].view(1, 2)
            dist = torch.sum(input=(xy - centroid) ** 2, dim=-1)
            mask = dist < distance
            distance[mask] = dist[mask]
            farthest = torch.max(distance, dim=-1)[1]
    else:  # 像素值不足取样
        centroids[0:N] = torch.randperm(N)  # 随机打乱原像素排序,保证取到所有有效值
        centroids[N:npoint] = torch.randint(low=0, high=N, size=(npoint - N,))  # 剩余取样点,随机取值
    return centroids

def normalize_point_cloud(point_cloud, size):
    # 获取点云数据的最小值和最大值
    # min_val_x = np.min(point_cloud[:, 0])
    # max_val_x = np.max(point_cloud[:, 0])
    # min_val_y = np.min(point_cloud[:, 1])
    # max_val_y = np.max(point_cloud[:, 1])

    # # 计算归一化参数
    # scale_x = (max_val - min_val) / (max_val_x - min_val_x)
    # scale_y = (max_val - min_val) / (max_val_y - min_val_y)

    # # 应用归一化参数
    # normalized_point_cloud = np.copy(point_cloud)
    # normalized_point_cloud[:, 0] = (normalized_point_cloud[:, 0] - min_val_x) * scale_x + min_val
    # normalized_point_cloud[:, 1] = (normalized_point_cloud[:, 1] - min_val_y) * scale_y + min_val
    # 计算点云的质心
    centroid = np.mean(point_cloud, axis=0)

    # # 将质心移到原点
    normalized_points = (point_cloud - centroid) / size
    
    #计算标准差和均值
    mean = np.mean(normalized_points, axis=0)
    std = np.std(normalized_points, axis=0)

    # 标准差均值归一化
    normalized_points = (normalized_points - mean) / std

    return normalized_points

import torch.nn as nn

class PointNetfeat(nn.Module):
    def __init__(self, num_points = 512, global_feat = True):
        super(PointNetfeat, self).__init__()
        self.conv1 = torch.nn.Conv1d(2, 64, 1)
        self.conv2 = torch.nn.Conv1d(64, 128, 1)
        self.conv3 = torch.nn.Conv1d(128, 1024, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        # if num_points == 64:
        #     self.mp1 = torch.nn.MaxPool1d(64)
        # elif num_points == 128:
        #     self.mp1 = torch.nn.MaxPool1d(128)
        # elif num_points == 256:
        #     self.mp1 = torch.nn.MaxPool1d(256)
        self.mp1 = torch.nn.MaxPool1d(num_points)
        self.num_points = num_points
        self.global_feat = global_feat
    def forward(self, x):
        batchsize = x.size()[0]
        #x = x.transpose(2,1)
        #x = torch.bmm(x, trans)
        #x = x.transpose(2,1)
        x = F.relu(self.bn1(self.conv1(x)))
        pointfeat = x
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        x = self.mp1(x)
        x = x.view(-1, 1024)
        if self.global_feat:
            return x.view(-1, 1024, 1).repeat(1, 1, self.num_points)
        else:
            x = x.view(-1, 1024, 1).repeat(1, 1, self.num_points)
            return torch.cat([x, pointfeat], 1)


class PointLocalFeat3(nn.Module):
    def __init__(self, num_points = 512, global_feat = True):
        super(PointLocalFeat3, self).__init__()
        self.conv1 = torch.nn.Conv1d(2, 64, 3, padding=1)
        self.conv2 = torch.nn.Conv1d(64, 128, 3)
        self.conv3 = torch.nn.Conv1d(128, 1024, 3)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        if num_points == 64:
            self.mp1 = torch.nn.MaxPool1d(60)
        elif num_points == 128:
            self.mp1 = torch.nn.MaxPool1d(124)
        elif num_points == 256:
            self.mp1 = torch.nn.MaxPool1d(252)
        elif num_points == 512:
            self.mp1 = torch.nn.MaxPool1d(508)
        self.num_points = num_points
        self.global_feat = global_feat
    def forward(self, x):
        batchsize = x.size()[0]
        x = F.relu(self.bn1(self.conv1(x)))
        pointfeat = x
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        x = self.mp1(x)
        x = x.view(-1, 1024)
        if self.global_feat:
            return x.view(-1, 1024, 1).repeat(1, 1, self.num_points)
        else:
            x = x.view(-1, 1024, 1).repeat(1, 1, self.num_points)
            return torch.cat([x, pointfeat], 1)


class PointLocalFeat5(nn.Module):
    def __init__(self, num_points = 512, global_feat = True):
        super(PointLocalFeat5, self).__init__()
        self.conv1 = torch.nn.Conv1d(2, 64, 5, padding=2)
        self.conv2 = torch.nn.Conv1d(64, 128, 5)
        self.conv3 = torch.nn.Conv1d(128, 1024, 5)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        if num_points == 64:
            self.mp1 = torch.nn.MaxPool1d(56)
        elif num_points == 128:
            self.mp1 = torch.nn.MaxPool1d(120)
        elif num_points == 256:
            self.mp1 = torch.nn.MaxPool1d(248)
        elif num_points == 512:
            self.mp1 = torch.nn.MaxPool1d(504)
        self.num_points = num_points
        self.global_feat = global_feat
    def forward(self, x):
        batchsize = x.size()[0]
        x = F.relu(self.bn1(self.conv1(x)))
        pointfeat = x
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        x = self.mp1(x)
        x = x.view(-1, 1024)
        if self.global_feat:
            return x.view(-1, 1024, 1).repeat(1, 1, self.num_points)
        else:
            x = x.view(-1, 1024, 1).repeat(1, 1, self.num_points)
            return torch.cat([x, pointfeat], 1)

class SketchSeg(nn.Module):
    def __init__(self, num_points = 512, k = 2):
        super(SketchSeg, self).__init__()
        self.num_points = num_points
        self.k = k
        global_feat_flag = False
        self.feat = PointNetfeat(num_points, global_feat=global_feat_flag)
        self.localfeat3 = PointLocalFeat3(num_points, global_feat=global_feat_flag)
        self.localfeat5 = PointLocalFeat5(num_points, global_feat=global_feat_flag)
        self.conv1 = torch.nn.Conv1d(3264, 1088, 1)
        self.conv2 = torch.nn.Conv1d(1024, 512, 1)
        self.conv3 = torch.nn.Conv1d(512, 256, 1)
        self.conv4 = torch.nn.Conv1d(256, 128, 1)
        self.conv5 = torch.nn.Conv1d(128, self.k, 1)
        self.bn1 = nn.BatchNorm1d(1088)
        self.bn2 = nn.BatchNorm1d(512)
        self.bn3 = nn.BatchNorm1d(256)
        self.bn4 = nn.BatchNorm1d(128)

        self.avgpool = nn.AdaptiveAvgPool2d(512)

    def forward(self, x):
        batchsize = x.size()[0] #x形状是（batch_size, 2 , 512)
        x_1 = self.feat(x) #(batch_size,1088,512)
        x_3 = self.localfeat3(x) #(batch_size,1088,512)
        x_5 = self.localfeat5(x) #(batch_size,1088,512)
        x = torch.cat([x_1, x_3], 1)  #(batch_size,2176,512)
        x = torch.cat([x, x_5], 1) #(batch_size, 3264,512)
        x = F.relu(self.bn1(self.conv1(x))) #(batch_size,1088,512)
        # x = F.relu(self.bn2(self.conv2(x))) #(batch_size,512,512)
        # x = F.relu(self.bn3(self.conv3(x))) #(batch_size,256,512)
        # x = F.relu(self.bn4(self.conv4(x))) #(batch_size,128,512)
        # x = self.conv5(x)  #(batch_size,2,512)
        # x = x.transpose(2,1).contiguous() #(batch_size,512,2)
        # x = F.log_softmax(x.view(-1,self.k), dim=-1) #(8192,2)
        # x = x.view(batchsize, self.num_points, self.k) #(batch_size,512,2)

        return x





if __name__== "__main__" :
    # net = PointNetEncoder()
    # images = cv2.imread('datasets/data/sketch-mpi-inf-3dhp/S1/Seq2/imageFrames/video_0/frame_000002_canny.png')[:, :, ::-1].astype(np.float32)
    # point = get_image_pointset(torch.from_numpy(images))
    # net(point.unsqueeze(0).float())
    net = PointNet()
    x = torch.randn(16,512,2)
    net(x)
