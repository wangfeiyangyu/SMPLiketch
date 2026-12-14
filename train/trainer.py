import random
import importlib.util
import os

import torch
import torch.nn as nn
import numpy as np
from torch.cuda.amp import GradScaler
from torchgeometry import rotation_matrix_to_angle_axis
from torch.optim.lr_scheduler import ReduceLROnPlateau
from models.hybrik.hybrikTransformerSMPL24 import HybrikTransformerSMPL24
import utils.geometry_utils as gu
from datasets import MixedDataset

from models import SMPL
from models.cmr import GraphCNN, SMPLParamRegressor
from models.cmr.mesh import Mesh
from models.geometric_layers import orthographic_projection
# from models.pymaf import pymaf_net
from models.hmr.hmr import HMRNetBase
from models.hpr_attention import hpr_attention_net
from models.hpr_single_attention import hpr_single_attention_net
from models.hpr_no_attention import hpr_no_attention_net
from models.hpr_pointnet import hpr_pointnet_net
from models.maed.models import MAED
from models.pose_vit import PoseVit
from models.sketchBodyNet.sketch_body_net import sketch_body_net, sketch_body_net_2scale
from models.sketchBodyNet.sketch_body_net_V2 import sketch_body_net_V2
from models.pifm.model import SketchBodyNet
from models.spin import spin

# from models.smpler.Trans import smpler
from models.smpler.XYNet import Xynet
from models.smpler.initQuery import initQuery
from models.smpler.update import update

from smplify import SMPLify
from utils.facal_loss import BCEFocalLoss
# 下面import的三个包分别是用于透视投影、rodrigues3D旋转变换公式、平移估计相机位置
from utils.geometry import batch_rodrigues, perspective_projection, estimate_translation
# 裁剪图像、翻转图像
from utils.imutils import crop, flip_img
from utils.pose_utils import get_joints
from utils.renderer import Renderer, visualize_reconstruction
# 部分渲染
from utils.part_utils import PartRenderer
from utils import BaseTrainer
import cv2 as cv

import config
import constants

import torch.nn.functional as F

from models.sketchBodyNet.graphAE import FullyConvAE
from models.sketchBodyNet.mesh_vq_vae import MeshVQVAE


def load_sketch_body_net_org(smpl_mean_params, model_type, model_file):
    if not os.path.isabs(model_file):
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        model_file = os.path.join(repo_root, model_file)

    spec = importlib.util.spec_from_file_location("sketch_body_net_org_module", model_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "sketch_body_net"):
        raise AttributeError("{} does not define sketch_body_net".format(model_file))
    return module.sketch_body_net(smpl_mean_params=smpl_mean_params, type=model_type)


def normalize(x, p=2, dim=-1, eps=1e-12):
    """
    手动实现归一化功能。

    Args:
        x (torch.Tensor): 输入张量。
        p (float): 范数类型，默认是 2 范数。
        dim (int): 按照哪个维度进行归一化，默认是最后一个维度。
        eps (float): 避免除以零的小值，默认是 1e-12。

    Returns:
        torch.Tensor: 归一化后的张量。
    """
    norm = torch.norm(x, p=p, dim=dim, keepdim=True).clamp_min(eps)  # 防止除以零
    return x / norm


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True  # 设置随机数种子
    print("当前随机数种子： " + str(seed))


def seed_everything(seed):
    np.random.seed(seed)  # Numpy module.
    random.seed(seed)  # Python random module.
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        # torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def mpjpe(predicted, target):
    """
    计算 Mean Per Joint Position Error (MPJPE)

    参数:
        predicted (torch.Tensor): 预测的3D关节点坐标，形状 (batch_size, num_joints, 3)
        target (torch.Tensor): 真实的3D关节点坐标，形状 (batch_size, num_joints, 3)

    返回:
        torch.Tensor: 平均MPJPE误差（标量）
    """
    assert predicted.shape == target.shape, "预测和目标的形状必须相同"

    # 计算每个关节点的欧氏距离 (L2范数)
    error = torch.sqrt(((predicted - target) ** 2).sum(dim=-1)).mean(
        dim=-1)

    return error


class Trainer(BaseTrainer):

    def init_fn(self):
        self.seed = int(getattr(self.options, 'seed', 3407))
        self.options.seed = self.seed
        # setup_seed(self.seed)
        seed_everything(self.seed)

        self.train_ds = MixedDataset(self.options, ignore_3d=self.options.ignore_3d, is_train=True)

        if self.options.model_name == 'cmr':
            # create Mesh object
            self.mesh = Mesh()
            self.faces = self.mesh.faces.to(self.device)
            self.graph_cnn = GraphCNN(self.mesh.adjmat,
                                      self.mesh.ref_vertices.t(),
                                      num_channels=256,
                                      num_layers=5
                                      ).to(self.device)

            # SMPL Parameter regressor
            self.smpl_param_regressor = SMPLParamRegressor().to(self.device)

            # Setup a joint optimizer for the 2 models
            self.optimizer = torch.optim.Adam(
                params=list(self.graph_cnn.parameters()) + list(self.smpl_param_regressor.parameters()),
                lr=self.options.lr,
                betas=(0.9, 0.999),
                weight_decay=0)
            self.models_dict = {'graph_cnn': self.graph_cnn, 'smpl_param_regressor': self.smpl_param_regressor}

        if self.options.model_name == 'sketch_body_net':
            # self.model = sketch_body_net(smpl_mean_params=config.SMPL_MEAN_PARAMS, type=self.options.type,pretrained=True, checkpoint_file="/home/dell/lxy/sketch_3D/logs/sketch_body_net/fpnet/train_HPR_FCN_ResnNet50_step_lr5e-5_bs32/checkpoints/120_71and78_58and181_70and96_58.pt").to(
            #         self.device)
            self.model = sketch_body_net(smpl_mean_params=config.SMPL_MEAN_PARAMS, type=self.options.type).to(
                self.device)
            self.optimizer = torch.optim.Adam(params=self.model.parameters(),
                                              lr=self.options.lr,
                                              weight_decay=0.)
            self.models_dict = {'model': self.model}
        if self.options.model_name == 'sketch_body_net_2scale':
            self.model = sketch_body_net_2scale(smpl_mean_params=config.SMPL_MEAN_PARAMS, type=self.options.type).to(
                self.device)
            self.optimizer = torch.optim.Adam(params=self.model.parameters(),
                                              lr=self.options.lr,
                                              weight_decay=0.)
            self.models_dict = {'model': self.model}
        if self.options.model_name == 'sketch_body_net_org':
            self.model = load_sketch_body_net_org(
                config.SMPL_MEAN_PARAMS,
                self.options.type,
                getattr(self.options, 'model_file', 'sketch_body_net_org copy.py')
            ).to(self.device)
            self.optimizer = torch.optim.Adam(params=self.model.parameters(),
                                              lr=self.options.lr,
                                              weight_decay=0.)
            self.models_dict = {'model': self.model}
        if self.options.model_name == 'smpler':
            self.model = Xynet(smpl_mean_params=config.SMPL_MEAN_PARAMS, batch_size=self.options.batch_size,
                               type=self.options.type).to(
                self.device)
            self.optimizer = torch.optim.Adam(params=self.model.parameters(),
                                              lr=self.options.lr,
                                              weight_decay=0)
            self.models_dict = {'model': self.model}
        if self.options.model_name == 'sketch_body_net_V2':
            self.model = sketch_body_net_V2(smpl_mean_params=config.SMPL_MEAN_PARAMS, type=self.options.type).to(
                self.device)
            self.optimizer = torch.optim.Adam(params=self.model.parameters(),
                                              lr=self.options.lr,
                                              weight_decay=0)
            self.models_dict = {'model': self.model}
        # if self.options.model_name == 'sketch_body_net_pose_shape':
        #     self.model = sketch_body_net_v4(smpl_mean_params=config.SMPL_MEAN_PARAMS, type=self.options.type).to(
        #         self.device)
        #     self.optimizer = torch.optim.AdamW(params=self.model.parameters(),
        #                                       lr=self.options.lr,
        #                                       weight_decay=1e-6)
        #     self.scaler = GradScaler(enabled=True)
        #     self.accumulation_steps = 4
        #     self.models_dict = {'model': self.model}

        if self.options.model_name == 'hpr':
            self.model = hpr_attention_net(smpl_mean_params=config.SMPL_MEAN_PARAMS, type=self.options.type).to(
                self.device)
            # self.model = hpr_attention_net(smpl_mean_params=config.SMPL_MEAN_PARAMS,pretrained=True, checkpoint_file='/home/dell/lxy/sketch_3D/logs/sketch_body_net/fpnet/train_hpr_lr5e_predtrained/checkpoints/122_63and80_87and196_24and97_18.pt', type=self.options.type).to(
            #     self.device)
            self.optimizer = torch.optim.Adam(params=self.model.parameters(),
                                              lr=self.options.lr,
                                              weight_decay=0)
            self.models_dict = {'model': self.model}
        if self.options.model_name == 'hpr_no_attention':
            self.model = hpr_no_attention_net(smpl_mean_params=config.SMPL_MEAN_PARAMS, type=self.options.type).to(
                self.device)
            self.optimizer = torch.optim.Adam(params=self.model.parameters(),
                                              lr=self.options.lr,
                                              weight_decay=0)
            self.models_dict = {'model': self.model}
        if self.options.model_name == 'hpr_single':
            self.model = hpr_single_attention_net(smpl_mean_params=config.SMPL_MEAN_PARAMS, type=self.options.type).to(
                self.device)
            self.optimizer = torch.optim.Adam(params=self.model.parameters(),
                                              lr=self.options.lr,
                                              weight_decay=0)
            self.models_dict = {'model': self.model}
        if self.options.model_name == 'hpr_pointnet':
            self.model = hpr_pointnet_net(smpl_mean_params=config.SMPL_MEAN_PARAMS, type=self.options.type,
                                          point_num=self.options.point_num).to(self.device)
            self.optimizer = torch.optim.Adam(params=self.model.parameters(),
                                              lr=self.options.lr,
                                              weight_decay=0)
            self.models_dict = {'model': self.model}
        # if self.options.model_name == 'pymaf':
        #     self.model = pymaf_net(smpl_mean_params=config.SMPL_MEAN_PARAMS, pretrained=True).to(self.device)
        #     self.optimizer = torch.optim.Adam(params=self.model.parameters(),
        #                                       lr=self.options.lr,
        #                                       weight_decay=0)
        #     self.models_dict = {'model': self.model}
        if self.options.model_name == 'hmr':
            self.model = HMRNetBase(self.options.batch_size).to(self.device)
            self.optimizer = torch.optim.Adam(params=self.model.parameters(),
                                              lr=self.options.lr,
                                              weight_decay=0)
            self.models_dict = {'model': self.model}
        if self.options.model_name == 'spin':
            self.model = spin(config.SMPL_MEAN_PARAMS, pretrained=True).to(self.device)
            self.optimizer = torch.optim.Adam(params=self.model.parameters(),
                                              lr=self.options.lr,
                                              weight_decay=0)
            self.models_dict = {'model': self.model}
            # Load dictionary of fits
            # self.fits_dict = FitsDict(self.options, self.train_ds)
        if self.options.model_name == 'pose_vit':
            self.model = PoseVit(config.SMPL_MEAN_PARAMS).to(self.device)
            self.optimizer = torch.optim.Adam(params=self.model.parameters(),
                                              lr=self.options.lr,
                                              weight_decay=0)
            self.models_dict = {'model': self.model}
        if self.options.model_name == 'maed':
            self.model = MAED().to(self.device)
            self.optimizer = torch.optim.Adam(params=self.model.parameters(),
                                              lr=self.options.lr,
                                              weight_decay=0)
            self.models_dict = {'model': self.model}
        if self.options.model_name == 'hybrik':
            self.model = HybrikTransformerSMPL24().to(self.device)
            self.optimizer = torch.optim.Adam(params=self.model.parameters(),
                                              lr=self.options.lr,
                                              weight_decay=0)
            self.models_dict = {'model': self.model}
        if self.options.model_name == 'pifm':
            self.model = SketchBodyNet(encoder=self.options.encoder).to(self.device)
            self.optimizer = torch.optim.Adam(params=self.model.parameters(),
                                              lr=self.options.lr,
                                              weight_decay=0)
            self.models_dict = {'model': self.model}
        self.scheduler = ReduceLROnPlateau(self.optimizer, factor=0.1, patience=1000, verbose=False, eps=1e-10)
        self.smpl = SMPL(config.SMPL_MODEL_DIR,
                         batch_size=self.options.batch_size,
                         create_transl=False).to(self.device)
        # Per-vertex loss on the shape
        self.criterion_shape = nn.L1Loss().to(self.device)
        # Keypoint (2D and 3D) loss
        # No reduction because confidence weighting needs to be applied
        self.criterion_keypoints = nn.MSELoss(reduction='none').to(self.device)
        # Loss for SMPL parameter regression
        self.criterion_regr = nn.MSELoss().to(self.device)
        self.criterion_shape_2d = BCEFocalLoss()
        self.optimizers_dict = {'optimizer': self.optimizer}
        self.focal_length = constants.FOCAL_LENGTH

        # Initialize SMPLify fitting module
        self.smplify = SMPLify(step_size=1e-2, batch_size=self.options.batch_size,
                               num_iters=self.options.num_smplify_iters, focal_length=self.focal_length)
        if self.options.pretrained_checkpoint is not None:
            self.load_pretrained(checkpoint_file=self.options.pretrained_checkpoint)

        # Create renderer
        # self.renderer = Renderer(focal_length=self.focal_length, img_res=self.options.img_res, faces=self.smpl.faces)

        self.renderer = PartRenderer()
        # Renderer for visualization
        self.renderer_s = Renderer(faces=self.smpl.faces)
        # self.normalize_img = Normalize(mean=constants.IMG_NORM_MEAN, std=constants.IMG_NORM_STD)

        self.joint_mapper_h36m = constants.H36M_TO_J17
        self.joint_mapper_gt = constants.J24_TO_J17

        # Regressor for H36m joints
        J_regressor = torch.from_numpy(np.load(config.JOINT_REGRESSOR_H36M)).float()

        self.J_regressor_batch = J_regressor[None, :].expand(self.options.batch_size, -1, -1).to(self.device)

        self.to_lsp = list(range(14))

        mean_params = np.load(config.SMPL_MEAN_PARAMS)
        self.init_shape = torch.from_numpy(mean_params['shape'][:].astype('float32')).unsqueeze(0).expand(
            self.options.batch_size, -1).to(self.device)
        self.init_cam = torch.from_numpy(mean_params['cam']).unsqueeze(0).expand(self.options.batch_size, -1).to(
            self.device)

    def finalize(self):
        self.fits_dict.save()

    def reprojection_loss(self, pred_v, gt_2d, pred_cam):
        J_regressor_batch = self.J_regressor_batch
        pred_3dkpt = torch.matmul(J_regressor_batch, pred_v)
        pred_3dkpt = pred_3dkpt[:, constants.H36M_TO_J17]
        pred_2d = orthographic_projection(pred_3dkpt, pred_cam)
        l1_loss = torch.nn.L1Loss(reduction="none")
        loss = l1_loss(pred_2d, gt_2d[:, :, :2]).mean(dim=-1) * gt_2d[:, :, -1]
        return loss.mean()

    def keypoint_loss(self, pred_keypoints_2d, gt_keypoints_2d, has_kepoints):
        """ Compute 2D reprojection loss on the keypoints.
        The loss is weighted by the confidence.
        The available keypoints are different for each dataset.
        """
        pred_keypoints_2d = pred_keypoints_2d[has_kepoints == 1]
        gt_keypoints_2d = gt_keypoints_2d[has_kepoints == 1]
        l1_loss = torch.nn.MSELoss(reduction="none")
        if len(pred_keypoints_2d) > 0:
            conf = gt_keypoints_2d[:, :, -1].unsqueeze(-1).clone()
            loss = (conf * l1_loss(pred_keypoints_2d, gt_keypoints_2d[:, :, :-1])).mean()
        else:
            loss = torch.FloatTensor(1).fill_(0.).to(self.device)
        return loss

    def keypoint_3d_loss(self, pred_keypoints_3d, gt_keypoints_3d, has_pose_3d):
        """Compute 3D keypoint loss for the examples that 3D keypoint annotations are available.
        The loss is weighted by the confidence.
        """
        gt_keypoints_3d = gt_keypoints_3d[has_pose_3d == 1]
        pred_keypoints_3d = pred_keypoints_3d[has_pose_3d == 1]
        if len(gt_keypoints_3d) > 0:
            return (self.criterion_keypoints(pred_keypoints_3d, gt_keypoints_3d)).mean()
        else:
            return torch.FloatTensor(1).fill_(0.).to(self.device)

    def keypoint_3d_part_loss(self, pred_keypoints_3d, gt_keypoints_3d, has_pose_3d):
        """Compute 3D keypoint loss for the examples that 3D keypoint annotations are available.
        The loss is weighted by the confidence.
        """
        conf = gt_keypoints_3d[:, :, -1].unsqueeze(-1).clone()
        gt_keypoints_3d = gt_keypoints_3d[:, :, :-1].clone()
        gt_keypoints_3d = gt_keypoints_3d[has_pose_3d == 1]
        conf = conf[has_pose_3d == 1]
        pred_keypoints_3d = pred_keypoints_3d[has_pose_3d == 1]
        if len(gt_keypoints_3d) > 0:
            gt_pelvis = (gt_keypoints_3d[:, 2, :] + gt_keypoints_3d[:, 3, :]) / 2
            gt_keypoints_3d = gt_keypoints_3d - gt_pelvis[:, None, :]
            pred_pelvis = (pred_keypoints_3d[:, 2, :] + pred_keypoints_3d[:, 3, :]) / 2
            pred_keypoints_3d = pred_keypoints_3d - pred_pelvis[:, None, :]
            return (conf * self.criterion_keypoints(pred_keypoints_3d, gt_keypoints_3d)).mean()
        else:
            return torch.FloatTensor(1).fill_(0.).to(self.device)

    def shape_loss(self, pred_vertices, gt_vertices, has_smpl):
        """Compute per-vertex loss on the shape for the examples that SMPL annotations are available."""
        pred_vertices_with_shape = pred_vertices[has_smpl == 1]
        gt_vertices_with_shape = gt_vertices[has_smpl == 1]
        if len(gt_vertices_with_shape) > 0:
            return self.criterion_shape(pred_vertices_with_shape, gt_vertices_with_shape)
        else:
            return torch.FloatTensor(1).fill_(0.).to(self.device)

    def smpl_losses(self, pred_rotmat, pred_betas, gt_pose, gt_betas, has_smpl_pose, has_smpl_shape=None):
        if has_smpl_shape is None:
            has_smpl_shape = has_smpl_pose
        pred_rotmat_valid = pred_rotmat[has_smpl_pose == 1]
        gt_rotmat_valid = batch_rodrigues(gt_pose.view(-1, 3)).view(-1, 24, 3, 3)[has_smpl_pose == 1]
        pred_betas_valid = pred_betas[has_smpl_shape == 1]
        gt_betas_valid = gt_betas[has_smpl_shape == 1]
        if len(pred_rotmat_valid) > 0:
            loss_regr_pose = self.criterion_regr(pred_rotmat_valid, gt_rotmat_valid)
        else:
            loss_regr_pose = torch.FloatTensor(1).fill_(0.).to(self.device)
        if len(pred_betas_valid) > 0:
            loss_regr_betas = self.criterion_regr(pred_betas_valid, gt_betas_valid)
        else:
            loss_regr_betas = torch.FloatTensor(1).fill_(0.).to(self.device)
        return loss_regr_pose, loss_regr_betas

    def position_loss(self, pre_camera, camera, has_camera):
        pre_camera = pre_camera[has_camera]
        camera = camera[has_camera]
        return self.criterion_regr(pre_camera, camera)

    def compute_itc_loss(self, image_embeds, text_embeds, temperature=0.07):

        # 归一化嵌入
        image_embeds = F.normalize(image_embeds, dim=-1)
        text_embeds = F.normalize(text_embeds, dim=-1)

        # 相似度矩阵
        similarity_matrix = torch.matmul(image_embeds, text_embeds.t()) / temperature

        # 标签
        batch_size = similarity_matrix.size(0)
        labels = torch.arange(batch_size).to(similarity_matrix.device)

        # 对比损失
        itc_loss_image = F.cross_entropy(similarity_matrix, labels)  # 图像->文本
        itc_loss_text = F.cross_entropy(similarity_matrix.t(), labels)  # 文本->图像

        return (itc_loss_image + itc_loss_text) / 2

    def rgb_processing(self, rgb_img, center, scale, rot, flip, pn):
        """Process rgb image and do augmentation."""
        rgb_img = crop(rgb_img, center, scale,
                       [constants.IMG_RES, constants.IMG_RES], rot=rot)
        pn = pn.cpu().numpy()
        # flip the image
        if flip:
            rgb_img = flip_img(rgb_img)
        # in the rgb image we add pixel noise in a channel-wise manner
        rgb_img[:, :, 0] = np.minimum(255.0, np.maximum(0.0, rgb_img[:, :, 0] * pn[0]))
        rgb_img[:, :, 1] = np.minimum(255.0, np.maximum(0.0, rgb_img[:, :, 1] * pn[1]))
        rgb_img[:, :, 2] = np.minimum(255.0, np.maximum(0.0, rgb_img[:, :, 2] * pn[2]))
        # (3,224,224),float,[0,1]
        rgb_img = np.transpose(rgb_img.astype('float32'), (2, 0, 1)) / 255.0
        return rgb_img

    def get_mesh_idx(self, mesh, rot=None, pose_3d=None, gt_mesh=None):
        modelconv_config = {
            'batch': 32,
            'connection_folder': '/home/stu/deeplearning/lxy/sketch_3d/models/sketchBodyNet/ConnectionMatrices/',
            'initial_connection_fn': '/home/stu/deeplearning/lxy/sketch_3d/models/sketchBodyNet/ConnectionMatrices/_pool0.npy',
            'connection_layer_lst': ["pool0", "pool1", "pool2", "pool3", "pool4", "pool5", "pool6",
                                     "unpool6", "unpool5", "unpool4", "unpool3", "unpool2", "unpool1", "unpool0"],
            'channel_lst': [32, 32, 64, 64, 128, 128, 9, 128, 128, 64, 64, 32, 32, 3],
            'weight_num_lst': [9, 0, 9, 0, 9, 0, 9, 9, 0, 9, 0, 9, 0, 9],
            'residual_rate_lst': [0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]
        }
        model_config = {
            'num_embeddings': 512,
            'embedding_dim': 9,
            'commitment_cost': 0.25,
            'decay': 0.99,  # 注意：YAML中是0.99，但类定义默认值是0，这里需要特别确认
            'num_quantizer': 1,
            # shared_codebook 参数没有出现在YAML中，使用类定义的默认值False
        }
        with torch.no_grad():
            fully_conv_ae = FullyConvAE(modelconv_config, test_mode=True).cuda()
            mesh_vqvae = MeshVQVAE(fully_conv_ae, **model_config).cuda()
            mesh_vqvae.load("/home/stu/deeplearning/lxy/sketch_3d/models/sketchBodyNet/mesh-vqvae_54")
            fully_conv_ae.init_test_mode()
            indices = mesh_vqvae.get_codebook_indices(mesh)
            # original_mesh = mesh_vqvae.decode(indices)
            # gt_v = (rot @ original_mesh.transpose(2, 1)).transpose(2, 1)
            #
            # regressor_h36m = torch.matmul(self.J_regressor_batch, gt_v)
            # pred_pelvis = regressor_h36m[:, [0], :].clone()
            # pred_keypoints_3d = regressor_h36m[:, constants.H36M_TO_J17, :]
            # pred_keypoints_3d_vqvae = pred_keypoints_3d - pred_pelvis
            #
            # regressor_smpl = torch.matmul(self.J_regressor_batch, gt_mesh)
            # pred_pelvis = regressor_smpl[:, [0], :].clone()
            # pred_keypoints_3d = regressor_smpl[:, constants.H36M_TO_J17, :]
            # pred_keypoints_3d_smpl = pred_keypoints_3d - pred_pelvis
            #
            # gt_pose = pose_3d[:, constants.J24_TO_J17, :-1].cuda()
            #
            # mpj1 = mpjpe(pred_keypoints_3d_vqvae, pred_keypoints_3d_smpl)
            # mpj2 = mpjpe(pred_keypoints_3d_vqvae, gt_pose)
            # mpj3 = mpjpe(gt_pose, pred_keypoints_3d_smpl)
            # print('vqvae_smplgt_MPJPE: ', mpj1.mean())
            # print('vqvae_pose3d_MPJPE: ', mpj2.mean())
            # print('pose3d_smplgt_MPJPE: ', mpj3.mean())

        return indices

    def train_step(self, input_batch, step):
        # print("step: ", step)
        if self.options.model_name == 'shpr':
            self.model.train()
            # Get data from the batch
            images = input_batch['img']  # input image(batch_size, 3, 224, 224)
            gt_keypoints_2d = input_batch['keypoints']  # 2D keypoints
            gt_pose = input_batch['pose']  # SMPL pose parameters
            gt_betas = input_batch['beta']  # SMPL beta parameters
            gt_camera = input_batch['camera']
            gt_joints = input_batch['pose_3d']  # 3D pose
            has_smpl = input_batch['has_smpl'].byte()  # flag that indicates whether SMPL parameters are valid
            has_pose_3d = input_batch['has_pose_3d'].byte()  # flag that indicates whether 3D pose is valid

            # # Get GT vertices and model joints
            gt_output = self.smpl(gt_pose, gt_betas)
            gt_vertices = gt_output.vertices
            gt_model_joints = gt_output.joints

            # # De-normalize 2D keypoints from [-1,1] to pixel space
            # Feed images in the network to predict camera and SMPL parameters

            pred_rotmat, pred_betas, pred_camera = self.model(images)
            # 触发SMPL.forward()
            pre_output = self.smpl(pred_rotmat, pred_betas)
            pred_vertices = pre_output.vertices
            pred_joints = pre_output.joints
            # 由3Djoints + camera 得到 2D keypoints（正交投影）orthographic_projection是投影函数
            pred_keypoints_2d = orthographic_projection(pred_joints[:, 25:, :], pred_camera)[:, :, :2]

            loss_regr_pose, loss_regr_betas, loss_regr_camera = self.smpl_losses(pred_rotmat, pred_betas,
                                                                                 gt_pose, gt_betas,
                                                                                 has_smpl)

            # Compute 3D keypoint loss
            loss_keypoints_3d_smpl = self.keypoint_3d_loss(pred_joints, gt_model_joints, has_smpl)
            loss_keypoints_3d = self.keypoint_3d_part_loss(pred_joints, gt_joints, has_pose_3d)
            loss_keypoints_2d = self.keypoint_loss(pred_keypoints_2d, gt_keypoints_2d[:, 25:, :])
            loss_regr_camera = self.criterion_regr(pred_camera, gt_camera)

            # Per-vertex loss for the shape ？
            loss_shape = self.shape_loss(pred_vertices, gt_vertices, has_smpl)

            loss = loss_keypoints_3d + loss_regr_pose

            loss *= 10
            # Do backprop
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            # self.scheduler.step(loss)

            # Pack output arguments for tensorboard logging
            output = {'pred_vertices': pred_vertices.detach(),
                      'opt_vertices': gt_vertices,
                      'pred_camera': pred_camera.detach(),
                      'opt_camera': gt_camera.detach()}
            losses = {'loss': loss.detach().item(),
                      'loss_keypoints_3d': loss_keypoints_3d.detach().item(),
                      # 'loss_regr_pose': loss_regr_pose.detach().item(),
                      # 'loss_regr_betas': loss_regr_betas.detach().item(),
                      'loss_shape_3d': loss_shape.detach().item(),
                      'loss_cam': loss_regr_camera.detach().item(),
                      'loss_keypoints_3d_smpl': loss_keypoints_3d_smpl.detach().item(),
                      'loss_keypoints_2d': loss_keypoints_2d.detach().item()}

            return output, losses

        if self.options.model_name == 'cmr':
            self.graph_cnn.train()
            self.smpl_param_regressor.train()
            # Get data from the batch
            images = input_batch['img']  # input image(batch_size, 3, 224, 224)
            gt_keypoints_2d = input_batch['keypoints']  # 2D keypoints
            gt_pose = input_batch['pose']  # SMPL pose parameters
            gt_betas = input_batch['beta']  # SMPL beta parameters
            gt_camera = input_batch['camera']
            gt_joints = input_batch['pose_3d']  # 3D pose
            has_smpl_pose = input_batch['has_smpl_pose'].bool()  # flag that indicates whether SMPL parameters are valid
            has_smpl_shape = input_batch['has_smpl_shape'].bool()
            has_smpl = input_batch['has_smpl'].bool()
            has_pose_3d = input_batch['has_pose_3d'].bool()  # flag that indicates whether 3D pose is valid
            # has_camera = input_batch['has_camera'].bool()
            has_keypoints = input_batch['has_keypoints'].bool()

            batch_size = images.shape[0]

            gt_output = self.smpl(gt_pose, gt_betas)
            gt_vertices = gt_output.vertices

            # Feed image in the GraphCNN
            # Returns subsampled mesh and camera parameters
            pred_vertices_sub, pred_camera = self.graph_cnn(images)

            # Upsample mesh in the original size
            pred_vertices = self.mesh.upsample(pred_vertices_sub.transpose(1, 2))

            # Prepare input for SMPL Parameter regressor
            # The input is the predicted and template vertices subsampled by a factor of 4
            # Notice that we detach the GraphCNN
            x = pred_vertices_sub.transpose(1, 2).detach()
            x = torch.cat([x, self.mesh.ref_vertices[None, :, :].expand(batch_size, -1, -1)], dim=-1)

            # Estimate SMPL parameters and render vertices
            pred_rotmat, pred_shape = self.smpl_param_regressor(x)
            pred_output = self.smpl(pred_rotmat, pred_shape)
            pred_vertices_smpl = pred_output.vertices

            # Get 3D and projected 2D keypoints from the regressed shape
            pred_keypoints_3d, gt_keypoints2d_17, gt_keypoints_3d_17 = get_joints(pred_vertices,
                                                                                  gt_keypoints_2d[:, 25:, :], gt_joints)
            pred_keypoints_2d = orthographic_projection(pred_keypoints_3d, pred_camera)[:, :, :2]
            pred_keypoints_3d_smpl = pred_output.joints
            pred_keypoints_2d_smpl = orthographic_projection(pred_keypoints_3d_smpl[:, 25:, :], pred_camera.detach())[:,
                                     :, :2]

            # GraphCNN losses
            loss_keypoints = self.keypoint_loss(pred_keypoints_2d, gt_keypoints2d_17, has_keypoints)
            loss_keypoints_3d = self.keypoint_3d_part_loss(pred_keypoints_3d, gt_keypoints_3d_17, has_pose_3d)
            loss_shape = self.shape_loss(pred_vertices, gt_vertices, has_smpl)

            # SMPL regressor losses
            loss_keypoints_smpl = self.keypoint_loss(pred_keypoints_2d_smpl, gt_keypoints_2d[:, 25:, :], has_keypoints)
            loss_keypoints_3d_smpl = self.keypoint_3d_part_loss(pred_keypoints_3d_smpl[:, 25:, :], gt_joints,
                                                                has_pose_3d)
            loss_shape_smpl = self.shape_loss(pred_vertices_smpl, gt_vertices, has_smpl)
            # loss_regr_pose, loss_regr_betas = self.smpl_losses(pred_rotmat, pred_shape, gt_pose, gt_betas, has_smpl)
            loss_regr_pose, loss_regr_betas = self.smpl_losses(pred_rotmat, pred_shape, gt_pose, gt_betas,
                                                               has_smpl_pose, has_smpl_shape)
            loss_regr_camera = self.criterion_regr(pred_camera, gt_camera)

            # Add losses to compute the total loss
            loss = loss_shape_smpl + loss_keypoints_3d_smpl + \
                   loss_regr_pose + 0.1 * loss_regr_betas + loss_shape + loss_keypoints_3d + loss_keypoints + loss_keypoints_smpl
            #
            # Do backprop
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            # self.scheduler.step(loss)

            # Pack output arguments for tensorboard logging
            output = {'pred_vertices': pred_vertices_smpl.detach(),
                      'opt_vertices': gt_vertices,
                      'pred_camera': pred_camera.detach(),
                      'opt_camera': gt_camera.detach(),
                      'pred_keypoints_2d': pred_keypoints_2d.detach(),
                      'gt_keypoints_2d': gt_keypoints_2d[:, 25:, :].detach()}
            losses = {'loss': loss.detach().item(),
                      'loss_keypoints': loss_keypoints.detach().item(),
                      'loss_keypoints_3d': loss_keypoints_3d.detach().item(),
                      'loss_shape': loss_shape.detach().item(),
                      'loss_keypoints_smpl': loss_keypoints_smpl.detach().item(),
                      'loss_keypoints_3d_smpl': loss_keypoints_3d_smpl.detach().item(),
                      'loss_shape_smpl': loss_shape_smpl.detach().item(),
                      'loss_regr_pose': loss_regr_pose.detach().item(),
                      'loss_regr_betas': loss_regr_betas.detach().item(),
                      'loss_regr_camera': loss_regr_camera.detach().item()}

            return output, losses
        if self.options.model_name == 'smpler':
            self.model.train()
            # Get data from the batch
            images = input_batch['img']  # input image(batch_size, 3, 224, 224)
            imagesorg = input_batch['img_orig']
            gt_keypoints_2d = input_batch['keypoints']  # 2D keypoints
            gt_pose = input_batch['pose']  # SMPL pose parameters
            gt_betas = input_batch['beta']  # SMPL beta parameters
            gt_joints = input_batch['pose_3d']  # 3D pose
            has_smpl_pose = input_batch['has_smpl_pose'].bool()  # flag that indicates whether SMPL parameters are valid
            has_smpl_shape = input_batch['has_smpl_shape'].bool()
            has_smpl = input_batch['has_smpl'].bool()
            has_pose_3d = input_batch['has_pose_3d'].bool()  # flag that indicates whether 3D pose is valid
            has_keypoints = input_batch['has_keypoints'].bool()

            # # Get GT vertices and model joints
            if self.options.name == 'train_pose':
                gt_betas = self.init_shape
            gt_output = self.smpl(gt_pose, gt_betas)
            gt_vertices = gt_output.vertices
            gt_model_joints = gt_output.joints

            # Feed images in the network to predict camera and SMPL parameters
            lists = self.model(images)

            pred_rotmat = lists[-1][1][0]
            pred_betas = lists[-1][1][1]
            pred_camera = lists[-1][1][2]

            pred_vertices = lists[-1][0].vertices
            pred_joints = lists[-1][0].joints
            pred_keypoints_2d = orthographic_projection(pred_joints[:, 25:, :], pred_camera)[:, :, :2]

            loss_regr_pose, loss_regr_betas = self.smpl_losses(pred_rotmat, pred_betas,
                                                               gt_pose, gt_betas,
                                                               has_smpl_pose, has_smpl_shape)

            # pred_keypoints_3d, gt_keypoints2d_17, gt_keypoints_3d_17 = get_joints(pred_vertices,
            #                                                                       gt_keypoints_2d[:, 25:, :], gt_joints)
            # pred_keypoints_2d = orthographic_projection(pred_keypoints_3d, pred_camera)[:, :, :2]
            # Compute 3D keypoint loss
            loss_keypoints_3d_smpl = self.keypoint_3d_loss(pred_joints, gt_model_joints, has_pose_3d)
            loss_keypoints_3d = self.keypoint_3d_part_loss(pred_joints[:, 25:, :], gt_joints, has_pose_3d)
            loss_keypoints_2d = self.keypoint_loss(pred_keypoints_2d, gt_keypoints_2d[:, 25:, :], has_keypoints)
            # loss_regr_camera = self.position_loss(pred_camera, gt_camera, has_keypoints)

            # Per-vertex loss for the shape ？
            loss_shape = self.shape_loss(pred_vertices, gt_vertices, has_smpl)
            if self.options.type == 'all':
                loss = loss_keypoints_3d + loss_regr_pose + loss_regr_betas * 0.01 + loss_shape + loss_keypoints_2d
            elif self.options.type == '3d':
                loss = loss_regr_pose + loss_keypoints_3d
            else:
                loss = loss_keypoints_2d

            # Do backprop
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Pack output arguments for tensorboard logging
            output = {'pred_vertices': pred_vertices.detach(),
                      'opt_vertices': gt_vertices.detach(),
                      'pred_camera': pred_camera.detach(),
                      'opt_camera': self.init_cam.detach(),
                      'pred_keypoints_2d': pred_keypoints_2d.detach(),
                      'gt_keypoints_2d': gt_keypoints_2d[:, 25:, :].detach()}
            losses = {'loss': loss.detach().item(),
                      'loss_keypoints_3d': loss_keypoints_3d.detach().item(),
                      'loss_regr_pose': loss_regr_pose.detach().item(),
                      'loss_regr_betas': loss_regr_betas.detach().item(),
                      'loss_shape_3d': loss_shape.detach().item(),
                      'loss_keypoints_3d_smpl': loss_keypoints_3d_smpl.detach().item(),
                      'loss_keypoints_2d': loss_keypoints_2d.detach().item()}

            return output, losses

        if self.options.model_name == 'hybrik' or self.options.model_name == 'hpr' or self.options.model_name == 'hpr_single' or self.options.model_name == 'sketch_body_net' or self.options.model_name == 'sketch_body_net_2scale' or self.options.model_name == 'sketch_body_net_org' or self.options.model_name == 'hpr_no_attention':
            self.model.train()
            # Get data from the batch
            images = input_batch['img']  # input image(batch_size, 3, 224, 224)
            imagesorg = input_batch['img_orig']
            gt_keypoints_2d = input_batch['keypoints']  # 2D keypoints
            gt_pose = input_batch['pose']  # SMPL pose parameters
            gt_betas = input_batch['beta']  # SMPL beta parameters
            gt_joints = input_batch['pose_3d']  # 3D pose
            gt_camera = input_batch['camera']
            has_smpl_pose = input_batch['has_smpl_pose'].bool()  # flag that indicates whether SMPL parameters are valid
            has_smpl_shape = input_batch['has_smpl_shape'].bool()
            has_smpl = input_batch['has_smpl'].bool()
            has_pose_3d = input_batch['has_pose_3d'].bool()  # flag that indicates whether 3D pose is valid
            has_keypoints = input_batch['has_keypoints'].bool()

            gt_output = self.smpl(gt_pose, gt_betas)
            gt_vertices = gt_output.vertices
            gt_model_joints = gt_output.joints

            # Feed images in the network to predict camera and SMPL parameters
            pred_rotmat, pred_betas, pred_camera = self.model(images)

            pre_output = self.smpl(pred_rotmat, pred_betas)
            pred_vertices = pre_output.vertices
            pred_joints = pre_output.joints
            pred_keypoints_2d = orthographic_projection(pred_joints[:, 25:, :], pred_camera)[:, :, :2]

            loss_regr_pose, loss_regr_betas = self.smpl_losses(pred_rotmat, pred_betas,
                                                               gt_pose, gt_betas,
                                                               has_smpl_pose, has_smpl_shape)

            # Compute 3D keypoint loss
            loss_keypoints_3d = self.keypoint_3d_part_loss(pred_joints[:, 25:, :], gt_joints, has_pose_3d)
            # print("gt_joints.shape: ", gt_joints.shape) (bs, 24, 4)
            loss_keypoints_2d = self.keypoint_loss(pred_keypoints_2d, gt_keypoints_2d[:, 25:, :], has_keypoints)

            # Per-vertex loss for the shape ？
            loss_shape = self.shape_loss(pred_vertices, gt_vertices, has_smpl)

            if self.options.type == 'all':
                loss = loss_shape + loss_regr_pose + loss_regr_betas * 0.01 + loss_keypoints_2d + loss_keypoints_3d
            elif self.options.type == '3d':
                loss = loss_regr_pose + loss_keypoints_3d
            else:
                loss = loss_keypoints_2d

            # Do backprop
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Pack output arguments for tensorboard logging
            output = {'pred_vertices': pred_vertices.detach(),
                      'opt_vertices': gt_vertices.detach(),
                      'pred_camera': pred_camera.detach(),
                      'opt_camera': self.init_cam.detach(),
                      'pred_keypoints_2d': pred_keypoints_2d.detach(),
                      'gt_keypoints_2d': gt_keypoints_2d[:, 25:, :].detach()}
            losses = {'loss': loss.detach().item(),
                      'loss_keypoints_3d': loss_keypoints_3d.detach().item(),
                      'loss_regr_pose': loss_regr_pose.detach().item(),
                      'loss_regr_betas': loss_regr_betas.detach().item(),
                      'loss_shape_3d': loss_shape.detach().item(),
                      # 'loss_keypoints_3d_smpl': loss_keypoints_3d_smpl.detach().item(),
                      'loss_keypoints_2d': loss_keypoints_2d.detach().item()}

            return output, losses

        if self.options.model_name == 'sketch_body_net_V2':
            self.model.train()
            # Get data from the batch
            images = input_batch['img']  # input image(batch_size, 3, 224, 224)
            imagesorg = input_batch['img_orig']
            gt_keypoints_2d = input_batch['keypoints']  # 2D keypoints
            gt_pose = input_batch['pose']  # SMPL pose parameters
            gt_betas = input_batch['beta']  # SMPL beta parameters
            gt_joints = input_batch['pose_3d']  # 3D pose
            has_smpl_pose = input_batch['has_smpl_pose'].bool()  # flag that indicates whether SMPL parameters are valid
            has_smpl_shape = input_batch['has_smpl_shape'].bool()
            has_smpl = input_batch['has_smpl'].bool()
            has_pose_3d = input_batch['has_pose_3d'].bool()  # flag that indicates whether 3D pose is valid
            has_keypoints = input_batch['has_keypoints'].bool()
            point = input_batch['point']

            # # Get GT vertices and model joints
            if self.options.name == 'train_pose':
                gt_betas = self.init_shape
            gt_output = self.smpl(gt_pose, gt_betas)
            gt_vertices = gt_output.vertices
            gt_model_joints = gt_output.joints

            # Feed images in the network to predict camera and SMPL parameters
            pred_rotmat, pred_betas, pred_camera = self.model(images, point)

            # if self.options.name == 'train_pose':
            #     pred_betas = self.init_shape
            #     pred_camera = self.init_cam

            pre_output = self.smpl(pred_rotmat, pred_betas)
            pred_vertices = pre_output.vertices
            pred_joints = pre_output.joints
            pred_keypoints_2d = orthographic_projection(pred_joints[:, 25:, :], pred_camera)[:, :, :2]

            loss_regr_pose, loss_regr_betas = self.smpl_losses(pred_rotmat, pred_betas,
                                                               gt_pose, gt_betas,
                                                               has_smpl_pose, has_smpl_shape)

            # pred_keypoints_3d, gt_keypoints2d_17, gt_keypoints_3d_17 = get_joints(pred_vertices,
            #                                                                       gt_keypoints_2d[:, 25:, :], gt_joints)
            # pred_keypoints_2d = orthographic_projection(pred_keypoints_3d, pred_camera)[:, :, :2]
            # Compute 3D keypoint loss
            loss_keypoints_3d_smpl = self.keypoint_3d_loss(pred_joints, gt_model_joints, has_pose_3d)
            loss_keypoints_3d = self.keypoint_3d_part_loss(pred_joints[:, 25:, :], gt_joints, has_pose_3d)
            loss_keypoints_2d = self.keypoint_loss(pred_keypoints_2d, gt_keypoints_2d[:, 25:, :], has_keypoints)
            # loss_regr_camera = self.position_loss(pred_camera, gt_camera, has_keypoints)

            # Per-vertex loss for the shape ？
            loss_shape = self.shape_loss(pred_vertices, gt_vertices, has_smpl)
            if self.options.type == 'all':
                loss = loss_keypoints_3d + loss_regr_pose + loss_regr_betas * 0.01 + loss_shape + loss_keypoints_2d
            elif self.options.type == '3d':
                loss = loss_regr_pose + loss_keypoints_3d
            else:
                loss = loss_keypoints_2d

            # Do backprop
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Pack output arguments for tensorboard logging
            output = {'pred_vertices': pred_vertices.detach(),
                      'opt_vertices': gt_vertices.detach(),
                      'pred_camera': pred_camera.detach(),
                      'opt_camera': self.init_cam.detach(),
                      'pred_keypoints_2d': pred_keypoints_2d.detach(),
                      'gt_keypoints_2d': gt_keypoints_2d[:, 25:, :].detach()}
            losses = {'loss': loss.detach().item(),
                      'loss_keypoints_3d': loss_keypoints_3d.detach().item(),
                      'loss_regr_pose': loss_regr_pose.detach().item(),
                      'loss_regr_betas': loss_regr_betas.detach().item(),
                      'loss_shape_3d': loss_shape.detach().item(),
                      'loss_keypoints_3d_smpl': loss_keypoints_3d_smpl.detach().item(),
                      'loss_keypoints_2d': loss_keypoints_2d.detach().item()}

            return output, losses
        if self.options.model_name == 'sketch_body_net_pose_shape':
            self.model.train()
            # Get data from the batch
            images = input_batch['img']  # input image(batch_size, 3, 224, 224)
            gt_pose = input_batch['pose']  # SMPL pose parameters
            gt_betas = input_batch['beta']  # SMPL beta parameters
            has_smpl_pose = input_batch['has_smpl_pose'].bool()
            has_smpl_shape = input_batch['has_smpl_shape'].bool()
            gt_joints = input_batch['pose_3d']  # 3D pose
            # has_smpl = input_batch['has_smpl'].bool()  # flag that indicates whether SMPL parameters are valid
            has_pose_3d = input_batch['has_pose_3d'].bool()  # flag that indicates whether 3D pose is valid
            gt_keypoints_2d = input_batch['keypoints']  # 2D keypoints
            has_keypoints = input_batch['has_keypoints'].bool()
            camera = input_batch['camera']
            point = input_batch['point']

            # # Get GT vertices and model joints
            gt_output = self.smpl(gt_pose, gt_betas)
            gt_vertices = gt_output.vertices
            gt_model_joints = gt_output.joints

            # Feed images in the network to predict camera and SMPL parameters
            if self.options.use_2d_point and not self.options.only_use_2d_point:
                pred_rotmat, pred_betas, pred_camera = self.model(images, point)
            elif self.options.only_use_2d_point:
                pred_rotmat, pred_betas, pred_camera = self.model(point)
            else:
                pred_rotmat, pred_betas, pred_camera = self.model(images)

            pre_output = self.smpl(pred_rotmat, pred_betas)
            pred_vertices = pre_output.vertices
            pred_joints = pre_output.joints

            pred_keypoints_2d = orthographic_projection(pred_joints[:, 25:, :], pred_camera)[:, :, :2]

            loss_regr_pose, loss_regr_betas = self.smpl_losses(pred_rotmat, pred_betas,
                                                               gt_pose, gt_betas,
                                                               has_smpl_pose, has_smpl_shape)

            # Compute 3D keypoint loss
            loss_keypoints_3d_smpl = self.keypoint_3d_loss(pred_joints, gt_model_joints, has_smpl_pose & has_smpl_shape)
            loss_keypoints_3d = self.keypoint_3d_part_loss(pred_joints[:, 25:, :], gt_joints, has_pose_3d)
            loss_keypoints_2d = self.keypoint_loss(pred_keypoints_2d, gt_keypoints_2d[:, 25:, :], has_keypoints)

            # Per-vertex loss for the shape ？
            loss_shape = self.shape_loss(pred_vertices, gt_vertices, has_smpl_shape & has_smpl_pose)
            if self.options.type == 'all':
                loss = loss_keypoints_3d + loss_keypoints_3d_smpl + loss_regr_pose + loss_regr_betas * 0.1 + loss_shape + loss_keypoints_2d
            elif self.options.type == '3d':
                loss = loss_regr_pose

            # Do backprop
            self.scaler.scale(loss).backward()
            if (step + 1) % self.accumulation_steps == 0:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            # Pack output arguments for tensorboard logging
            output = {'pred_vertices': pred_vertices.detach(),
                      'opt_vertices': gt_vertices.detach(),
                      'pred_camera': pred_camera.detach(),
                      'opt_camera': camera.detach()}
            losses = {'loss': loss.detach().item(),
                      'loss_keypoints_2d': loss_keypoints_2d.item(),
                      'loss_keypoints_3d': loss_keypoints_3d.detach().item(),
                      'loss_regr_pose': loss_regr_pose.detach().item(),
                      'loss_regr_betas': loss_regr_betas.detach().item(),
                      'loss_shape_3d': loss_shape.detach().item(),
                      'loss_keypoints_3d_smpl': loss_keypoints_3d_smpl.detach().item()}

            return output, losses
        if self.options.model_name == 'hpr_pointnet':
            self.model.train()
            # Get data from the batch
            images = input_batch['img']  # input image(batch_size, 3, 224, 224)
            point = input_batch['point']
            gt_keypoints_2d = input_batch['keypoints']  # 2D keypoints
            gt_pose = input_batch['pose']  # SMPL pose parameters
            gt_betas = input_batch['beta']  # SMPL beta parameters
            gt_joints = input_batch['pose_3d']  # 3D pose
            has_smpl = input_batch['has_smpl'].bool()  # flag that indicates whether SMPL parameters are valid
            has_pose_3d = input_batch['has_pose_3d'].bool()  # flag that indicates whether 3D pose is valid
            has_camera = input_batch['has_camera'].bool()

            # # Get GT vertices and model joints
            if self.options.name == 'train_pose':
                gt_betas = self.init_shape
            gt_output = self.smpl(gt_pose, gt_betas)
            gt_vertices = gt_output.vertices
            gt_model_joints = gt_output.joints

            # Feed images in the network to predict camera and SMPL parameters
            pred_rotmat, pred_betas, pred_camera = self.model(images, point)

            # if self.options.name == 'train_pose':
            #     pred_betas = self.init_shape
            #     pred_camera = self.init_cam

            pre_output = self.smpl(pred_rotmat, pred_betas)
            pred_vertices = pre_output.vertices
            pred_joints = pre_output.joints
            pred_keypoints_2d = orthographic_projection(pred_joints[:, 25:, :], pred_camera)[:, :, :2]

            loss_regr_pose, loss_regr_betas = self.smpl_losses(pred_rotmat, pred_betas,
                                                               gt_pose, gt_betas,
                                                               has_smpl)

            # pred_keypoints_3d, gt_keypoints2d_17, gt_keypoints_3d_17 = get_joints(pred_vertices,
            #                                                                       gt_keypoints_2d[:, 25:, :], gt_joints)
            # pred_keypoints_2d = orthographic_projection(pred_keypoints_3d, pred_camera)[:, :, :2]
            # Compute 3D keypoint loss
            loss_keypoints_3d_smpl = self.keypoint_3d_loss(pred_joints, gt_model_joints, has_smpl)
            loss_keypoints_3d = self.keypoint_3d_part_loss(pred_joints[:, 25:, :], gt_joints, has_pose_3d)
            loss_keypoints_2d = self.keypoint_loss(pred_keypoints_2d, gt_keypoints_2d[:, 25:, :], has_camera)
            # loss_regr_camera = self.position_loss(pred_camera, gt_camera, has_camera)

            # Per-vertex loss for the shape ？
            loss_shape = self.shape_loss(pred_vertices, gt_vertices, has_smpl)
            if self.options.type == 'all':
                loss = loss_keypoints_3d + loss_regr_pose + loss_regr_betas * 0.1 + loss_shape + loss_keypoints_2d
            elif self.options.type == '3d':
                loss = loss_regr_pose + loss_keypoints_3d
            else:
                loss = loss_keypoints_2d

            # Do backprop
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Pack output arguments for tensorboard logging
            output = {'pred_vertices': pred_vertices.detach(),
                      'opt_vertices': gt_vertices.detach(),
                      'pred_camera': pred_camera.detach(),
                      'opt_camera': self.init_cam.detach(),
                      'pred_keypoints_2d': pred_keypoints_2d.detach(),
                      'gt_keypoints_2d': gt_keypoints_2d[:, 25:, :].detach()}
            losses = {'loss': loss.detach().item(),
                      'loss_keypoints_3d': loss_keypoints_3d.detach().item(),
                      'loss_regr_pose': loss_regr_pose.detach().item(),
                      'loss_regr_betas': loss_regr_betas.detach().item(),
                      'loss_shape_3d': loss_shape.detach().item(),
                      'loss_keypoints_3d_smpl': loss_keypoints_3d_smpl.detach().item(),
                      'loss_keypoints_2d': loss_keypoints_2d.detach().item()}

            return output, losses
        if self.options.model_name == 'pymaf':
            self.model.train()
            # Get data from the batch
            images = input_batch['img']  # input image(batch_size, 3, 224, 224)
            imagesorg = input_batch['img_orig']
            gt_keypoints_2d = input_batch['keypoints']  # 2D keypoints
            gt_pose = input_batch['pose']  # SMPL pose parameters
            gt_betas = input_batch['beta']  # SMPL beta parameters
            gt_joints = input_batch['pose_3d']  # 3D pose
            has_smpl = input_batch['has_smpl'].bool()  # flag that indicates whether SMPL parameters are valid
            has_pose_3d = input_batch['has_pose_3d'].bool()  # flag that indicates whether 3D pose is valid
            has_camera = input_batch['has_camera'].bool()

            # # Get GT vertices and model joints
            gt_output = self.smpl(gt_pose, gt_betas)
            gt_vertices = gt_output.vertices
            gt_model_joints = gt_output.joints

            # Feed images in the network to predict camera and SMPL parameters
            pred_rotmat, pred_betas, pred_camera = self.model(images)

            if self.options.name == 'train_pose':
                pred_betas = self.init_shape
                pred_camera = self.init_cam

            pre_output = self.smpl(pred_rotmat, pred_betas)
            pred_vertices = pre_output.vertices
            pred_joints = pre_output.joints
            pred_keypoints_2d = orthographic_projection(pred_joints[:, 25:, :], pred_camera)[:, :, :2]

            loss_regr_pose, loss_regr_betas = self.smpl_losses(pred_rotmat, pred_betas,
                                                               gt_pose, gt_betas,
                                                               has_smpl)

            # pred_keypoints_3d, gt_keypoints2d_17, gt_keypoints_3d_17 = get_joints(pred_vertices,
            #                                                                       gt_keypoints_2d[:, 25:, :], gt_joints)
            # pred_keypoints_2d = orthographic_projection(pred_keypoints_3d, pred_camera)[:, :, :2]
            # Compute 3D keypoint loss
            loss_keypoints_3d_smpl = self.keypoint_3d_loss(pred_joints, gt_model_joints, has_smpl)
            loss_keypoints_3d = self.keypoint_3d_part_loss(pred_joints[:, 25:, :], gt_joints, has_pose_3d)
            loss_keypoints_2d = self.keypoint_loss(pred_keypoints_2d, gt_keypoints_2d[:, 25:, :], has_camera)
            # loss_regr_camera = self.position_loss(pred_camera, gt_camera, has_camera)

            # Per-vertex loss for the shape ？
            loss_shape = self.shape_loss(pred_vertices, gt_vertices, has_smpl)
            if self.options.type == 'all':
                loss = loss_keypoints_3d + loss_regr_pose
            else:
                loss = loss_keypoints_3d + loss_regr_pose

            loss *= 10
            #
            # Do backprop
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Pack output arguments for tensorboard logging
            output = {'pred_vertices': pred_vertices.detach(),
                      'opt_vertices': gt_vertices.detach(),
                      'pred_camera': pred_camera.detach(),
                      'opt_camera': self.init_cam.detach(),
                      'pred_keypoints_2d': pred_keypoints_2d.detach(),
                      'gt_keypoints_2d': gt_keypoints_2d[:, 25:, :].detach()}
            losses = {'loss': loss.detach().item(),
                      'loss_keypoints_3d': loss_keypoints_3d.detach().item(),
                      'loss_regr_pose': loss_regr_pose.detach().item(),
                      'loss_regr_betas': loss_regr_betas.detach().item(),
                      'loss_shape_3d': loss_shape.detach().item(),
                      'loss_keypoints_3d_smpl': loss_keypoints_3d_smpl.detach().item(),
                      'loss_keypoints_2d': loss_keypoints_2d.detach().item()}

            return output, losses

        if self.options.model_name == 'hmr':
            self.model.train()
            # Get data from the batch
            images = input_batch['img']  # input image(batch_size, 3, 224, 224)
            gt_keypoints_2d = input_batch['keypoints']  # 2D keypoints
            gt_pose = input_batch['pose']  # SMPL pose parameters
            gt_betas = input_batch['beta']  # SMPL beta parameters
            gt_camera = input_batch['camera']
            gt_joints = input_batch['pose_3d']  # 3D pose
            has_smpl = input_batch['has_smpl'].bool()  # flag that indicates whether SMPL parameters are valid
            has_pose_3d = input_batch['has_pose_3d'].bool()  # flag that indicates whether 3D pose is valid
            has_camera = input_batch['has_camera'].bool()

            # # Get GT vertices and model joints
            gt_output = self.smpl(gt_pose, gt_betas)
            gt_vertices = gt_output.vertices
            gt_model_joints = gt_output.joints

            # Feed images in the network to predict camera and SMPL parameters
            pred_rotmat, pred_betas, pred_camera = self.model(images)

            pre_output = self.smpl(pred_rotmat, pred_betas)
            pred_vertices = pre_output.vertices
            pred_joints = pre_output.joints
            pred_keypoints_2d = orthographic_projection(pred_joints[:, 25:, :], pred_camera)[:, :, :2]

            loss_regr_pose, loss_regr_betas = self.smpl_losses(pred_rotmat, pred_betas,
                                                               gt_pose, gt_betas,
                                                               has_smpl)

            # Compute 3D keypoint loss
            loss_keypoints_3d_smpl = self.keypoint_3d_loss(pred_joints, gt_model_joints, has_smpl)
            loss_keypoints_3d = self.keypoint_3d_part_loss(pred_joints[:, 25:, :], gt_joints, has_pose_3d)
            loss_keypoints_2d = self.keypoint_loss(pred_keypoints_2d, gt_keypoints_2d[:, 25:, :], has_camera)
            loss_regr_camera = self.criterion_regr(pred_camera, gt_camera)

            # Per-vertex loss for the shape ？
            loss_shape = self.shape_loss(pred_vertices, gt_vertices, has_smpl)

            loss = loss_keypoints_3d + loss_shape + loss_regr_pose + 0.1 * loss_regr_betas + loss_keypoints_2d

            loss *= 10
            #
            # Do backprop
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Pack output arguments for tensorboard logging
            output = {'pred_vertices': pred_vertices.detach(),
                      'opt_vertices': gt_vertices,
                      'pred_camera': pred_camera.detach(),
                      'opt_camera': gt_camera.detach(),
                      'pred_keypoints_2d': pred_keypoints_2d.detach(),
                      'gt_keypoints_2d': gt_keypoints_2d[:, 25:, :].detach()
                      }
            losses = {'loss': loss.detach().item(),
                      'loss_keypoints_3d': loss_keypoints_3d.detach().item(),
                      'loss_regr_pose': loss_regr_pose.detach().item(),
                      'loss_regr_betas': loss_regr_betas.detach().item(),
                      'loss_shape_3d': loss_shape.detach().item(),
                      'loss_cam': loss_regr_camera.detach().item(),
                      'loss_keypoints_3d_smpl': loss_keypoints_3d_smpl.detach().item(),
                      'loss_keypoints_2d': loss_keypoints_2d.detach().item()}

            return output, losses

        if self.options.model_name == 'spin':
            # Get data from the batch
            images = input_batch['img']  # input image
            gt_keypoints_2d = input_batch['keypoints']  # 2D keypoints
            gt_pose = input_batch['pose']  # SMPL pose parameters
            gt_betas = input_batch['beta']  # SMPL beta parameters
            gt_joints = input_batch['pose_3d']  # 3D pose
            has_smpl = input_batch['has_smpl'].bool()  # flag that indicates whether SMPL parameters are valid
            has_pose_3d = input_batch['has_pose_3d'].bool()  # flag that indicates whether 3D pose is valid
            # has_camera = input_batch['has_camera'].bool()
            has_camera = input_batch['has_keypoints'].bool()
            is_flipped = input_batch[
                'is_flipped']  # flag that indicates whether image was flipped during data augmentation
            rot_angle = input_batch['rot_angle']  # rotation angle used for data augmentation
            dataset_name = input_batch['dataset_name']  # name of the dataset the image comes from
            indices = input_batch['sample_index']  # index of example inside its dataset
            batch_size = images.shape[0]

            # Get GT vertices and model joints
            # Note that gt_model_joints is different from gt_joints as it comes from SMPL
            gt_out = self.smpl(gt_pose, gt_betas)
            gt_model_joints = gt_out.joints
            gt_vertices = gt_out.vertices

            # Get current best fits from the dictionary
            # try:
            #     opt_pose, opt_betas = self.fits_dict[(dataset_name, indices.cpu(), rot_angle.cpu(), is_flipped.cpu())]
            # except:
            opt_pose, opt_betas = gt_pose, gt_betas
            opt_pose = opt_pose.to(self.device)
            opt_betas = opt_betas.to(self.device)
            opt_output = self.smpl(opt_pose, opt_betas)
            opt_vertices = opt_output.vertices
            opt_joints = opt_output.joints

            # De-normalize 2D keypoints from [-1,1] to pixel space
            gt_keypoints_2d_orig = gt_keypoints_2d.clone()
            gt_keypoints_2d_orig[:, :, :-1] = 0.5 * self.options.img_res * (gt_keypoints_2d_orig[:, :, :-1] + 1)

            # Estimate camera translation given the model joints and 2D keypoints
            # by minimizing a weighted least squares loss
            gt_camera = estimate_translation(gt_model_joints, gt_keypoints_2d_orig, focal_length=self.focal_length,
                                             img_size=self.options.img_res)

            opt_cam = estimate_translation(opt_joints, gt_keypoints_2d_orig, focal_length=self.focal_length,
                                           img_size=self.options.img_res)

            opt_cam_t = torch.stack([opt_cam[:, 1],
                                     opt_cam[:, 2],
                                     2 * self.focal_length / (self.options.img_res * opt_cam[:, 0] + 1e-9)],
                                    dim=-1)
            gt_cam_t = torch.stack([gt_camera[:, 1],
                                    gt_camera[:, 2],
                                    2 * self.focal_length / (self.options.img_res * gt_camera[:, 0] + 1e-9)],
                                   dim=-1)

            opt_joint_loss = self.smplify.get_fitting_loss(opt_pose, opt_betas, opt_cam_t,
                                                           0.5 * self.options.img_res * torch.ones(batch_size, 2,
                                                                                                   device=self.device),
                                                           gt_keypoints_2d_orig).mean(dim=-1)

            # Feed images in the network to predict camera and SMPL parameters
            pred_rotmat, pred_betas, pred_camera = self.model(images)

            pred_output = self.smpl(pred_rotmat, pred_betas)
            pred_vertices = pred_output.vertices
            pred_joints = pred_output.joints

            # Convert Weak Perspective Camera [s, tx, ty] to camera translation [tx, ty, tz] in 3D given the bounding box size
            # This camera translation can be used in a full perspective projection
            pred_cam_t = torch.stack([pred_camera[:, 1],
                                      pred_camera[:, 2],
                                      2 * self.focal_length / (self.options.img_res * pred_camera[:, 0] + 1e-9)],
                                     dim=-1)

            camera_center = torch.zeros(batch_size, 2, device=self.device)
            pred_keypoints_2d = perspective_projection(pred_joints,
                                                       rotation=torch.eye(3, device=self.device).unsqueeze(0).expand(
                                                           batch_size, -1, -1),
                                                       translation=pred_cam_t,
                                                       focal_length=self.focal_length,
                                                       camera_center=camera_center)
            # Normalize keypoints to [-1,1]
            pred_keypoints_2d = pred_keypoints_2d / (self.options.img_res / 2.)

            if self.options.run_smplify:

                # Convert predicted rotation matrices to axis-angle
                pred_rotmat_hom = torch.cat(
                    [pred_rotmat.detach().view(-1, 3, 3).detach(), torch.tensor([0, 0, 1], dtype=torch.float32,
                                                                                device=self.device).view(1, 3,
                                                                                                         1).expand(
                        batch_size * 24, -1, -1)], dim=-1)
                pred_pose = rotation_matrix_to_angle_axis(pred_rotmat_hom).contiguous().view(batch_size, -1)
                # tgm.rotation_matrix_to_angle_axis returns NaN for 0 rotation, so manually hack it
                pred_pose[torch.isnan(pred_pose)] = 0.0

                # Run SMPLify optimization starting from the network prediction
                new_opt_vertices, new_opt_joints, \
                    new_opt_pose, new_opt_betas, \
                    new_opt_cam_t, new_opt_joint_loss = self.smplify(
                    pred_pose.detach(), pred_betas.detach(),
                    pred_cam_t.detach(),
                    0.5 * self.options.img_res * torch.ones(batch_size, 2, device=self.device),
                    gt_keypoints_2d_orig)
                new_opt_joint_loss = new_opt_joint_loss.mean(dim=-1)

                # Will update the dictionary for the examples where the new loss is less than the current one
                update = (new_opt_joint_loss < opt_joint_loss)

                opt_joint_loss[update] = new_opt_joint_loss[update]
                opt_vertices[update, :] = new_opt_vertices[update, :]
                opt_joints[update, :] = new_opt_joints[update, :]
                opt_pose[update, :] = new_opt_pose[update, :]
                opt_betas[update, :] = new_opt_betas[update, :]
                opt_cam_t[update, :] = new_opt_cam_t[update, :]

                self.fits_dict[(dataset_name, indices.cpu(), rot_angle.cpu(), is_flipped.cpu(), update.cpu())] = (
                    opt_pose.cpu(), opt_betas.cpu())
                # Replace extreme betas with zero betas
                opt_betas[(opt_betas.abs() > 3).any(dim=-1)] = 0.

                # Replace the optimized parameters with the ground truth parameters, if available
                opt_vertices[has_smpl, :, :] = gt_vertices[has_smpl, :, :]
                opt_cam_t[has_smpl, :] = gt_cam_t[has_smpl, :]
                opt_joints[has_smpl, :, :] = gt_model_joints[has_smpl, :, :]
                opt_pose[has_smpl, :] = gt_pose[has_smpl, :]
                opt_betas[has_smpl, :] = gt_betas[has_smpl, :]

                # Assert whether a fit is valid by comparing the joint loss with the threshold
                valid_fit = (opt_joint_loss < self.options.smplify_threshold).to(self.device)
                # Add the examples with GT parameters to the list of valid fits
                valid_fit = valid_fit | has_smpl.bool()

                opt_keypoints_2d = perspective_projection(opt_joints,
                                                          rotation=torch.eye(3, device=self.device).unsqueeze(0).expand(
                                                              batch_size, -1, -1),
                                                          translation=opt_cam_t,
                                                          focal_length=self.focal_length,
                                                          camera_center=camera_center)

                opt_keypoints_2d = opt_keypoints_2d / (self.options.img_res / 2.)

            else:
                update = torch.zeros(batch_size, device=self.device).byte()
                valid_fit = has_smpl

            # Compute loss on SMPL parameters
            loss_regr_pose, loss_regr_betas = self.smpl_losses(pred_rotmat, pred_betas, gt_pose, gt_betas, valid_fit)

            # Compute 2D reprojection loss for the keypoints
            loss_keypoints = self.keypoint_loss(pred_keypoints_2d[:, 25:, :], gt_keypoints_2d[:, 25:, :], has_camera)

            # Compute 3D keypoint loss
            loss_keypoints_3d = self.keypoint_3d_part_loss(pred_joints[:, 25:, :], gt_joints, has_pose_3d)

            # Per-vertex loss for the shape
            loss_shape = self.shape_loss(pred_vertices, gt_vertices, valid_fit)

            # Compute total loss
            # The last component is a loss that forces the network to predict positive depth values
            loss = self.options.shape_loss_weight * loss_shape + \
                   self.options.keypoint_loss_weight * loss_keypoints_3d + \
                   self.options.pose_loss_weight * loss_regr_pose + self.options.beta_loss_weight * loss_regr_betas + \
                   ((torch.exp(-pred_camera[:, 0] * 10)) ** 2).mean() + \
                   self.options.keypoint_loss_weight * loss_keypoints

            loss *= 60

            # Do backprop
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            # Pack output arguments for tensorboard logging
            output = {'pred_vertices': pred_vertices.detach(),
                      'opt_vertices': opt_vertices,
                      'pred_camera': pred_camera.detach(),
                      'opt_camera': opt_cam.detach(),
                      'pred_keypoints_2d': pred_keypoints_2d.detach(),
                      'gt_keypoints_2d': gt_keypoints_2d[:, 25:, :].detach()
                      }
            losses = {'loss': loss.detach().item(),
                      'loss_keypoints_3d': loss_keypoints_3d.detach().item(),
                      'loss_regr_pose': loss_regr_pose.detach().item(),
                      'loss_regr_betas': loss_regr_betas.detach().item(),
                      'loss_shape_3d': loss_shape.detach().item(),
                      'loss_keypoints_2d': loss_keypoints.detach().item()}

            return output, losses

        if self.options.model_name == 'pose_vit':
            self.model.train()
            # Get data from the batch
            images = input_batch['img']  # input image(batch_size, 3, 224, 224)
            gt_keypoints_2d = input_batch['keypoints']  # 2D keypoints
            gt_pose = input_batch['pose']  # SMPL pose parameters
            gt_betas = input_batch['beta']  # SMPL beta parameters
            gt_joints = input_batch['pose_3d']  # 3D pose
            has_smpl = input_batch['has_smpl'].byte()  # flag that indicates whether SMPL parameters are valid
            has_pose_3d = input_batch['has_pose_3d'].byte()  # flag that indicates whether 3D pose is valid
            gt_camera = input_batch['camera']

            # # Get GT vertices and model joints
            gt_output = self.smpl(gt_pose, gt_betas)
            gt_vertices = gt_output.vertices
            gt_model_joints = gt_output.joints

            # # De-normalize 2D keypoints from [-1,1] to pixel space
            # Feed images in the network to predict camera and SMPL parameters
            pred_rotmat, pred_betas, pred_camera = self.model(images)

            pre_output = self.smpl(pred_rotmat, pred_betas)
            pred_vertices = pre_output.vertices
            pred_joints = pre_output.joints
            pred_keypoints_2d = orthographic_projection(pred_joints[:, 25:, :], pred_camera)[:, :, :2]

            loss_regr_pose, loss_regr_betas = self.smpl_losses(pred_rotmat, pred_betas,
                                                               gt_pose, gt_betas,
                                                               has_smpl)

            # Compute 3D keypoint loss
            loss_keypoints_3d_smpl = self.keypoint_3d_loss(pred_joints, gt_model_joints, has_smpl)
            loss_keypoints_3d = self.keypoint_3d_part_loss(pred_joints[:, 25:, :], gt_joints, has_pose_3d)
            loss_keypoints_2d = self.keypoint_loss(pred_keypoints_2d, gt_keypoints_2d[:, 25:, :])
            loss_regr_camera = self.criterion_regr(pred_camera, gt_camera)

            # Per-vertex loss for the shape ？
            loss_shape = self.shape_loss(pred_vertices, gt_vertices, has_smpl)

            loss = loss_shape + loss_keypoints_3d + \
                   loss_keypoints_2d + loss_regr_pose + loss_regr_betas

            loss *= 10
            #
            # Do backprop
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            # self.scheduler.step(loss)

            # Pack output arguments for tensorboard logging
            output = {'pred_vertices': pred_vertices.detach(),
                      'opt_vertices': gt_vertices.detach(),
                      'pred_camera': pred_camera.detach(),
                      'opt_camera': gt_camera.detach(),
                      'pred_keypoints_2d': pred_keypoints_2d.detach(),
                      'gt_keypoints_2d': gt_keypoints_2d[:, 25:, :].detach()}
            losses = {'loss': loss.detach().item(),
                      'loss_keypoints_3d': loss_keypoints_3d.detach().item(),
                      'loss_regr_pose': loss_regr_pose.detach().item(),
                      'loss_regr_betas': loss_regr_betas.detach().item(),
                      'loss_shape_3d': loss_shape.detach().item(),
                      'loss_cam': loss_regr_camera.detach().item(),
                      'loss_keypoints_3d_smpl': loss_keypoints_3d_smpl.detach().item(),
                      'loss_keypoints_2d': loss_keypoints_2d.detach().item()}

            return output, losses

        if self.options.model_name == 'maed':
            self.model.train()
            images = input_batch['img']  # input image(batch_size, 3, 224, 224)
            gt_pose = input_batch['pose']  # SMPL pose parameters
            gt_betas = input_batch['beta']  # SMPL beta parameters
            has_smpl_pose = input_batch['has_smpl_pose'].bool()
            has_smpl_shape = input_batch['has_smpl_shape'].bool()
            gt_joints = input_batch['pose_3d']  # 3D pose
            has_smpl = input_batch['has_smpl'].bool()  # flag that indicates whether SMPL parameters are valid
            has_pose_3d = input_batch['has_pose_3d'].bool()  # flag that indicates whether 3D pose is valid
            gt_keypoints_2d = input_batch['keypoints']  # 2D keypoints
            has_keypoints = input_batch['has_keypoints'].bool()
            camera = input_batch['camera']

            # # Get GT vertices and model joints
            gt_output = self.smpl(gt_pose, gt_betas)
            gt_vertices = gt_output.vertices
            gt_model_joints = gt_output.joints

            # Feed images in the network to predict camera and SMPL parameters
            output = self.model(images)
            pred_rotmat = output['rotmat'].squeeze(1)
            pred_betas = output['theta'].squeeze(1)[:, 75:85]
            pred_camera = output['theta'].squeeze(1)[:, :3]

            pre_output = self.smpl(pred_rotmat, pred_betas)
            pred_vertices = pre_output.vertices
            pred_joints = pre_output.joints

            pred_keypoints_2d = orthographic_projection(pred_joints[:, 25:, :], pred_camera)[:, :, :2]

            loss_regr_pose, loss_regr_betas = self.smpl_losses(pred_rotmat, pred_betas,
                                                               gt_pose, gt_betas,
                                                               has_smpl_pose, has_smpl_shape)

            # Compute 3D keypoint loss
            loss_keypoints_3d_smpl = self.keypoint_3d_loss(pred_joints, gt_model_joints, has_smpl_pose & has_smpl_shape)
            loss_keypoints_3d = self.keypoint_3d_part_loss(pred_joints[:, 25:, :], gt_joints, has_pose_3d)
            loss_keypoints_2d = self.keypoint_loss(pred_keypoints_2d, gt_keypoints_2d[:, 25:, :], has_keypoints)

            # Per-vertex loss for the shape ？
            loss_shape = self.shape_loss(pred_vertices, gt_vertices, has_smpl_shape & has_smpl_pose)
            if self.options.type == 'all':
                loss = loss_keypoints_3d + loss_keypoints_3d_smpl + loss_regr_pose + loss_regr_betas * 0.01 + loss_shape + loss_keypoints_2d
            elif self.options.type == '3d':
                loss = loss_regr_pose

            # Do backprop
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Pack output arguments for tensorboard logging
            output = {'pred_vertices': pred_vertices.detach(),
                      'opt_vertices': gt_vertices.detach(),
                      'pred_camera': camera.detach(),
                      'opt_camera': camera.detach()}
            losses = {'loss': loss.detach().item(),
                      'loss_keypoints_2d': loss_keypoints_2d.item(),
                      'loss_keypoints_3d': loss_keypoints_3d.detach().item(),
                      'loss_regr_pose': loss_regr_pose.detach().item(),
                      'loss_regr_betas': loss_regr_betas.detach().item(),
                      'loss_shape_3d': loss_shape.detach().item(),
                      'loss_keypoints_3d_smpl': loss_keypoints_3d_smpl.detach().item()}

            return output, losses
        if self.options.model_name == 'pifm':
            self.model.train()
            images = input_batch['img']  # input image(batch_size, 3, 224, 224)
            gt_pose = input_batch['pose']  # SMPL pose parameters
            gt_betas = input_batch['beta']  # SMPL beta parameters
            has_smpl_pose = input_batch['has_smpl_pose'].bool()
            has_smpl_shape = input_batch['has_smpl_shape'].bool()
            gt_joints = input_batch['pose_3d']  # 3D pose
            has_pose_3d = input_batch['has_pose_3d'].bool()  # flag that indicates whether 3D pose is valid
            gt_keypoints_2d = input_batch['keypoints']  # 2D keypoints
            has_keypoints = input_batch['has_keypoints'].bool()
            points = input_batch['point']  # input image(batch_size, 512, 2)

            # # Get GT vertices and model joints
            gt_output = self.smpl(gt_pose, gt_betas)
            gt_vertices = gt_output.vertices
            gt_model_joints = gt_output.joints

            # Feed images in the network to predict camera and SMPL parameters
            pred_rotmat, pred_betas, pred_camera = self.model(images, points)

            pre_output = self.smpl(pred_rotmat, pred_betas)
            pred_vertices = pre_output.vertices
            pred_joints = pre_output.joints

            pred_keypoints_2d = orthographic_projection(pred_joints[:, 25:, :], pred_camera)[:, :, :2]

            loss_regr_pose, loss_regr_betas = self.smpl_losses(pred_rotmat, pred_betas,
                                                               gt_pose, gt_betas,
                                                               has_smpl_pose, has_smpl_shape)

            # Compute 3D keypoint loss
            loss_keypoints_3d_smpl = self.keypoint_3d_loss(pred_joints, gt_model_joints, has_smpl_pose & has_smpl_shape)
            loss_keypoints_3d = self.keypoint_3d_part_loss(pred_joints[:, 25:, :], gt_joints, has_pose_3d)
            loss_keypoints_2d = self.keypoint_loss(pred_keypoints_2d, gt_keypoints_2d[:, 25:, :], has_keypoints)

            # Per-vertex loss for the shape ？
            loss_shape = self.shape_loss(pred_vertices, gt_vertices, has_smpl_shape & has_smpl_pose)
            if self.options.type == 'all':
                loss = loss_keypoints_3d + loss_keypoints_3d_smpl + loss_regr_pose + loss_regr_betas * 0.01 + loss_shape + loss_keypoints_2d
            elif self.options.type == '3d':
                loss = loss_regr_pose

            # Do backprop
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Pack output arguments for tensorboard logging
            output = {'pred_vertices': pred_vertices.detach(),
                      'opt_vertices': gt_vertices.detach(),
                      'pred_keypoints_2d': pred_keypoints_2d.detach(),
                      'gt_keypoints_2d': gt_keypoints_2d[:, 25:, :].detach(),
                      'pred_camera': pred_camera.detach(),
                      'opt_camera': pred_camera.detach()}
            losses = {'loss': loss.detach().item(),
                      'loss_keypoints_2d': loss_keypoints_2d.item(),
                      'loss_keypoints_3d': loss_keypoints_3d.detach().item(),
                      'loss_regr_pose': loss_regr_pose.detach().item(),
                      'loss_regr_betas': loss_regr_betas.detach().item(),
                      'loss_shape_3d': loss_shape.detach().item(),
                      'loss_keypoints_3d_smpl': loss_keypoints_3d_smpl.detach().item()}

            return output, losses

    def train_summaries(self, input_batch, output, losses):
        images = input_batch['img']
        images = images * torch.tensor([0.229, 0.224, 0.225], device=images.device).reshape(1, 3, 1, 1)
        images = images + torch.tensor([0.485, 0.456, 0.406], device=images.device).reshape(1, 3, 1, 1)

        batch_size = images.shape[0]

        pred_vertices = output['pred_vertices']
        gt_vertices = output['opt_vertices']
        pred_camera = output['pred_camera']
        gt_camera = output['opt_camera']
        try:
            pred_keypoints_2d = output['pred_keypoints_2d']
            gt_keypoints_2d = output['gt_keypoints_2d']
        except:
            pred_keypoints_2d = None
            gt_keypoints_2d = None
        images_pred = self.renderer(pred_vertices, pred_camera, True)
        images_opt = self.renderer(gt_vertices, gt_camera, True)

        pre_img = images.clone()
        opt_img = images.clone()
        pre_img[:, 0, :, :] = images_pred[:]
        pre_img[:, 1, :, :] = images_pred[:]
        pre_img[:, 2, :, :] = images_pred[:]
        opt_img[:, 0, :, :] = images_opt[:]
        opt_img[:, 1, :, :] = images_opt[:]
        opt_img[:, 2, :, :] = images_opt[:]

        if pred_keypoints_2d is not None:
            rend_imgs = []
            rend_imgs_gt = []
            for i in range(min(batch_size, 4)):
                img = input_batch['img_orig'][i].cpu().numpy().transpose(1, 2, 0)
                # Get LSP keypoints from the full list of keypoints
                # pred_keypoints_2d  = orthographic_projection(pred_keypoints_3d)
                gt_keypoints_2d_ = gt_keypoints_2d.cpu().numpy()[i, self.to_lsp]
                pred_keypoints_2d_ = pred_keypoints_2d.cpu().numpy()[i, self.to_lsp]
                # Get GraphCNN and SMPL vertices for the particular example
                vertice = pred_vertices[i].cpu().numpy()
                gt_vertice = gt_vertices[i].cpu().numpy()
                cam = pred_camera[i].cpu().numpy()
                gt_cam = gt_camera[i].cpu().numpy()
                # Visualize reconstruction and detected pose
                rend_img = visualize_reconstruction(img, self.options.img_res, gt_keypoints_2d_, vertice,
                                                    pred_keypoints_2d_, cam, self.renderer_s)
                rend_img_gt = visualize_reconstruction(img, self.options.img_res, gt_keypoints_2d_, gt_vertice,
                                                       gt_keypoints_2d_[:, :-1], gt_cam, self.renderer_s)
                rend_img = rend_img.transpose(2, 0, 1)
                rend_img_gt = rend_img_gt.transpose(2, 0, 1)
                rend_imgs.append(rend_img)
                rend_imgs_gt.append(rend_img_gt)
            rend_imgs = torch.from_numpy(np.array(rend_imgs))
            rend_imgs_gt = torch.from_numpy(np.array(rend_imgs_gt))
            self.summary_writer.add_image('pred_joints', rend_imgs, self.step_count, dataformats='NCHW')
            self.summary_writer.add_image('images', images, self.step_count, dataformats='NCHW')
            self.summary_writer.add_image('opt_joints', rend_imgs_gt, self.step_count, dataformats='NCHW')
        self.summary_writer.add_image('pred_img', pre_img + images, self.step_count, dataformats='NCHW')
        self.summary_writer.add_image('opt_img', opt_img + images, self.step_count, dataformats='NCHW')
        for loss_name, val in losses.items():
            self.summary_writer.add_scalar(loss_name, val, self.step_count)
