import os
import json
import argparse
import numpy as np
from collections import namedtuple

class TrainOptions():

    def __init__(self):
        self.parser = argparse.ArgumentParser()

        req = self.parser.add_argument_group('Required')
        req.add_argument('--name', required=False, default='debug_sketch', help='Name of the experiment')

        gen = self.parser.add_argument_group('General')
        gen.add_argument('--time_to_run', type=int, default=np.inf, help='Total time to run in seconds. Used for training in environments with timing constraints')
        gen.add_argument('--resume', dest='resume', default=False, action='store_true', help='Resume from checkpoint (Use latest checkpoint by default')
        gen.add_argument('--num_workers', type=int, default=8, help='Number of processes used for data loading')
        pin = gen.add_mutually_exclusive_group()
        pin.add_argument('--pin_memory', dest='pin_memory', action='store_true')
        pin.add_argument('--no_pin_memory', dest='pin_memory', action='store_false')
        gen.set_defaults(pin_memory=False)

        io = self.parser.add_argument_group('io')
        io.add_argument('--log_dir', default='logs/debug', help='Directory to store logs')
        io.add_argument('--checkpoint', default=None, help='Path to checkpoint')
        io.add_argument('--from_json', default=None, help='Load options from json file instead of the command line')
        io.add_argument('--pretrained_checkpoint', default=None, help='Load a pretrained checkpoint at the beginning training')
        io.add_argument('--model_file', default='sketch_body_net_org copy.py',
                        help='Python file used when --model_name sketch_body_net_org')
        io.add_argument('--pose_checkpoint_file',
                        default=None,
                        help='Load a pretrained Graph CNN when starting training')

        train = self.parser.add_argument_group('Training Options')
        train.add_argument('--num_epochs', type=int, default=100, help='Total number of training epochs')
        train.add_argument("--lr", type=float, default=4e-5, help="Learning rate")
        train.add_argument('--batch_size', type=int, default=16, help='Batch size')
        train.add_argument('--summary_steps', type=int, default=500, help='Summary saving frequency')
        train.add_argument('--test_steps', type=int, default=1000, help='Testing frequency during training')
        train.add_argument('--checkpoint_steps', type=int, default=10000, help='Checkpoint saving frequency')
        train.add_argument('--img_res', type=int, default=224, help='Rescale bounding boxes to size [img_res, img_res] before feeding them in the network') 
        train.add_argument('--rot_factor', type=float, default=0, help='Random rotation in the range [-rot_factor, rot_factor]') #30
        train.add_argument('--noise_factor', type=float, default=0.4, help='Randomly multiply pixel values with factor in the range [1-noise_factor, 1+noise_factor]')
        train.add_argument('--scale_factor', type=float, default=0.25, help='Rescale bounding boxes by a factor of [1-scale_factor,1+scale_factor]') 
        train.add_argument('--ignore_3d', default=False, action='store_true', help='Ignore GT 3D data (for unpaired experiments') 
        train.add_argument('--shape_loss_weight', default=0, type=float, help='Weight of per-vertex loss')
        train.add_argument('--keypoint_loss_weight', default=5., type=float, help='Weight of 2D and 3D keypoint loss')
        train.add_argument('--pose_loss_weight', default=5., type=float, help='Weight of SMPL pose loss')
        train.add_argument('--beta_loss_weight', default=0.01, type=float, help='Weight of SMPL betas loss')
        train.add_argument('--cam_loss_weight', default=0.01, type=float, help='Weight of SMPL betas loss')
        train.add_argument('--openpose_train_weight', default=0., help='Weight for OpenPose keypoints during training')
        train.add_argument('--gt_train_weight', default=1., help='Weight for GT keypoints during training')
        train.add_argument('--run_smplify', default=False, action='store_true', help='Run SMPLify during training')
        train.add_argument('--smplify_threshold', type=float, default=100., help='Threshold for ignoring SMPLify fits during training') 
        train.add_argument('--num_smplify_iters', default=100, type=int, help='Number of SMPLify iterations')
        train.add_argument("--model_name", type=str, default='spin',
                           choices=['pifm','smpler','hybrik', 'spin', 'hmr', 'cmr', 'hpr', 'maed', 'tokenhmr', 'hpr_single', 'sketch_body_net', 'sketch_body_net_2scale', 'sketch_body_net_org', 'hpr_no_attention', 'sketch_body_net_pose_shape', 'sketch_body_net_V2'], help="model name")
        train.add_argument('--dataset_class', default='synthetic', type=str, choices=['synthetic', 'freehand'], help='type of dataset')
        train.add_argument('--type', default='all', type=str, choices=['3d', '2d', 'all'],
                           help='type of train')
        train.add_argument('--encoder', default='resnet50', type=str,
                           help='type of train')
        train.add_argument('--train_type', default='step', type=str, choices=['mixed', 'step'],
                           help='type of train')
        train.add_argument('--dataset_ratio', default=[0.3, 0.4, 0.3,0,0], type=list,
                           help='proportion of dataset')
        train.add_argument('--shape_dataset', default=['random-mpi', 'random-mpii', 'mpi-inf-3dhp', 'sketch-mpi-inf-3dhp', 'up-3d'], type=list,
                           help='where dataset has shape of smpl')
        train.add_argument('--valid_datasets', default=['mpi-inf-3dhp', 'sketch-mpi-inf-3dhp'], type=list,
                           help='where dataset has shape of smpl')
        train.add_argument('--use_2d_point', default=False, help='use 2d point feature during training')
        train.add_argument('--only_use_2d_point', default=False, help='only use 2d point feature during training')
        train.add_argument('--point_num', default=[128, 256, 512, 1024], type=int,
                           help='2d point num')
        train.add_argument('--sava_step', default=10, type=int,
                           help='save step')
        train.add_argument('--seed', default=3407, type=int,
                           help='Random seed for reproducible multi-seed training')


        shuffle_train = train.add_mutually_exclusive_group()
        shuffle_train.add_argument('--shuffle_train', dest='shuffle_train', action='store_true', help='Shuffle training data')
        shuffle_train.add_argument('--no_shuffle_train', dest='shuffle_train', action='store_false', help='Don\'t shuffle training data')
        shuffle_train.set_defaults(shuffle_train=True)
        return 

    def parse_args(self):
        """Parse input arguments."""
        self.args = self.parser.parse_args()
        # If config file is passed, override all arguments with the values from the config file
        if self.args.from_json is not None:
            path_to_json = os.path.abspath(self.args.from_json)
            with open(path_to_json, "r") as f:
                json_args = json.load(f)
                # Keep saved experiment configs portable across machines.  The
                # config file itself lives in the experiment log directory.
                log_dir = os.path.dirname(path_to_json)
                json_args['log_dir'] = log_dir
                json_args['summary_dir'] = os.path.join(log_dir, 'tensorboard')
                json_args['checkpoint_dir'] = os.path.join(log_dir, 'checkpoints')
                json_args = namedtuple("json_args", json_args.keys())(**json_args)
                return json_args
        else:
            self.args.log_dir = os.path.join(os.path.abspath(self.args.log_dir), self.args.name)
            self.args.summary_dir = os.path.join(self.args.log_dir, 'tensorboard')
            if not os.path.exists(self.args.log_dir):
                os.makedirs(self.args.log_dir)
            self.args.checkpoint_dir = os.path.join(self.args.log_dir, 'checkpoints')
            if not os.path.exists(self.args.checkpoint_dir):
                os.makedirs(self.args.checkpoint_dir)
            self.save_dump()
            return self.args

    def save_dump(self):
        """Store all argument values to a json file.
        The default location is logs/expname/config.json.
        """
        if not os.path.exists(self.args.log_dir):
            os.makedirs(self.args.log_dir)
        with open(os.path.join(self.args.log_dir, "config.json"), "w") as f:
            json.dump(vars(self.args), f, indent=4)
        return
