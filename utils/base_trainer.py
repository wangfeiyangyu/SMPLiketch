from __future__ import division

import gc

import numpy as np
import sys
import time

import torch
from tqdm import tqdm

tqdm.monitor_interval = 0
from torch.utils.tensorboard import SummaryWriter

from utils import CheckpointDataLoader, CheckpointSaver

import sys, os

sys.path.append(os.path.join(__file__.replace(os.path.basename(__file__), ''), '..', '..', '..', '..'))
class BaseTrainer(object):
    """Base class for Trainer objects.
    Takes care of checkpointing/logging/resuming training.
    """

    def __init__(self, options):
        self.options = options
        self.endtime = time.time() + self.options.time_to_run
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # override this function to define your model, optimizers etc.
        self.init_fn()
        self.saver = CheckpointSaver(save_dir=options.checkpoint_dir)
        self.summary_writer = SummaryWriter(self.options.summary_dir)

        self.checkpoint = None
        if self.options.resume and self.saver.exists_checkpoint():
            self.checkpoint = self.saver.load_checkpoint(self.models_dict, self.optimizers_dict,
                                                         checkpoint_file=self.options.checkpoint)

        if self.checkpoint is None:
            self.epoch_count = 0
            self.step_count = 0
        else:
            self.epoch_count = self.checkpoint['epoch']
            self.step_count = self.checkpoint['total_step_count']
        if self.options.model_name == 'cmr':
            from models.cmr.eval_cmr import Eval
        if self.options.model_name == 'sketch_body_net' or self.options.model_name == 'sketch_body_net_2scale' or self.options.model_name == 'sketch_body_net_org' or self.options.model_name == 'hpr' or self.options.model_name == 'hpr_no_attention' or self.options.model_name == 'hpr_single' or self.options.model_name == 'hpr_single' or self.options.model_name == 'hpr_pointnet' or self.options.model_name == 'sketch_body_net_V2':
            from eval import Eval
        if self.options.model_name == 'sketch_body_net_pose_shape':
            from eval_random import Eval
        if self.options.model_name == 'smpler':
            from models.smpler.eval_smpler import Eval
        if self.options.model_name == 'hmr':
            from models.hmr.eval_hmr import Eval
        if self.options.model_name == 'spin':
            from models.spin.spin_eval import Eval
        if self.options.model_name == 'maed':
            from models.maed.maed_eval import Eval
        if self.options.model_name == 'hybrik':
            from models.hybrik.hybrik_eval import Eval
        if self.options.model_name == 'pifm':
            from models.pifm.eval import Eval
        if self.options.model_name == 'tokenhmr':
            from token_eval import Eval
        self.eval = Eval(options)


    def load_pretrained(self, checkpoint_file=None):
        """Load a pretrained checkpoint.
        This is different from resuming training using --resume.
        """
        if checkpoint_file is not None:
            checkpoint = torch.load(checkpoint_file)
            for model in self.models_dict:
                if model in checkpoint:
                    model_state = self.models_dict[model].state_dict()
                    pretrained_state = checkpoint[model]
                    matched_state = {
                        k: v for k, v in pretrained_state.items()
                        if k in model_state and v.shape == model_state[k].shape
                    }
                    model_state.update(matched_state)
                    self.models_dict[model].load_state_dict(model_state)
                    skipped = len(pretrained_state) - len(matched_state)
                    print('Checkpoint loaded: {} tensors matched, {} tensors skipped'.format(
                        len(matched_state), skipped))

    def train(self):
        """Training process."""
        # Run training for num_epochs epochs
        best_loss = np.float('inf')
        loss = 0
        for epoch in tqdm(range(self.epoch_count, self.options.num_epochs), total=self.options.num_epochs,
                          initial=self.epoch_count):
            train_data_loader = CheckpointDataLoader(self.train_ds, checkpoint=self.checkpoint,
                                                     batch_size=self.options.batch_size,
                                                     num_workers=self.options.num_workers,
                                                     pin_memory=self.options.pin_memory,
                                                     shuffle=self.options.shuffle_train)

            # Iterate over all batches in an epoch
            # 循环迭代 DataLoader（DataLoader 开始“按 index 去取样本”）94-97行
            for step, batch in enumerate(tqdm(train_data_loader, desc='Epoch ' + str(epoch),
                                              initial=train_data_loader.checkpoint_batch_idx,
                                              total=len(self.train_ds) // self.options.batch_size),
                                         train_data_loader.checkpoint_batch_idx):
                # train_data_loader.checkpoint_batch_idx):
                if time.time() < self.endtime:
                    # 把batch中的tensor移动到GPU上
                    batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                    # Trainer.train_step()函数按照不同model_name分支调用不同模型
                    out = self.train_step(batch, step)
                    loss += out[1]['loss']
                    self.step_count += 1

                    # Tensorboard logging every summary_steps steps
                    if self.step_count % self.options.summary_steps == 0:
                        print()
                 
                    #     self.train_summaries(batch, *out)
                    # Save checkpoint every checkpoint_steps steps 定期存CKPT
                    if self.step_count % self.options.checkpoint_steps == 0:
                        self.saver.save_checkpoint(self.models_dict, self.optimizers_dict, epoch, step + 1,
                                                   self.options.batch_size, train_data_loader.sampler.dataset_perm,
                                                   self.step_count,
                                                   loss / (len(self.train_ds) / self.options.batch_size),self.options.seed)
                        tqdm.write('Checkpoint saved')

                    # Run validation every test_steps steps
                    if self.step_count % self.options.test_steps == 0:
                        self.test()
                else:
                    tqdm.write('Timeout reached')
                    self.finalize()
                    self.saver.save_checkpoint(self.models_dict, self.optimizers_dict, epoch, step,
                                               self.options.batch_size, train_data_loader.sampler.dataset_perm,
                                               self.step_count, loss / (len(self.train_ds) / self.options.batch_size))
                    tqdm.write('Checkpoint saved')
                    sys.exit(0)
            del train_data_loader
            gc.collect()

            # load a checkpoint only on startup, for the next epochs
            # just iterate over the dataset as usual
            self.checkpoint = None
            # save checkpoint after each epoch
            # if (epoch + 1) % 10 == 0:
            #     # if (epoch + 1) % 10 == 0 or loss < best_loss:
            #     best_loss = loss
            #     # self.saver.save_checkpoint(self.models_dict, self.optimizers_dict, epoch+1, 0, self.step_count)
            #     self.saver.save_checkpoint(self.models_dict, self.optimizers_dict, epoch + 1, 0,
            #                                self.options.batch_size, None, self.step_count, loss / ((self.train_ds) / self.batch_size))
            
            # Save checkpoint every sava_step epochs 每隔sava_step个epoch存一次并eval
            if (epoch+1) % self.options.sava_step == 0:
                checkpoint_filename = self.saver.save_checkpoint(self.models_dict, self.optimizers_dict, epoch + 1, 0,
                                                                 self.options.batch_size, None, self.step_count,
                                                                 loss / (len(self.train_ds) / self.options.batch_size),self.options.seed)
                self.eval.eval_look(checkpoint_filename)
            loss = 0
        return

    # The following methods (with the possible exception of test) have to be implemented in the derived classes
    def init_fn(self):
        raise NotImplementedError('You need to provide an _init_fn method')

    def train_step(self, input_batch, step):
        raise NotImplementedError('You need to provide a _train_step method')

    def train_summaries(self, input_batch):
        raise NotImplementedError('You need to provide a _train_summaries method')

    def test(self):
        pass
