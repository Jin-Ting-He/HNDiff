import torch
import random
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import sys
import tqdm
import cv2
import os
import argparse
import logging
import numpy as np
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)
from dataloader import DehazeLoader, DehazeLoaderITS
from FocalNet.model.HazeDiffusionUnet import HazeDiffusion, HazeDiffusionV5
from FocalNet.model.LatentEncoder import CleanEncoderV4
from utils.utils import calc_psnr, same_seed, count_parameters, tensor2cv, AverageMeter, judge_and_remove_module_dict
import torch.nn.functional as F
import pyiqa
from tensorboardX import SummaryWriter

cv2.setNumThreads(0)
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = True

class Trainer():
    def __init__(self, dataloader_train, dataloader_val, model_dm, model_le, optimizer, scheduler, args, writer) -> None:
        self.dataloader_train = dataloader_train
        self.dataloader_val = dataloader_val
        self.model_dm = model_dm
        self.model_le = model_le
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.args = args
        self.writer = writer
        self.epoch = 0
        self.device = self.args.device
        self.psnr_func = pyiqa.create_metric('psnr', device=device)
        self.lpips_func = pyiqa.create_metric('lpips', device=device)
        self.best_psnr = args.best_psnr if hasattr(args, 'best_psnr') else 0
        self.grad_clip = 0.01

        self.scheduler.T_max = self.args.end_epoch
        self.criterion = torch.nn.L1Loss()
        
        
    def train(self):
        if dist.get_rank() == 0:
            print('###########################################')
            print('Start_Epoch:', self.args.start_epoch)
            print('End_Epoch:', self.args.end_epoch)
            print('Model:', self.args.model_name)
            print(f"Optimizer:{self.optimizer.__class__.__name__}")
            print(f"Scheduler:{self.scheduler.__class__.__name__ if self.scheduler else None}")
            print(f"Train Data length:{len(dataloader_train.dataset)}")
            print("start train !!")
            print('###########################################')

        for epoch in range(args.start_epoch, args.end_epoch + 1):
            self.epoch = epoch
            self._train_epoch()

            if dist.get_rank() == 0:
                if (epoch % self.args.validation_epoch) == 0 or epoch == self.args.end_epoch:
                    self.valid()

                self.save_model()
    
    def _train_epoch(self):
        train_sampler.set_epoch(self.epoch)
        tq = tqdm.tqdm(self.dataloader_train, total=len(self.dataloader_train))
        tq.set_description(f'Epoch [{self.epoch}/{self.args.end_epoch}] training')
        total_train_loss = AverageMeter()
        total_train_psnr = AverageMeter()
        total_train_lpips = AverageMeter()
        
        for idx, sample in enumerate(tq):
            self.model_dm.train()
            self.model_le.eval()
            self.optimizer.zero_grad()
             # input: [B, C, H, W], gt: [B, C, H, W]
            haze, clean = sample['haze'].to(device), sample['clean'].to(device)
            b, c, h, w = haze.shape
            h_n = (32 - h % 32) % 32
            w_n = (32 - w % 32) % 32
            haze = torch.nn.functional.pad(haze, (0, w_n, 0, h_n), mode='reflect')
            clean = torch.nn.functional.pad(clean, (0, w_n, 0, h_n), mode='reflect')

            prior = self.model_le(haze, clean)
            pred_prior = self.model_dm(haze)

            loss_content = self.criterion(pred_prior, prior)
            
            prior_fft = torch.fft.fft2(prior, dim=(-2,-1))
            prior_fft = torch.stack((prior_fft.real, prior_fft.imag), -1)

            pred_prior_fft = torch.fft.fft2(pred_prior, dim=(-2,-1))
            pred_prior_fft = torch.stack((pred_prior_fft.real, pred_prior_fft.imag), -1)

            loss_fft = self.criterion(pred_prior_fft, prior_fft)

            loss = loss_content + 0.1 * loss_fft

            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model_dm.parameters(), self.grad_clip)
            torch.nn.utils.clip_grad_norm_(self.model_le.parameters(), self.grad_clip)

            self.optimizer.step()

            total_train_loss.update(loss.detach().item())
            psnr = 0
            total_train_psnr.update(psnr)

            tq.set_postfix({'loss': total_train_loss.avg, 'psnr': total_train_psnr.avg, 'lpips': total_train_lpips.avg,'lr': optimizer.param_groups[0]['lr']})

        if self.scheduler:
            self.scheduler.step()
        
        if self.writer and dist.get_rank() == 0:
            self.writer.add_scalar('Loss/Train_loss', total_train_loss.avg, self.epoch)
            self.writer.add_scalar('Loss/Train_psnr', total_train_psnr.avg, self.epoch)
            self.writer.add_scalar('Loss/Train_lpips', total_train_lpips.avg, self.epoch)
            logging.info(
                f'Epoch [{self.epoch}/{args.end_epoch}]: Train_loss: {total_train_loss.avg:.4f} Train_psnr:{total_train_psnr.avg:.4f} Train_lpips:{total_train_lpips.avg:.4f}')
    
    @torch.no_grad()
    def _valid(self, haze, clean):
        self.model_dm.eval()
        self.model_le.eval()

        b, c, h, w = haze.shape
        h_n = (64 - h % 64) % 64
        w_n = (64 - w % 64) % 64
        haze_ = torch.nn.functional.pad(haze, (0, w_n, 0, h_n), mode='reflect')
        clean_ = torch.nn.functional.pad(clean, (0, w_n, 0, h_n), mode='reflect')

        prior = self.model_le(haze_, clean_)
        output = self.model_dm(haze_)
        # Compute loss at each stage
        loss = self.criterion(output, prior)

        psnr = 0
        lpips = 0
        return psnr, lpips, loss.item()
    
    @torch.no_grad()
    def valid(self):
        self.model_dm.eval()
        self.model_le.eval()
        total_val_psnr = AverageMeter()
        total_val_lpips = AverageMeter()
        total_val_loss = AverageMeter()
        tq = tqdm.tqdm(self.dataloader_val, total=len(self.dataloader_val))
        tq.set_description(f'Epoch [{self.epoch}/{self.args.end_epoch}] Validation')
        for idx, sample in enumerate(tq):
            haze, clean = sample['haze'].to(device), sample['clean'].to(device)
            psnr, lpips, loss = self._valid(haze, clean)
            total_val_psnr.update(psnr)
            total_val_lpips.update(lpips)
            total_val_loss.update(loss)
            tq.set_postfix(LPIPS=total_val_lpips.avg, PSNR=total_val_psnr.avg, Loss=total_val_loss.avg)

        self.writer.add_scalar('Val/Test_lpips', total_val_lpips.avg, self.epoch)
        self.writer.add_scalar('Val/Test_psnr', total_val_psnr.avg, self.epoch)
        self.writer.add_scalar('Val/Test_loss', total_val_loss.avg, self.epoch)
        logging.info(
            f'Crop Validation Epoch [{self.epoch}/{args.end_epoch}]: Test Loss: {total_val_loss.avg:.4f} Test lpips: {total_val_lpips.avg:.4f} Test psnr:{total_val_psnr.avg:.4f}')
        
        if self.best_psnr < total_val_psnr.avg:
            self.best_psnr = total_val_psnr.avg
            args.best_psnr = self.best_psnr
            best_state = {'model_dm_state': self.model_dm.module.state_dict(), 'args': args}
            torch.save(best_state, os.path.join(args.dir_path, 'best_{}.pth'.format(args.model_name)))

            best_state = {'model_le_state': self.model_le.module.state_dict(), 'args': args}
            torch.save(best_state, os.path.join(args.dir_path, 'best_dm_{}.pth'.format(args.model_name)))

            print('Saving model with best PSNR {:.3f}...'.format(self.best_psnr))
            logging.info('Saving model with best PSNR {:.3f}...'.format(self.best_psnr))
            
    def save_model(self):
        """save model parameters"""
        training_state = {'epoch': self.epoch, 
                          'model_dm_state': self.model_dm.module.state_dict(),
                          'model_le_state': self.model_le.module.state_dict(),
                          'optimizer_state': self.optimizer.state_dict(),
                          'scheduler_state': self.scheduler.state_dict() if self.scheduler else None,
                          'best_panr': self.best_psnr,
                          'args': args}
        torch.save(training_state, os.path.join(self.args.dir_path, 'last_{}.pth'.format(self.args.model_name)))

        if (self.epoch % self.args.check_point_epoch) == 0:
            torch.save(training_state, os.path.join(self.args.dir_path, 'epoch_{}_{}.pth'.format(self.epoch, self.args.model_name)))

        if self.epoch == self.args.end_epoch:
            model_dm_state = {'model_dm_state': self.model_dm.module.state_dict(), 'args': args}
            torch.save(model_dm_state, os.path.join(args.dir_path, 'final_{}.pth'.format(args.model_name)))
            model_dm_state = {'model_le_state': self.model_le.module.state_dict(), 'args': args}
            torch.save(model_dm_state, os.path.join(args.dir_path, 'final_dm_{}.pth'.format(args.model_name)))

if __name__ == "__main__":
    # hyperparameters
    parser = argparse.ArgumentParser()
    parser.add_argument("--end_epoch", default=1000, type=int)
    parser.add_argument("--start_epoch", default=1, type=int)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--crop_size", default=[256, 256], type=list)
    parser.add_argument("--validation_epoch", default=20, type=int)
    parser.add_argument("--check_point_epoch", default=200, type=int)
    parser.add_argument("--init_lr", default=1e-4, type=float)
    parser.add_argument("--min_lr", default=1e-6, type=float)
    parser.add_argument("--gamma", default=0.5, type=float)
    parser.add_argument("--optimizer", default='adam', type=str)
    parser.add_argument("--criterion", default='l1+fft', type=str)
    parser.add_argument("--data_path", default='./datasets/reside-indoor', type= str)
    parser.add_argument("--generate_path", default=None, type=str, nargs='+')
    parser.add_argument("--dir_path", default='./experiments/FocalNetPriorV5/reside-indoor/stage2', type=str)
    parser.add_argument("--model_le_path", default='./experiments/FocalNetPriorV5/reside-indoor/stage1/best_dm_FocalNetPriorV5.pth', type=str)
    parser.add_argument("--model_name", default='FocalNetPriorV5', type=str)
    parser.add_argument("--model", default='FocalNetPriorV5', type=str, choices=['FocalNetPriorV5'])
    parser.add_argument("--seed", default=2023, type=int)
    parser.add_argument("--val_save_epochs", default=100, type=int)
    parser.add_argument("--resume", default=None, type=str)
    parser.add_argument("--only_use_generate_data", action='store_true', help="only use generated data to train model.")
    parser.add_argument("--local_rank", default=os.getenv('LOCAL_RANK', -1), type=int)
    
    args = parser.parse_args()

    if args.local_rank != -1:
        torch.cuda.set_device(args.local_rank)
        device = torch.device("cuda", args.local_rank)
        dist.init_process_group(backend="nccl", init_method='env://')

    net_dm = HazeDiffusion()
    net_le = CleanEncoderV4()

    model_load = torch.load(args.model_le_path)
    model_load["model_le_state"] = judge_and_remove_module_dict(model_load["model_le_state"])
    net_le.load_state_dict(model_load['model_le_state'])

    # training seed
    seed = args.seed + args.local_rank
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # device
    args.device = device
    print("device:", device)
    num_gpus = torch.cuda.device_count()
    net_dm.to(device)
    net_le.to(device)
    print(args.__dict__.items())

    optim_params = []
    for k, v in net_dm.named_parameters():
        if v.requires_grad:
            optim_params.append(v)

    if args.optimizer == "adam":
        optimizer = optim.Adam([{'params': optim_params}], lr=args.init_lr, betas=(0.9, 0.999), eps=1e-8)
    elif args.optimizer == "adamw":
        optimizer = optim.AdamW([{'params': optim_params}], lr=args.init_lr, weight_decay=1e-3, betas=[0.9, 0.9])
    else:
        raise ValueError(f"optimizer not supported {args.optimizer}")

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.end_epoch, eta_min=args.min_lr)
    
    # load pretrained
    # configure map_location properly
    map_location = {'cuda:%d' % 0: 'cuda:%d' % args.local_rank}
    if os.path.exists(os.path.join(args.dir_path, 'last_{}.pth'.format(args.model_name))):
        print('load_pretrained')
        training_state = (torch.load(os.path.join(args.dir_path, 'last_{}.pth'.format(args.model_name)), map_location=map_location))
        args.start_epoch = training_state['epoch'] + 1
        if 'best_psnr' in training_state['args']:
            args.best_psnr = training_state['args'].best_psnr

        new_weight = net_dm.state_dict()
        training_state["model_dm_state"] = judge_and_remove_module_dict(training_state["model_dm_state"])
        new_weight.update(training_state['model_dm_state'])
        net_dm.load_state_dict(new_weight)

        new_optimizer = optimizer.state_dict()
        new_optimizer.update(training_state['optimizer_state'])
        optimizer.load_state_dict(new_optimizer)
        new_scheduler = scheduler.state_dict()
        new_scheduler.update(training_state['scheduler_state'])
        scheduler.load_state_dict(new_scheduler)
    elif args.resume:
        print('load_resume_pretrained')
        model_load = torch.load(args.resume, map_location=map_location)

        model_load["model_dm_state"] = judge_and_remove_module_dict(model_load["model_dm_state"])
        net_dm.load_state_dict(model_load['model_dm_state'])

        os.makedirs(args.dir_path, exist_ok=True)
    else:
        os.makedirs(args.dir_path, exist_ok=True)

    # Model
    net_dm = nn.parallel.DistributedDataParallel(net_dm, device_ids=[args.local_rank],
                                          output_device=args.local_rank, find_unused_parameters=True)
    net_le = nn.parallel.DistributedDataParallel(net_le, device_ids=[args.local_rank],
                                          output_device=args.local_rank, find_unused_parameters=True)

    # Traning loader
    train_data_path = args.data_path
    Train_set = DehazeLoaderITS(data_path=train_data_path, mode="train", crop_size=args.crop_size)
    train_sampler = DistributedSampler(Train_set)
    dataloader_train = DataLoader(Train_set, sampler=train_sampler, batch_size=args.batch_size//num_gpus, num_workers=8, pin_memory=True)

    # Val loader
    Val_set = DehazeLoaderITS(data_path=args.data_path, mode="test")
    dataloader_val = DataLoader(Val_set, batch_size=1, shuffle=True, num_workers=8,
                                drop_last=False, pin_memory=True)
    writer = None
    if dist.get_rank() == 0:
        logging.basicConfig(
            filename=os.path.join(args.dir_path, 'train.log') , format='%(levelname)s:%(message)s', level=logging.INFO)
        
        logging.info(f'args: {args}')
        # logging.info(f'model: {net}')
        logging.info(f'model parameters: {count_parameters(net_dm)}')
        logging.info(f"Optimizer:{optimizer.__class__.__name__}")
        logging.info(f"Train Data length:{len(dataloader_train.dataset)}")

        writer = SummaryWriter(os.path.join(args.dir_path, "FocalNet_log", args.model_name))
        writer.add_text("args", str(args))

    trainer = Trainer(dataloader_train, dataloader_val, net_dm, net_le, optimizer, scheduler, args, writer)
    trainer.train()
    

    

