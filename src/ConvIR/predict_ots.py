import torch
import torch.nn as nn
from torchvision.utils import save_image
import os
import sys
import tqdm
import argparse
import matplotlib.pyplot as plt
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)
from dataloader import DehazeLoaderOTS
from ConvIR.model.ConvIRPrior import ConvIRPrior
from ConvIR.model.HazeDiffusionUnet import HazeDiffusion, HazeDiffusionV5
from utils.utils import calc_psnr, calc_psnr_zero2one, same_seed, count_parameters, tensor2cv, AverageMeter, judge_and_remove_module_dict
from pytorch_msssim import ssim
from pytorch_msssim import ssim

@torch.no_grad()
def predict(model, model_dm, args, device):
    total_psnr = 0.0
    total_ssim = 0.0
    count = 0
    model.eval()
    model_dm.eval()
    if args.dataset == 'GoPro+HIDE':
        dataset_name = ['GoPro', 'HIDE']
    else:
        dataset_name = [args.dataset]

    for val_dataset_name in dataset_name:
        dataset_path = os.path.join(args.data_path, val_dataset_name)

        dataset = DehazeLoaderOTS(data_path=dataset_path,
                                mode='test',
                                ZeroToOne=False)
        save_dir = os.path.join(args.dir_path)
        os.makedirs(save_dir, exist_ok=True)
        dataset_len = len(dataset)
        tq = tqdm.tqdm(range(dataset_len))
        tq.set_description(f'Predict {val_dataset_name}')

        for IDX in tq:
            sample = dataset[IDX]
            input = sample['haze'].unsqueeze(0).to(device)
            clean = sample['clean'].unsqueeze(0).to(device)
            b, c, h, w = input.shape
            overlap = 32
            patch_size = 256
            # if h < 384 or w < 384:
            #     patch_size = 256

            stride = patch_size - overlap
            h = input.size()[2]
            w = input.size()[3]
            h_idx_list = list(range(0, h - patch_size, stride)) + [max(0, h - patch_size)]
            w_idx_list = list(range(0, w - patch_size, stride)) + [max(0, w - patch_size)]
            total_patch = len(h_idx_list) * len(w_idx_list)
            
            out = torch.zeros(total_patch, 3, h, w).cuda()
            _input = torch.zeros(total_patch, 3, patch_size, patch_size).cuda()
            out_mask = torch.zeros(total_patch, 3, h, w).cuda()
            
            idx = 0
            for h_idx in h_idx_list:
                for w_idx in w_idx_list:
                    _input[idx] = input[:, :, h_idx:h_idx + patch_size, w_idx:w_idx + patch_size]
                    out_mask[idx, :, h_idx:h_idx + patch_size, w_idx:w_idx + patch_size] += 1
                    idx += 1
            out_mask = torch.sum(out_mask, 0).unsqueeze(0)   

            # with torch.cuda.amp.autocast():
            prior = model_dm(_input)
            output = model(_input, prior)[2].detach()

            idx = 0
            for h_idx in h_idx_list:
                for w_idx in w_idx_list:
                    out[idx, :, h_idx:h_idx + patch_size, w_idx:w_idx + patch_size] = output[idx]
                    idx += 1
            out = torch.sum(out, 0).unsqueeze(0)   # 1, 3, 720, 1280
            out = (out / out_mask)  # 1, 3, 720, 1280

            output = out.clamp(-0.5, 0.5)
            output = output + 0.5
            clean = clean + 0.5
            # output += 0.5/255
            clean_cuda = clean.cuda()
            # clean_cuda = clean
            # down_ratio = max(1, round(min(H, W) / 256))	
            # ssim_val = ssim(f.adaptive_avg_pool2d(output, (int(H / down_ratio), int(W / down_ratio))), 
            #                 f.adaptive_avg_pool2d(clean_cuda, (int(H / down_ratio), int(W / down_ratio))), 
            #                 data_range=1, size_average=False)	
            ssim_val = ssim(output, 
                            clean_cuda, 
                            data_range=1, size_average=False)	
            # print(ssim_val)
            total_ssim += ssim_val

            psnr = calc_psnr_zero2one(output, clean)
            # print(psnr)
            total_psnr += psnr
            
            count += 1

            # output += 0.5/255
            image_name = os.path.split(dataset.get_path(idx=IDX)['haze_path'])[-1].replace('.jpg','.png')
            save_img_path = os.path.join(save_dir, image_name)
            save_image(output.squeeze(0).cpu(), save_img_path)

            torch.cuda.empty_cache()
        print('Avg PSNR: ', total_psnr/count)
        print('Avg SSIM: ', total_ssim/count)


if __name__ == "__main__":
    # hyperparameters
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", default=1, type=int)
    parser.add_argument("--data_path", default='/home/jthe/HazeDM/datasets', type=str)
    parser.add_argument("--dir_path", default='/home/jthe/HNDiff/results/ConvIR/OTS', type=str)
    parser.add_argument("--model_path", default="/home/jthe/HNDiff/weights/ConvIR/reside-outdoor/best_ConvIR.pth", type=str)
    parser.add_argument("--model_dm_path", default="/home/jthe/HNDiff/weights/ConvIR/reside-outdoor/best_dm_ConvIR.pth", type=str)
    parser.add_argument("--model", default='ConvIR', type=str, choices=['ConvIR'])
    parser.add_argument("--dataset", default='reside-outdoor', type=str)
    parser.add_argument("--crop_size", default=None, type=int)

    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = torch.device('cpu')
    # device = torch.device('cpu')
    print("device :", device)
    load_model_state = torch.load(args.model_path)

    os.makedirs(args.dir_path, exist_ok=True)

    # Model and optimizer
    net = ConvIRPrior()
    net_dm = HazeDiffusionV5(total_timestamps=3)
    
    load_model_state = torch.load(args.model_path)
    load_model_state["model_state"] = judge_and_remove_module_dict(load_model_state["model_state"])
    net.load_state_dict(load_model_state["model_state"])

    load_model_state = torch.load(args.model_dm_path)
    load_model_state["model_dm_state"] = judge_and_remove_module_dict(load_model_state["model_dm_state"])
    net_dm.load_state_dict(load_model_state["model_dm_state"])

    net.to(device)
    net_dm.to(device)

    print("device:", device)
    # print(f'args: {args}')
    # print(f'model: {net}')
    print(f'model parameters: {count_parameters(net)}')

    same_seed(2023)
    predict(net, net_dm, args=args, device=device)





