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
from FocalNet.model.FocalNetPrior import FocalNetPriorV5
from FocalNet.model.HazeDiffusionUnet import HazeDiffusion, HazeDiffusionV5
from utils.utils import calc_psnr, calc_psnr_zero2one, same_seed, count_parameters, tensor2cv, AverageMeter, judge_and_remove_module_dict
from pytorch_msssim import ssim

import csv

@torch.no_grad()
def predict(model, model_dm, args, device):
    total_psnr = 0.0
    total_ssim = 0.0
    count = 0

    model.eval()
    model_dm.eval()

    dataset_name = [args.dataset]

    for val_dataset_name in dataset_name:
        dataset_path = os.path.join(args.data_path, val_dataset_name)

        dataset = DehazeLoaderOTS(
            data_path=dataset_path,
            mode='test',
            ZeroToOne=False
        )

        save_dir = os.path.join(args.dir_path, 'results', f'{val_dataset_name}')
        os.makedirs(save_dir, exist_ok=True)

        # 新增：CSV 儲存路徑
        csv_path = os.path.join(save_dir, f'{val_dataset_name}_metrics.csv')

        # 新增：紀錄每張影像的結果
        records = []

        dataset_len = len(dataset)
        tq = tqdm.tqdm(range(dataset_len))
        tq.set_description(f'Predict {val_dataset_name}')

        total_psnr = 0.0
        total_ssim = 0.0
        count = 0

        for Idx in tq:
            sample = dataset[Idx]

            input = sample['haze'].unsqueeze(0).to(device)
            clean = sample['clean'].unsqueeze(0).to(device)

            b, c, h, w = input.shape

            overlap = 32
            patch_size = 256
            stride = patch_size - overlap

            h = input.size()[2]
            w = input.size()[3]

            h_idx_list = list(range(0, h - patch_size, stride)) + [max(0, h - patch_size)]
            w_idx_list = list(range(0, w - patch_size, stride)) + [max(0, w - patch_size)]

            total_patch = len(h_idx_list) * len(w_idx_list)

            out = torch.zeros(total_patch, 3, h, w).to(device)
            _input = torch.zeros(total_patch, 3, patch_size, patch_size).to(device)
            _clean = torch.zeros(total_patch, 3, patch_size, patch_size).to(device)
            out_mask = torch.zeros(total_patch, 3, h, w).to(device)

            idx = 0
            for h_idx in h_idx_list:
                for w_idx in w_idx_list:
                    _input[idx] = input[:, :, h_idx:h_idx + patch_size, w_idx:w_idx + patch_size]
                    _clean[idx] = clean[:, :, h_idx:h_idx + patch_size, w_idx:w_idx + patch_size]

                    out_mask[idx, :, h_idx:h_idx + patch_size, w_idx:w_idx + patch_size] += 1
                    idx += 1

            out_mask = torch.sum(out_mask, 0).unsqueeze(0)

            prior = model_dm(_input)
            output = model(_input, prior)[2].detach()

            idx = 0
            for h_idx in h_idx_list:
                for w_idx in w_idx_list:
                    out[idx, :, h_idx:h_idx + patch_size, w_idx:w_idx + patch_size] = output[idx]
                    idx += 1

            out = torch.sum(out, 0).unsqueeze(0)
            out = out / out_mask

            output = out.clamp(-0.5, 0.5)
            output = output + 0.5
            clean = clean + 0.5

            clean_cuda = clean.to(device)

            ssim_val = ssim(
                output,
                clean_cuda,
                data_range=1,
                size_average=False
            )

            psnr = calc_psnr_zero2one(output, clean)

            # 轉成 Python float，避免 CSV 寫入 tensor
            if torch.is_tensor(ssim_val):
                ssim_float = ssim_val.mean().item()
            else:
                ssim_float = float(ssim_val)

            if torch.is_tensor(psnr):
                psnr_float = psnr.item()
            else:
                psnr_float = float(psnr)

            total_ssim += ssim_float
            total_psnr += psnr_float
            count += 1

            image_name = os.path.split(dataset.get_path(idx=Idx)['haze_path'])[-1].replace('.jpg','.png')

            # 新增：記錄每張影像的 metric
            # records.append({
            #     'image_name': image_name,
            #     'psnr': psnr_float,
            #     'ssim': ssim_float
            # })

            save_img_path = os.path.join(save_dir, image_name)
            save_image(output.squeeze(0).cpu(), save_img_path)

            torch.cuda.empty_cache()

        avg_psnr = total_psnr / count
        avg_ssim = total_ssim / count

        print('Avg PSNR: ', avg_psnr)
        print('Avg SSIM: ', avg_ssim)

        # # 新增：把每張圖的 PSNR / SSIM 存成 CSV
        # with open(csv_path, mode='w', newline='', encoding='utf-8') as f:
        #     writer = csv.DictWriter(
        #         f,
        #         fieldnames=['image_name', 'psnr', 'ssim']
        #     )
        #     writer.writeheader()
        #     writer.writerows(records)

        #     # 可選：最後多寫一行平均值
        #     writer.writerow({
        #         'image_name': 'Average',
        #         'psnr': avg_psnr,
        #         'ssim': avg_ssim
        #     })

        # print(f'Metrics saved to: {csv_path}')


if __name__ == "__main__":
    # hyperparameters
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", default=1, type=int)
    parser.add_argument("--data_path", default='/home/jthe/HazeDM/datasets', type=str)
    parser.add_argument("--dir_path", default='/home/jthe/HNDiff/results/FocalNet/OTS', type=str)
    parser.add_argument("--model_path", default="/home/jthe/HNDiff/weights/FocalNet/reside-outdoor/final_FocalNetPriorV5.pth", type=str)
    parser.add_argument("--model_dm_path", default="/home/jthe/HNDiff/weights/FocalNet/reside-outdoor/final_dm_FocalNetPriorV5.pth", type=str)
    parser.add_argument("--model", default='FocalNetPriorV5', type=str, choices=['FocalNetPriorV5'])
    parser.add_argument("--dataset", default='reside-outdoor', type=str)
    parser.add_argument("--crop_size", default=None, type=int)

    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device :", device)
    load_model_state = torch.load(args.model_path)

    os.makedirs(args.dir_path, exist_ok=True)

    # Model and optimizer
    net = FocalNetPriorV5()
    net_dm = HazeDiffusion(total_timestamps=3)
    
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





