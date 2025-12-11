import argparse
import torch
import datetime
import json
import yaml
import os
import numpy as np
from dataset_nymeria import get_dataloader
from main_model import hagi, hagi_pp
from utils import train, evaluate_median
from dataset_nymeria import Nymeria_Dataset,EgoExo4d_Dataset
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm





seed = 0
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
np.random.seed(seed)

parser = argparse.ArgumentParser(description="CSDI")
parser.add_argument("--config", type=str, default="base_hagi.yaml")
parser.add_argument('--device', default='cuda:0', help='Device for Attack')
parser.add_argument("--modelfolder", type=str, default="")
parser.add_argument(
    "--targetstrategy", type=str, default="random", choices=["mix", "random", "historical"]
)
parser.add_argument("--nsample", type=int, default=100)
parser.add_argument("--dataset", type=str, default="nymeria", choices=['nymeria','nymeria_wrist', 'egoexo4d', 'hot3d'])




args = parser.parse_args()
print(args)

path = "./save/" + args.modelfolder + '/config.json'
with open(path, "r") as f:
    config = json.load(f)

target_dim = 2 if config['model']["gaze_type"] == 'pitch_yaw' else 3

if 'loss_lambda' not in config['model']:
    config['model']['loss_lambda'] = 1.5

if 'early_fusion' not in config['model']:
    config['model']['early_fusion'] = False
    
if 'generation' not in config['model']:
    config['model']['generation'] = False

if 'gaze_only' not in config['model']:
    config["diffusion"]['gaze_only'] = False

if 'film' not in config['model']:
    config["diffusion"]['film'] = True

if 'xattn' in config['diffusion'] and config['diffusion']['xattn'] :
    model = hagi(config, args.device, target_dim=target_dim).to(args.device)
elif '++' in path:
    model = hagi_pp(config, args.device, target_dim=target_dim).to(args.device) 


# Print parameter count and model size in MB (based on tensor element sizes)
num_params = sum(p.numel() for p in model.parameters())
param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
param_mb = param_bytes / (1024 ** 2)
print(f"Model parameters: {num_params:,} ({param_mb:.2f} MB)")

model.load_state_dict(torch.load("./save/" + args.modelfolder + "/model.pth"))
os.makedirs("./save/" + args.modelfolder + '/' + args.dataset, exist_ok=True)
results_dict = {}

#for missing_ratio in tqdm([1]): # uncomment this if you are evaluating the gaze generation task (100% missing data)
for missing_ratio in tqdm([0.9, 0.5, 0.3, 0.1]):

    if args.dataset == 'nymeria':
        test_dataset = Nymeria_Dataset(
            type="test", missing_ratio=missing_ratio, gaze_type=config['model']["gaze_type"], head_type=config['model']['head_type']
        )
    elif args.dataset == 'egoexo4d':
        test_dataset = EgoExo4d_Dataset(
            type="test", missing_ratio=missing_ratio, gaze_type=config['model']["gaze_type"], head_type=config['model']['head_type']
        )
    elif args.dataset == 'hot3d':
        test_dataset = EgoExo4d_Dataset(
            type="test", missing_ratio=missing_ratio, gaze_type=config['model']["gaze_type"], head_type=config['model']['head_type'], data_path='./datasets/hot3d/gaze_head_hot3d.npy', dataset_split_path='./datasets/hot3d/hot3d_split.npy', mask_path='./datasets/hot3d/test_missing_ratio_gt_masks.npy'
        )
    elif args.dataset == 'nymeria_wrist':
        test_dataset = Nymeria_Dataset(
            data_path='./datasets/nymeria_wrist/wrist_gaze_head_nymeria.npy', dataset_split_path= './datasets/nymeria_wrist/wrist_dataset_split.npy', val_mask_path = "./datasets/nymeria_wrist/val_missing_ratio_gt_masks_wrist.npy", test_mask_path='./datasets/nymeria_wrist/test_missing_ratio_gt_masks_wrist.npy', type="test", missing_ratio=missing_ratio, gaze_type=config['model']["gaze_type"], head_type=config['model']['head_type'], lwrist_type=config['model']["lwrist_type"], rwrist_type=config['model']["rwrist_type"]
        )
    h5_length = test_dataset.__len__()
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)


    median_error, normalized_error, mean_error, js, js_median = evaluate_median(
            model,
            test_loader,
            nsample=args.nsample,
            foldername="./save/" + args.modelfolder + '/' + args.dataset,
            missing_ratio=missing_ratio
        )
    
    results_dict[missing_ratio] = [median_error, normalized_error, mean_error, js, js_median]

for missing_ratio in results_dict:
    print('missing_ratio:', missing_ratio)
    print(results_dict[missing_ratio])

