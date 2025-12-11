import argparse
import torch
import datetime
import json
import yaml
import os
import numpy as np
from dataset_nymeria import get_dataloader, get_dataloader_wrist
from main_model import hagi, hagi_pp
from utils import train

seed = 0
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
np.random.seed(seed)

parser = argparse.ArgumentParser(description="CSDI")
parser.add_argument("--config", type=str, default="base_hagi++.yaml")
parser.add_argument('--device', default='cuda:0', help='Device for Attack')
parser.add_argument("--modelfolder", type=str, default="")
parser.add_argument(
    "--targetstrategy", type=str, default="random", choices=["mix", "random", "historical"]
)
parser.add_argument('--loss_type', type=str, default="partcial_noise", choices=['partcial_noise', 'full_noise', 'partcial_degree', "full_degree", 'partcial_mix'])
parser.add_argument("--nsample", type=int, default=100)
parser.add_argument("--unconditional", action="store_true")
parser.add_argument("--early_fusion", action="store_true")
parser.add_argument("--gaze_type", type=str, default="pitch_yaw")
parser.add_argument("--missing_ratio", type=float, default=0.9)
parser.add_argument("--min_mask_ratio", type=float, default=0.05)
parser.add_argument("--loss_lambda", type=float, default=1.5)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument('--head_type', type=str, default='delta_T_world_CPF', choices=['delta_T_world_CPF', 'T_world_CPF', 'mix', 'None', 'Rotation', 'Translation'])
parser.add_argument('--lwrist_type', type=str, default='T_CPF_lwrists', choices=['delta_T_CPF_lwrists', 'T_CPF_lwrists', 'mix', 'None', 'Rotation', 'Translation'])
parser.add_argument('--rwrist_type', type=str, default='T_CPF_rwrists', choices=['delta_T_CPF_rwrists', 'T_CPF_rwrists', 'mix', 'None', 'Rotation', 'Translation'])

parser.add_argument("--interpo", action="store_true")
parser.add_argument("--xattn", action="store_true")
parser.add_argument("--linear", action="store_true")
parser.add_argument("--fourier", action="store_true")
parser.add_argument("--generation", action="store_true")





args = parser.parse_args()
print(args)

path = "config/" + args.config
with open(path, "r") as f:
    config = yaml.safe_load(f)

config["model"]["is_unconditional"] = args.unconditional
config["model"]["target_strategy"] = args.targetstrategy
config['model']['early_fusion'] = args.early_fusion
config['train']['lr'] = args.lr

config['model']['fourier'] = args.fourier

config['model']["gaze_type"] = args.gaze_type
if args.head_type == 'None':
    config['model']['head_type'] = None
else:
    config['model']['head_type'] = args.head_type

if args.lwrist_type == 'None':
    config['model']['lwrist_type'] = None
else:
    config['model']['lwrist_type'] = args.lwrist_type

if args.rwrist_type == 'None':
    config['model']['rwrist_type'] = None
else:
    config['model']['rwrist_type'] = args.rwrist_type

config['model']['loss_type'] = args.loss_type
config['model']['min_mask_ratio'] = args.min_mask_ratio

config['model']['interpo'] = args.interpo
config['diffusion']['xattn'] = args.xattn
config['diffusion']['is_linear'] = args.linear
config['model']['loss_lambda'] = args.loss_lambda
config['model']['generation'] = args.generation

print(json.dumps(config, indent=4))

current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") 
foldername = (
    "./save/hagi++_"  + current_time + "/"
)

print('model folder:', foldername)
os.makedirs(foldername, exist_ok=True)
with open(foldername + "config.json", "w") as f:
    json.dump(config, f, indent=4)

print('loading the dataset')
train_loader, valid_loader = get_dataloader_wrist(
    config["train"]["batch_size"], missing_ratio=args.missing_ratio, gaze_type=args.gaze_type, head_type=config['model']['head_type'], lwrist_type=config['model']['lwrist_type'], rwrist_type=config['model']['rwrist_type']
)
print('loading finished')

target_dim = 2 if args.gaze_type == 'pitch_yaw' else 3

model = hagi_pp(config, args.device, target_dim=target_dim).to(args.device)

if args.modelfolder == "":
    train(
        model,
        config["train"],
        train_loader,
        valid_loader=valid_loader,
        foldername=foldername,
        valid_epoch_interval = 10
    )
