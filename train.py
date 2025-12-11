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

parser = argparse.ArgumentParser(description="HAGI")
parser.add_argument("--config", type=str, default="base_hagi.yaml", choices=["base_hagi.yaml", "base_hagi++.yaml"])
parser.add_argument('--device', default='cuda:0', help='Device for Attack')
parser.add_argument("--modelfolder", type=str, default="")
parser.add_argument(
    "--targetstrategy", type=str, default="random", choices=["mix", "random", "historical"]
)
parser.add_argument('--loss_type', type=str, default="partcial_noise", choices=['partcial_noise', 'full_noise', 'partcial_degree', "full_degree", 'partcial_mix'], help = "partcial_noise for HAGI++, partcial_mix for HAGI")
parser.add_argument("--nsample", type=int, default=100)
parser.add_argument("--unconditional", action="store_true")
parser.add_argument("--early_fusion", action="store_true", help = "HAGI early fusion only ablation")
parser.add_argument("--gaze_type", type=str, default="pitch_yaw")
parser.add_argument("--missing_ratio", type=float, default=0.9, help = 'set this to 1 if you are training a generation model (HAGI ++)')
parser.add_argument("--min_mask_ratio", type=float, default=0.05)
parser.add_argument("--loss_lambda", type=float, default=1.5)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument('--head_type', type=str, default='delta_T_world_CPF', choices=['delta_T_world_CPF', 'T_world_CPF', 'mix', 'None', 'Rotation', 'Translation'])
parser.add_argument("--interpo", action="store_true")
parser.add_argument("--xattn", action="store_true", help = "HAGI command")
parser.add_argument("--linear", action="store_true", help = "run linear interpolation for the missing value first")
parser.add_argument("--dt", action="store_true", help="HAGI++ with diffusion transformer")
parser.add_argument("--nymeria_wrist", action="store_true", help = "training with nymeria wrist subset")
parser.add_argument("--cnn", action="store_true")
parser.add_argument("--fourier", action="store_true", help = "fourier encoding of head movements")
parser.add_argument("--generation", action="store_true", help = 'HAGI++ generation')
parser.add_argument("--no_film",action="store_true", help = "HAGI++ film ablation")
parser.add_argument("--gaze_only", action="store_true", help='only use gaze data in HAGI++, must work with --no_film')







args = parser.parse_args()
print(args)

path = "config/" + args.config
with open(path, "r") as f:
    config = yaml.safe_load(f)

config['diffusion']['film'] = True
if args.no_film:
    config['model']['film'] = False
config['diffusion']['gaze_only'] = False
if args.gaze_only:
    config['diffusion']['gaze_only'] = args.gaze_only

config["model"]["is_unconditional"] = args.unconditional
config["model"]["target_strategy"] = args.targetstrategy
config['model']['early_fusion'] = args.early_fusion
config['train']['lr'] = args.lr

config['model']["gaze_type"] = args.gaze_type
if args.head_type == 'None':
    config['model']['head_type'] = None
else:
    config['model']['head_type'] = args.head_type
config['model']['loss_type'] = args.loss_type
config['model']['min_mask_ratio'] = args.min_mask_ratio

config['model']['interpo'] = args.interpo
config['diffusion']['xattn'] = args.xattn
config['diffusion']['is_linear'] = args.linear
config['model']['loss_lambda'] = args.loss_lambda

config['model']['fourier'] = args.fourier
config['model']['generation'] = args.generation

if args.cnn:
    config['diffusion']['cnn'] = True
else:
    config['diffusion']['cnn'] = False

str_fourier = ''
if not config['model']['fourier']:
    str_fourier = "no_fourier"
    

print(json.dumps(config, indent=4))

current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") 
if args.dt:
    foldername = (
    "./save/hagi++_" + current_time + "/"
)
else:
    foldername = (
    "./save/hagi_" + current_time + "/"
)

print('model folder:', foldername)
os.makedirs(foldername, exist_ok=True)
with open(foldername + "config.json", "w") as f:
    json.dump(config, f, indent=4)

if args.nymeria_wrist:
    print('loading the wristdataset')
    train_loader, valid_loader = get_dataloader_wrist(
    config["train"]["batch_size"], missing_ratio=args.missing_ratio, gaze_type=args.gaze_type, head_type=config['model']['head_type'], lwrist_type=None, rwrist_type=None
)
else:
    print('loading the dataset')
    train_loader, valid_loader = get_dataloader(
        config["train"]["batch_size"], missing_ratio=args.missing_ratio, gaze_type=args.gaze_type, head_type=config['model']['head_type']
    )
print('loading finished')

target_dim = 2 if args.gaze_type == 'pitch_yaw' else 3

if args.xattn:
    model = hagi(config, args.device, target_dim=target_dim).to(args.device)
elif args.dt:
    config['model']['lwrist_type'] = None
    config['model']['rwrist_type'] = None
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

