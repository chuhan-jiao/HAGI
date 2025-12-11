import pickle

import os
import re
import numpy as np
#import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset



class EgoExo4d_Dataset(Dataset):
    def __init__(self, data_path = "./datasets/egoexo4d/gaze_head_egoexo4d.npy", dataset_split_path = './datasets/egoexo4d/egoexo4d_split.npy', type = 'test', missing_ratio=0.9, gaze_type = 'pitch_yaw', head_type = None, mask_path = './datasets/egoexo4d/test_missing_ratio_gt_masks.npy'):
        self.dataset = np.load(data_path, allow_pickle=True).item()
        self.dataset_split = np.load(dataset_split_path, allow_pickle=True)

        self.gaze_type = gaze_type
        self.type = type
        

        if self.type == 'test':
            if missing_ratio == 1:
                self.generation = True
            else:
                self.generation = False
                self.gt_masks = np.load(mask_path, allow_pickle=True).item()[missing_ratio]
        
        

        self.head_type = head_type
        



    def __getitem__(self, org_index):
        split = self.dataset_split[org_index]
        npy_file = split[0]
        start = int(split[1])
        end = int(split[2])

        if self.gaze_type == 'vector':
            gaze_sequence = self.dataset[npy_file]['gaze'][start:end]
        else:
            gaze_sequence = self.dataset[npy_file]['pitch_yaw'][start:end]
            gaze_sequence = np.sin(gaze_sequence)
        

        observed_mask = self.dataset[npy_file]['observed_mask'][start:end]
        observed_mask = observed_mask.reshape((len(observed_mask), 1))
        
        if self.type == 'train':
            gt_mask = observed_mask
        else:
            if self.generation:
                gt_mask = observed_mask
            else:
                gt_mask = self.gt_masks[org_index]
        
        gt_mask = gt_mask.reshape((len(gt_mask), 1))

        if self.head_type == 'delta_T_world_CPF':
            head_condition = self.dataset[npy_file]['delta_T_world_CPF'][start:end]
            head_condition = head_condition.reshape((len(head_condition), 12))
            assert len(head_condition) == 150   
        elif self.head_type == 'Rotation':
            head_condition = self.dataset[npy_file]['delta_T_world_CPF'][start:end]
            head_condition = head_condition[:, :3, :3]
            head_condition = head_condition.reshape((len(head_condition), 9))        
        elif self.head_type == 'Translation':
            head_condition = self.dataset[npy_file]['delta_T_world_CPF'][start:end]
            head_condition = head_condition[:, :3, -1]
            head_condition = head_condition.reshape((len(head_condition), 3)) 
        elif self.head_type == 'T_world_CPF':
            head_condition = self.dataset[npy_file]['T_world_CPF'][start:end]
            head_condition = head_condition.reshape((len(head_condition), 12))
        elif self.head_type == 'mix':
            head_condition1 = self.dataset[npy_file]['T_world_CPF'][start:end]
            head_condition2 = self.dataset[npy_file]['delta_T_world_CPF'][start:end]
            head_condition1 = head_condition1.reshape((len(head_condition1), 12))
            head_condition2 = head_condition2.reshape((len(head_condition2), 12))
            head_condition = np.concatenate((head_condition1, head_condition2), axis=-1)
        

        s = {
            "observed_data": gaze_sequence,
            "observed_mask": observed_mask,
            "gt_mask": gt_mask,
            "timepoints": np.arange(len(gaze_sequence)),
        }

        if self.head_type is not None:
            s = {
            "observed_data": gaze_sequence,
            "observed_mask": observed_mask,
            "gt_mask": gt_mask,
            "timepoints": np.arange(len(gaze_sequence)),
            'head_condition': head_condition
        }
        
        return s
            

    def __len__(self):
        return len(self.dataset_split)


class Nymeria_Dataset(Dataset):
    def __init__(self, data_path = "./datasets/nymeria/gaze_head_nymeria.npy", dataset_split_path = './datasets/nymeria/dataset_split.npy', type = 'train', missing_ratio=0.9, gaze_type = 'pitch_yaw', head_type = None, lwrist_type = None, rwrist_type = None, val_mask_path = './datasets/nymeria/val_missing_ratio_gt_masks.npy', test_mask_path = './datasets/nymeria/test_missing_ratio_gt_masks.npy'):
        self.dataset = np.load(data_path, allow_pickle=True).item()[type]
        self.dataset_split = np.load(dataset_split_path, allow_pickle=True).item()[type]

        self.gaze_type = gaze_type
        self.type = type
        

        if self.type == 'val':
            if missing_ratio == 1:
                self.generation = True
            else:
                self.gt_masks = np.load(val_mask_path, allow_pickle=True).item()[missing_ratio]
                self.generation = False
        if self.type == 'test':
            if missing_ratio == 1:
                self.generation = True
            else:
                self.gt_masks = np.load(test_mask_path, allow_pickle=True).item()[missing_ratio]
                self.generation = False            
        

        self.head_type = head_type
        self.lwrist_type = lwrist_type
        self.rwrist_type = rwrist_type



    def __getitem__(self, org_index):
        split = self.dataset_split[org_index]
        npy_file = split[0]
        start = split[1]
        end = split[2]

        if self.gaze_type == 'vector':
            gaze_sequence = self.dataset[npy_file]['gaze'][start:end]
        else:
            gaze_sequence = self.dataset[npy_file]['pitch_yaw'][start:end]
            gaze_sequence = np.sin(gaze_sequence)
        

        observed_mask = self.dataset[npy_file]['observed_mask'][start:end]
        observed_mask = observed_mask.reshape((len(observed_mask), 1))
        
        if self.type == 'train':
            gt_mask = observed_mask
        else:
            if self.generation:
                gt_mask = observed_mask
            else:
                gt_mask = self.gt_masks[org_index]
        
        gt_mask = gt_mask.reshape((len(gt_mask), 1))

        if self.head_type == 'delta_T_world_CPF':
            head_condition = self.dataset[npy_file]['delta_T_world_CPF'][start:end]
            head_condition = head_condition.reshape((len(head_condition), 12))
            assert len(head_condition) == 150
        elif self.head_type == 'Rotation':
            head_condition = self.dataset[npy_file]['delta_T_world_CPF'][start:end]
            head_condition = head_condition[:, :3, :3]
            head_condition = head_condition.reshape((len(head_condition), 9))        
        elif self.head_type == 'Translation':
            head_condition = self.dataset[npy_file]['delta_T_world_CPF'][start:end]
            head_condition = head_condition[:, :3, -1]
            head_condition = head_condition.reshape((len(head_condition), 3))           
        elif self.head_type == 'T_world_CPF':
            head_condition = self.dataset[npy_file]['T_world_CPF'][start:end]
            head_condition = head_condition.reshape((len(head_condition), 12))
        elif self.head_type == 'mix':
            head_condition1 = self.dataset[npy_file]['T_world_CPF'][start:end]
            head_condition2 = self.dataset[npy_file]['delta_T_world_CPF'][start:end]
            head_condition1 = head_condition1.reshape((len(head_condition1), 12))
            head_condition2 = head_condition2.reshape((len(head_condition2), 12))
            head_condition = np.concatenate((head_condition1, head_condition2), axis=-1)
            
        if self.lwrist_type == 'T_CPF_lwrists':
            lwrist_condition = self.dataset[npy_file]['T_CPF_lwrists'][start:end]
            lwrist_condition = lwrist_condition.reshape((len(lwrist_condition), 12))
        elif self.lwrist_type == 'delta_T_CPF_lwrists':
            lwrist_condition = self.dataset[npy_file]['delta_T_CPF_lwrists'][start:end]
            lwrist_condition = lwrist_condition.reshape((len(lwrist_condition), 12))
        elif self.lwrist_type == 'mix':
            lwrist_condition1 = self.dataset[npy_file]['T_CPF_lwrists'][start:end]
            lwrist_condition2 = self.dataset[npy_file]['delta_T_CPF_lwrists'][start:end]
            lwrist_condition1 = lwrist_condition1.reshape((len(lwrist_condition1), 12))
            lwrist_condition2 = lwrist_condition2.reshape((len(lwrist_condition2), 12))
            lwrist_condition = np.concatenate((lwrist_condition1, lwrist_condition2), axis=-1)
        elif self.lwrist_type == 'Rotation':
            lwrist_condition = self.dataset[npy_file]['delta_T_CPF_lwrists'][start:end]
            lwrist_condition = lwrist_condition[:, :3, :3]
            lwrist_condition = lwrist_condition.reshape((len(lwrist_condition), 9))
        elif self.lwrist_type == 'Translation':
            lwrist_condition = self.dataset[npy_file]['delta_T_CPF_lwrists'][start:end]
            lwrist_condition = lwrist_condition[:, :3, -1]
            lwrist_condition = lwrist_condition.reshape((len(lwrist_condition), 3))
            
        if self.rwrist_type == 'T_CPF_rwrists':
            rwrist_condition = self.dataset[npy_file]['T_CPF_rwrists'][start:end]
            rwrist_condition = rwrist_condition.reshape((len(rwrist_condition), 12))
        elif self.rwrist_type == 'delta_T_CPF_rwrists':
            rwrist_condition = self.dataset[npy_file]['delta_T_CPF_rwrists'][start:end]
            rwrist_condition = rwrist_condition.reshape((len(rwrist_condition), 12))
        elif self.rwrist_type == 'mix':
            rwrist_condition1 = self.dataset[npy_file]['T_CPF_rwrists'][start:end]
            rwrist_condition2 = self.dataset[npy_file]['delta_T_CPF_rwrists'][start:end]
            rwrist_condition1 = rwrist_condition1.reshape((len(rwrist_condition1), 12))
            rwrist_condition2 = rwrist_condition2.reshape((len(rwrist_condition2), 12))
            rwrist_condition = np.concatenate((rwrist_condition1, rwrist_condition2), axis=-1)
        elif self.rwrist_type == 'Rotation':
            rwrist_condition = self.dataset[npy_file]['delta_T_CPF_rwrists'][start:end]
            rwrist_condition = rwrist_condition[:, :3, :3]
            rwrist_condition = rwrist_condition.reshape((len(rwrist_condition), 9))
        elif self.rwrist_type == 'Translation':
            rwrist_condition = self.dataset[npy_file]['delta_T_CPF_rwrists'][start:end]
            rwrist_condition = rwrist_condition[:, :3, -1]
            rwrist_condition = rwrist_condition.reshape((len(rwrist_condition), 3))
            


        s = {
            "observed_data": gaze_sequence,
            "observed_mask": observed_mask,
            "gt_mask": gt_mask,
            "timepoints": np.arange(len(gaze_sequence)),
        }

        if self.head_type is not None:
            s = {
            "observed_data": gaze_sequence,
            "observed_mask": observed_mask,
            "gt_mask": gt_mask,
            "timepoints": np.arange(len(gaze_sequence)),
            'head_condition': head_condition
        }
        
        if self.lwrist_type is not None and self.head_type is not None:
            s = {
            "observed_data": gaze_sequence,
            "observed_mask": observed_mask,
            "gt_mask": gt_mask,
            "timepoints": np.arange(len(gaze_sequence)),
            'head_condition': head_condition,
            'lwrist_condition': lwrist_condition}
            
        if self.rwrist_type is not None and self.head_type is not None:
            s = {
            "observed_data": gaze_sequence,
            "observed_mask": observed_mask,
            "gt_mask": gt_mask,
            "timepoints": np.arange(len(gaze_sequence)),
            'head_condition': head_condition,
            'rwrist_condition': rwrist_condition}
        
        if self.lwrist_type is not None and self.rwrist_type is not None and self.head_type is not None:
            s = {
            "observed_data": gaze_sequence,
            "observed_mask": observed_mask,
            "gt_mask": gt_mask,
            "timepoints": np.arange(len(gaze_sequence)),
            'head_condition': head_condition,
            'lwrist_condition': lwrist_condition,
            'rwrist_condition': rwrist_condition}
        
        return s

    def __len__(self):
        return len(self.dataset_split)


def get_dataloader(batch_size=32, missing_ratio=0.9, gaze_type = 'vector', head_type = None):

    # only to obtain total length of dataset
    

    train_dataset = Nymeria_Dataset(
        type="train", missing_ratio=missing_ratio, gaze_type=gaze_type, head_type=head_type
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_dataset = Nymeria_Dataset(
        type="val", missing_ratio=missing_ratio, gaze_type=gaze_type, head_type=head_type
    )
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, valid_loader #, test_loader

def get_dataloader_wrist(batch_size=32, missing_ratio=0.9, gaze_type = 'vector', head_type = None, lwrist_type = None, rwrist_type = None):

    # only to obtain total length of dataset
    

    train_dataset = Nymeria_Dataset(
        data_path='./datasets/nymeria_wrist/wrist_gaze_head_nymeria.npy', dataset_split_path= './datasets/nymeria_wrist/wrist_dataset_split.npy', type="train", missing_ratio=missing_ratio,  gaze_type=gaze_type, head_type=head_type, lwrist_type=lwrist_type, rwrist_type=rwrist_type, val_mask_path = "./datasets/nymeria_wrist/val_missing_ratio_gt_masks_wrist.npy", test_mask_path='./datasets/nymeria_wrist/test_missing_ratio_gt_masks_wrist.npy'
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_dataset = Nymeria_Dataset(
        data_path='./datasets/nymeria_wrist/wrist_gaze_head_nymeria.npy', dataset_split_path= './datasets/nymeria_wrist/wrist_dataset_split.npy', type="val", missing_ratio=missing_ratio,  gaze_type=gaze_type, head_type=head_type, lwrist_type=lwrist_type, rwrist_type=rwrist_type, val_mask_path = "./datasets/nymeria_wrist/val_missing_ratio_gt_masks_wrist.npy", test_mask_path='./datasets/nymeria_wrist/test_missing_ratio_gt_masks_wrist.npy'
    )
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, valid_loader #, test_loader



