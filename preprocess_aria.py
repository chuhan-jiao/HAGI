

from projectaria_tools.core import data_provider, mps
from projectaria_tools.core.data_provider import VrsDataProvider
from projectaria_tools.core.mps import (
    ClosedLoopTrajectoryPose,
    MpsDataPathsProvider,
    MpsDataProvider,
)

from projectaria_tools.core.sensor_data import (
    ImageData,
    ImageDataRecord,
    TimeDomain,
    TimeQueryOptions,
)
from projectaria_tools.core.stream_id import StreamId
from projectaria_tools.core import data_provider, mps
from projectaria_tools.core.mps.utils import (
    filter_points_from_confidence,
    get_gaze_vector_reprojection,
    get_nearest_eye_gaze,
    get_nearest_pose,
)
from projectaria_tools.core.stream_id import StreamId
from projectaria_tools.core.sophus import SE3
import sys
from pathlib import Path
import torch


import re
import click
import rerun as rr
from loguru import logger
from pathlib import Path

import pickle 

import numpy as np
import os

from tqdm import tqdm

    
    



def preprocess(data_dir: str = data_dir, sample_fps = 30, use_personalized_gaze = True, ignore_ns: int = 1e9):
            
    print(f"Processing folder: {data_dir}")
            
    vrs_file_path = os.path.join(data_dir, 'recording.vrs')
    assert os.path.exists(vrs_file_path), "We are not finding the required vrs file"

    vrs_data_provider = data_provider.create_vrs_data_provider(vrs_file_path)
    assert vrs_data_provider, "Couldn't create data vrs_data_provider from vrs file"
            
    #store dynamic data
    device_calibration = vrs_data_provider.get_device_calibration()
    T_device_CPF = device_calibration.get_transform_device_cpf()
            
            
    rgb_stream_id = StreamId("214-1")
    slam_left_stream_id = StreamId("1201-1")
    slam_right_stream_id = StreamId("1201-2")
    imu_right_stream_id = StreamId("1202-1")
    imu_left_stream_id = StreamId("1202-2")
   
    # Configure option for data retrieval
    time_domain = TimeDomain.DEVICE_TIME  # query data based on host time
    option = TimeQueryOptions.CLOSEST # get data whose time [in TimeDomain] is CLOSEST to query time
        
            
    t_ns_start = vrs_data_provider.get_first_time_ns(imu_left_stream_id, time_domain)
    t_ns_end = vrs_data_provider.get_last_time_ns(imu_left_stream_id, time_domain)
    duration = (t_ns_end - t_ns_start) / 1.0e9
    print(duration)
    assert t_ns_start < t_ns_end, f"invalid time span {t_ns_start= }us, {t_ns_end= }us"
            
    t_ns_start += ignore_ns
    t_ns_start = int(t_ns_start)
    t_ns_end -= ignore_ns
    t_ns_end = int(t_ns_end)
            
    dt: int = int(1e9 / sample_fps)
            
    ## Configure the MpsDataProvider (interface used to retrieve Trajectory data)
    mps_data_paths_provider = mps.MpsDataPathsProvider(os.path.join(subfolder_path, 'mps'))
    mps_data_paths = mps_data_paths_provider.get_data_paths()
    mps_data_provider = mps.MpsDataProvider(mps_data_paths)
    assert mps_data_provider.has_personalized_eyegaze(), "The sequence does not have personalized Eye Gaze data"
            
    pitch_yaw = []
    T_world_CPF_absolute = []
    total_seconds = []
    for idx, t_ns in tqdm(enumerate(range(t_ns_start, t_ns_end, dt))):
                
        aria_pose = mps_data_provider.get_closed_loop_pose(t_ns, TimeQueryOptions.CLOSEST)
        t_diff = aria_pose.tracking_timestamp.total_seconds() * 1e9 - t_ns
        print(f"time difference for pose query {t_diff/1e6} ms")
                
        total_seconds.append(aria_pose.tracking_timestamp.total_seconds())
                
        T_W_D = aria_pose.transform_world_device
                
                
        T_world_CPF = T_W_D @ T_device_CPF
                
        p_gaze = mps_data_provider.get_personalized_eyegaze(t_ns, TimeQueryOptions.CLOSEST)
        t_diff = p_gaze.tracking_timestamp.total_seconds() * 1e9 - t_ns
        print(f"time difference for gaze query {t_diff/1e6} ms")
        pitch_yaw.append([p_gaze.pitch, p_gaze.yaw])
           
                                
        T_world_CPF_absolute.append(T_world_CPF.to_matrix3x4())
            
    T_cpf_tm1_cpf_t = []

    for i in range(len(T_world_CPF_absolute) - 1):
        delta = SE3.from_matrix3x4(T_world_CPF_absolute[i]).inverse() @ SE3.from_matrix3x4(T_world_CPF_absolute[i+1])
        T_cpf_tm1_cpf_t.append(delta.to_matrix3x4())

    T_cpf_tm1_cpf_t = np.array(T_cpf_tm1_cpf_t)        
    preprocessed_data = {'pitch_yaw': np.array(pitch_yaw), 'T_world_CPF':np.array(T_world_CPF_absolute), 'delta_T_world_CPF': T_cpf_tm1_cpf_t}                
            
            
    return preprocessed_data
            

            
           

