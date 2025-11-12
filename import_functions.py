import os
import sys
import datetime
import warnings
import time
import h5py
import numpy as np 

#import hdf5 functions

def list_hdf5_files(directory_path):
    return [
        file_name
        for file_name in os.listdir(directory_path)
        if file_name.endswith(".hdf5")
    ]

def list_datasets(hdf5_file):
    with h5py.File(hdf5_file, "r") as file:
        def visit_func(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(name) 
        
        file.visititems(visit_func) 

def import_hdf5_dataset(file_path, dataset_name):
    with h5py.File(file_path, "r") as hf:
        data_array = np.array(hf[dataset_name])
    return data_array

