import os
import numpy as np
import torch
from typing import List, Tuple, Optional, Dict, Any
import multiprocessing
import functools

import torchvision
from ffcv import DatasetWriter, Loader
from ffcv.fields import RGBImageField, IntField
from ffcv.transforms import ToTensor, ToDevice, ToTorchImage, Convert, RandomHorizontalFlip
from ffcv.fields.decoders import IntDecoder, SimpleRGBImageDecoder, CenterCropRGBImageDecoder
from ffcv.transforms.common import Squeeze
from ffcv.loader import OrderOption
from ffcv.memory_managers import OSCacheManager
from torchvision import transforms
from ffcv.transforms import RandomTranslate, RandomResizedCrop, Cutout, NormalizeImage

from config import DATA_DIR
from data_processing.custom_dataset import IndexCIFAR10, IndexCIFAR100, IndexCINIC10, IndexCIFAR100Coarse

# Cache for dataset normalization parameters
DATASET_STATS = {
    ## Adjusted for uint8 images as expected from FFCV
    "CIFAR10": {
        "mean": np.array([125.307, 122.961, 113.8575]),
        "std": np.array([51.5865, 50.847, 51.255])
    },
    # "CINIC10": {
    #     "mean": np.array([0.47889522, 0.47227842, 0.43047404]),
    #     "std": np.array([0.24205776, 0.23828046, 0.25874835])
    # },
    # "CIFAR100": {
    #     "mean": np.array([0.5071, 0.4867, 0.4408]),
    #     "std": np.array([0.2675, 0.2565, 0.2761])
    # },
    # "CIFAR100Coarse": {
    #     "mean": np.array([0.5071, 0.4867, 0.4408]),
    #     "std": np.array([0.2675, 0.2565, 0.2761])
    # }
}

# Cache for transform pipelines


def create_ffcv_dataset(dataset_name: str, split: str = 'train', overwrite: bool = False, 
                       num_workers: Optional[int] = 16):
    """
    Create FFCV dataset (.beton file) from torchvision dataset.
    
    Args:
        dataset_name (str): Name of the dataset ('CIFAR10', 'CIFAR100', 'CINIC10', 'CIFAR100Coarse')
        split (str): 'train' or 'test'
        overwrite (bool): Whether to overwrite existing .beton files
        num_workers (int): Number of workers for dataset writing (defaults to CPU count)
    """
    # Define output path
    beton_path = os.path.join(DATA_DIR, 'ffcv_datasets', f'{dataset_name}_{split}.beton')
    
    if os.path.exists(beton_path) and not overwrite:
        return beton_path
    
    os.makedirs(os.path.dirname(beton_path), exist_ok=True)
    
    # Set default number of workers if not specified
    # if num_workers is None:
    #     num_workers = min(multiprocessing.cpu_count(), 16)  # Increased for faster writing
    
    # Load the original dataset without transforms (we'll apply them in FFCV)
    if dataset_name == 'CIFAR10':
        dataset = IndexCIFAR10(root=DATA_DIR, train=(split == 'train'), transform=None, download=True)
    elif dataset_name == 'CIFAR100':
        dataset = IndexCIFAR100(root=DATA_DIR, train=(split == 'train'), transform=None, download=True)
    elif dataset_name == 'CINIC10':
        partition = 'train' if split == 'train' else 'test'
        dataset = IndexCINIC10(root=DATA_DIR, partition=partition, transform=None)
    elif dataset_name == 'CIFAR100Coarse':
        dataset = IndexCIFAR100Coarse(root=DATA_DIR, train=(split == 'train'), transform=None, download=True)
    else:
        raise NotImplementedError(f'Dataset {dataset_name} is not supported for FFCV')
    
    # Optimize RGBImageField settings for better compression and faster loading
    # Use 'raw' for faster writing, lower compression_level for speed
    writer = DatasetWriter(
        beton_path, 
        {
            'image': RGBImageField(write_mode='raw'),
            'label': IntField(),
            'index': IntField()
        },
        num_workers=num_workers
    )
    
    print(f"Creating FFCV dataset for {dataset_name} {split} split...")
    
    # Write the dataset with multiple workers
    writer.from_indexed_dataset(dataset)
    
    return beton_path


def get_ffcv_transforms(dataset_name: str, arch: str, augment: bool = False, 
                       mirror_all: bool = False, device: str = 'cuda'):
    """
    Get optimized FFCV transforms.
    
    Args:
        dataset_name (str): Name of the dataset
        arch (str): Model architecture
        augment (bool): Whether to use data augmentation
        mirror_all (bool): Whether to mirror all images
        device (str): Device to transfer tensors to
    
    Returns:
        List of FFCV transforms
    """
    
    
    if augment and mirror_all:
        raise ValueError("Both augment and mirror_all are set to True. Only one should be set at a time")
    
    # Use faster decoder - CenterCropRGBImageDecoder is faster for fixed-size images
    transforms_list = [SimpleRGBImageDecoder()]
    # transforms_list = [CenterCropRGBImageDecoder((32, 32), ratio=1.0)]
    
    # Get dataset stats from cache
    if dataset_name not in DATASET_STATS:
        raise NotImplementedError(f'Dataset {dataset_name} is not supported for FFCV')
    
    mean = DATASET_STATS[dataset_name]["mean"]
    std = DATASET_STATS[dataset_name]["std"]
    
    # Apply augmentations if needed
    if augment:
        transforms_list.extend([
            RandomHorizontalFlip(),
            # Use RandomTranslate to simulate RandomCrop(32, padding=4)
            RandomTranslate(padding=4),
            RandomResizedCrop(size=32, scale=(1, 1), ratio=(1, 1)),
            # Cutout(32, tuple(map(int, mean)))
        ])
    elif mirror_all:
        transforms_list.extend([
            RandomHorizontalFlip(flip_prob=1.0)
        ])
    # else:
    #     transforms_list.extend([SimpleRGBImageDecoder()])

    # if "densenet" in arch:
    #     transforms_list.extend([
    #         RandomResizedCrop(size=224),
    #     ])
    
    # Optimized device transfer and normalization - do everything in one go
    device_obj = torch.device(device if torch.cuda.is_available() else 'cpu')
    transforms_list.extend([
        ToTensor(),
        ToDevice(device_obj, non_blocking=True),
        ToTorchImage(),
        Convert(torch.float32),
        # Use FFCV's NormalizeImage instead of torchvision for better performance
        # Convert(torch.float16),
        # torchvision.transforms.Normalize(mean, std)

        torchvision.transforms.Normalize(mean, std)
    ])
    
    return transforms_list


def get_ffcv_loader(dataset_name: str, split: str, arch: str, batch_size: int = 64, 
                   num_workers: int = 16, shuffle: bool = True, augment: bool = False, 
                   mirror_all: bool = False, drop_last: bool = False, indices: Optional[List[int]] = None,
                   device: str = 'cuda', args: Any = None):
    """
    Create optimized FFCV DataLoader.
    
    Args:
        dataset_name (str): Name of the dataset
        split (str): 'train' or 'test' 
        arch (str): Model architecture
        batch_size (int): Batch size
        num_workers (int): Number of workers
        shuffle (bool): Whether to shuffle the data
        augment (bool): Whether to use data augmentation
        mirror_all (bool): Whether to mirror all images
        drop_last (bool): Whether to drop the last incomplete batch
        indices (List[int]): Specific indices to use (for subset training)
        device (str): Device to transfer tensors to
        memory_limit (int): Memory limit for OS cache in bytes (default: 4GB)
    
    Returns:
        FFCV Loader
    """
    # Ensure FFCV dataset exists
    beton_path = create_ffcv_dataset(dataset_name, split, num_workers=args.ffcv_workers)
    
    # Get device object
    device_obj = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    # Get transforms
    transforms_dict = {
        'image': get_ffcv_transforms(dataset_name, arch, augment, mirror_all, device),
        'label': [IntDecoder(), ToTensor(), ToDevice(device_obj, non_blocking=True), Squeeze()],
        'index': [IntDecoder(), ToTensor(), ToDevice(device_obj, non_blocking=True), Squeeze()]
    }
    

    # if split == 'train' and not augment:
    #     batches_ahead = 2
    #     num_workers = 2
    # else:

    # Create optimized loader
    loader = Loader(
        beton_path,
        batch_size=batch_size,
        num_workers=args.ffcv_workers,
        order=OrderOption.RANDOM if shuffle else OrderOption.SEQUENTIAL,
        drop_last=drop_last,
        pipelines=transforms_dict,
        indices=indices,
        # batches_ahead=args.ffcv_batches_ahead,  # Aggressive prefetching for GPU utilization
        custom_fields={'index': IntField()},
        # os_cache=True  # Enable OS caching
    )
    
    return loader


def prepare_ffcv_datasets(dataset_name: str, overwrite: bool = False, num_workers: Optional[int] = None):
    """
    Prepare both train and test FFCV datasets for a given dataset.
    
    Args:
        dataset_name (str): Name of the dataset
        overwrite (bool): Whether to overwrite existing files
        num_workers (int): Number of workers for dataset writing
    """
    # Set default number of workers if not specified
    if num_workers is None:
        num_workers = min(multiprocessing.cpu_count(), 16)  # Increased from 8 to 16
    
    # Create train and test datasets in parallel using ProcessPoolExecutor
    train_path = create_ffcv_dataset(dataset_name, 'train', overwrite, num_workers)
    test_path = create_ffcv_dataset(dataset_name, 'test', overwrite, num_workers)
    
    return train_path, test_path 