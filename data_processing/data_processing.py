import os
import random
import sys
from typing import List, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import transforms

from config import DATA_DIR, MODEL_DIR
from data_processing.custom_dataset import IndexCIFAR10, IndexCIFAR100, IndexCINIC10, \
    IndexCIFAR100Coarse, IndexImageNet, IndexMNIST, IndexRESISC45
# from data_processing.ffcv_utils import get_ffcv_loader, prepare_ffcv_datasets

# FFCV imports (conditional to avoid import errors if not installed)
try:
    from data_processing.ffcv_utils import get_ffcv_loader, prepare_ffcv_datasets
    FFCV_AVAILABLE = True
except ImportError:
    FFCV_AVAILABLE = False
    print("FFCV not available, falling back to standard PyTorch DataLoader")

def _safe_dataset_len(dataset: Dataset) -> int:
    """Safely get dataset length with fallback for datasets that don't implement __len__."""
    try:
        if hasattr(dataset, '__len__'):
            return dataset.__len__()
        else:
            return 50000  # Default fallback for CIFAR datasets
    except (TypeError, AttributeError):
        return 50000  # Default fallback

def prepare_transform(dataset_name: str, arch: str, augment: bool = False, mirror_all: bool = False):
    """
    Prepare transforms for a given dataset and architecture.

    Args:
        dataset_name (str): Name of the dataset
        arch (str): Model architecture
        augment (bool, optional): Whether to use data augmentation. Defaults to False.

    Returns:
        transforms.Compose: Composed transform for the dataset

    Raises:
        NotImplementedError: If the dataset is not supported
    """

    print(f"Augment: {augment}, Mirror all: {mirror_all}")

    if augment and mirror_all:
        raise ValueError("Both augment and mirror_all are set to True. Only one should be set at a time")

    # MNIST Transforms
    if dataset_name == "MNIST":
        mean = (0.1307, 0.1307, 0.1307)
        std = (0.3081, 0.3081, 0.3081)

        if augment:
            return transforms.Compose([
                transforms.Pad(2),
                transforms.Grayscale(num_output_channels=3),
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(32, padding=4),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        elif mirror_all:
            return transforms.Compose([
                transforms.Pad(2),
                transforms.Grayscale(num_output_channels=3),
                transforms.RandomHorizontalFlip(1),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        return transforms.Compose([
            transforms.Pad(2),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    # CIFAR10 Transforms
    if dataset_name == "CIFAR10":
        # Specific transforms for ResNet architectures
        # if 'rn' in arch or 'resnet' in arch:
        mean = torch.tensor([0.49154913, 0.4821251, 0.44642678], dtype=torch.float32)
        std = torch.tensor([0.24703223, 0.24348513, 0.26158784], dtype=torch.float32)

        if "vit" in arch:
            if augment:
                return transforms.Compose([
                    # transforms.RandomCrop(size=(32, 32), padding=4),
                    transforms.Resize((224, 224)),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomCrop(size=(224, 224), padding=4),
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std),
                ])
            elif mirror_all:
                return transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.RandomHorizontalFlip(1),
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std),
                ])

            return transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])

        if augment:
            return transforms.Compose([
                # transforms.RandomCrop(size=(32, 32), padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(size=(32, 32), padding=4),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        elif mirror_all:
            return transforms.Compose([
                transforms.RandomHorizontalFlip(1),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])

        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

        # if "vgg" in arch:
        #     return transforms.Compose([
        #         transforms.ToTensor(),
        #         transforms.Resize((224,224)),
        #         transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        #     ])


        # Basic transform for other architectures


    # CINIC10 Transforms
    if dataset_name == "CINIC10":
        mean = (0.47889522, 0.47227842, 0.43047404)
        std = (0.24205776, 0.23828046, 0.25874835)
        if augment:
            return transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(32, padding=4),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        elif mirror_all:
            return transforms.Compose([
                transforms.RandomHorizontalFlip(1),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    # CIFAR100 Transforms
    elif dataset_name in ["CIFAR100", "CIFAR100Coarse"]:
        if augment:
            return transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(32, padding=4),
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
            ])
        elif mirror_all:
            return transforms.Compose([
                transforms.RandomHorizontalFlip(1),
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
            ])
        # Basic transform
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ])

    # RESISC45 Transform
    elif dataset_name == "RESISC45":
        return transforms.Compose([
            transforms.Resize(256),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    elif dataset_name == "ImageNet":
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)
        
        if augment:
            return transforms.Compose([
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        elif mirror_all:
            return transforms.Compose([
                transforms.RandomHorizontalFlip(1),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])

        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    # Unsupported dataset
    raise NotImplementedError(f'Dataset {dataset_name} is not supported')

def get_trainset(dataset_name: str, transform: transforms.Compose) -> Dataset:
    if dataset_name == 'CIFAR10':
        dataset = IndexCIFAR10(root=DATA_DIR, train=True, transform=transform, download=True)
    elif dataset_name == 'CIFAR100':
        dataset = IndexCIFAR100(root=DATA_DIR, train=True, transform=transform, download=True)
    elif dataset_name == 'CINIC10':
        dataset = IndexCINIC10(root=DATA_DIR, partition='train', transform=transform)
    elif dataset_name == 'CIFAR100Coarse':
        dataset = IndexCIFAR100Coarse(root=DATA_DIR, train=True, transform=transform, download=True)
    elif dataset_name == 'RESISC45':
        dataset = IndexRESISC45(root=DATA_DIR, split='train_val', transforms=transform)
    elif dataset_name == 'MNIST':
        dataset = IndexMNIST(root=DATA_DIR, train=True, transform=transform, download=True)
    elif dataset_name == 'ImageNet':
        dataset = IndexImageNet(root=DATA_DIR, split='train', transform=transform)
    else:
        raise NotImplementedError(f"Trainset '{dataset_name}' is not supported")
    return dataset

def get_testset(dataset_name: str, transform: transforms.Compose) -> Dataset:
    if dataset_name == 'CIFAR10':
        testset = IndexCIFAR10(root=DATA_DIR, train=False, transform=transform, download=True)
    elif dataset_name == 'CIFAR100':
        testset = IndexCIFAR100(root=DATA_DIR, train=False, transform=transform, download=True)
    elif dataset_name == 'CINIC10':
        testset = IndexCINIC10(root=DATA_DIR, partition='test', transform=transform)
    elif dataset_name == 'CIFAR100Coarse':
        testset = IndexCIFAR100Coarse(root=DATA_DIR, train=False, transform=transform, download=True)
    elif dataset_name == 'RESISC45':
        testset = IndexRESISC45(root=DATA_DIR, split='test', transforms=transform)
    elif dataset_name == 'MNIST':
        testset = IndexMNIST(root=DATA_DIR, train=False, transform=transform, download=True)
    elif dataset_name == 'ImageNet':
        testset = IndexImageNet(root=DATA_DIR, split='val', transform=transform)
    else:
        raise NotImplementedError(f"Testset '{dataset_name}' is not supported")
    return testset

def get_no_shuffle_train_loader(
        dataset: str,
        arch: str,
        batch_size: int = 100,
        num_workers: int = 12,
        mirror_all: bool = False,
        use_ffcv: bool = False,
        args = None
        ) -> DataLoader:
    
    if use_ffcv and FFCV_AVAILABLE:
        # Use FFCV loader
        return get_ffcv_loader(
            dataset_name=dataset,
            split='train',
            arch=arch,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            augment=False,
            mirror_all=mirror_all, 
            args=args
        )
    else:
        # Use standard PyTorch loader
        transform = prepare_transform(dataset, arch, mirror_all=mirror_all)
        attackset = get_trainset(dataset, transform)
        return DataLoader(attackset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

def prepare_ffcv_loaders(dataset, args, num_classes):
    select_indices = get_train_indices(args, dataset, num_classes)
    device = "cuda" + args.gpu if torch.cuda.is_available() and hasattr(args, 'gpu') and args.gpu else "cuda" if torch.cuda.is_available() else "cpu"
        
    # FFCV trainloader with subset indices
    trainloader = get_ffcv_loader(
        dataset_name=args.dataset,
        split='train', 
        arch=args.arch,
        batch_size=args.batchsize,
        num_workers=args.ffcv_workers,
        shuffle=True,
        augment=args.augment if hasattr(args, 'augment') else False,
        indices=select_indices,
        device=device,
        args=args
    )
    
    # Store indices on the loader for compatibility
    trainloader.trained_indices = select_indices
    
    # FFCV plainloader (no augmentation, no shuffle, all indices)
    plainloader = get_ffcv_loader(
        dataset_name=args.dataset,
        split='train',
        arch=args.arch, 
        batch_size=args.batchsize,
        num_workers=args.ffcv_workers,
        shuffle=False,
        augment=False,
        device=device,
        args=args
    )
    
    # FFCV testloader
    testloader = get_ffcv_loader(
        dataset_name=args.dataset,
        split='test',
        arch=args.arch,
        batch_size=args.batchsize,
        num_workers=args.ffcv_workers,
        shuffle=False,
        augment=False,
        device=device,
        args=args
    )
    
    return trainloader, plainloader, testloader

def prepare_loaders(dataset: Dataset, plain_dataset: Dataset, testset: Dataset, num_classes: int, args) -> Tuple[DataLoader, DataLoader, DataLoader]:
    
    select_indices = get_train_indices(args, dataset, num_classes)
    
   
    # Use standard PyTorch loaders (existing code)
    trainset = Subset(dataset, select_indices)

    workers = 8  # Reduced from 18 to avoid overhead

    trainloader = DataLoader(trainset, batch_size=args.batchsize, shuffle=True, num_workers=workers, pin_memory=True)
    plainloader = DataLoader(plain_dataset, batch_size=args.batchsize, shuffle=False, num_workers=workers, pin_memory=True)
    testloader  = DataLoader(testset, batch_size=args.batchsize, shuffle=True, num_workers=workers, pin_memory=True)
    return trainloader, plainloader, testloader

def get_train_indices(args, dataset: Dataset, num_classes: int) -> List[int]:
    ## Some special sampling
    if args.shadow_count is not None:
        try:
            dataset_len = len(dataset)
        except (TypeError, AttributeError):
            # Fallback if dataset doesn't implement __len__
            dataset_len = 50000  # Default for CIFAR datasets
        all_indices = [i for i in range(dataset_len)]

        select_indices = [[] for _ in range(args.shadow_count)]
        for i in all_indices:
            chosen_shadow_models = np.random.choice(args.shadow_count, args.shadow_count // 2, replace=False)
            for model_idx in chosen_shadow_models:
                select_indices[model_idx].append(i)

        select_indices = select_indices[args.shadow_id]

    ## Copy what's there
    elif args.dual:
        target_trained_on_path = os.path.join(MODEL_DIR, args.exp_id, 'target_trained_on')
        target_path = os.path.join(MODEL_DIR, args.exp_id, 'target')
        if os.path.exists(target_trained_on_path):
            select_indices = torch.load(target_trained_on_path)
        elif os.path.exists(target_path):
            saved = torch.load(target_path, 'cpu')
            select_indices = saved['trained_on_indices']
        else:
            raise FileNotFoundError('Could not find target trainset to train this dual')

    ## For a target model
    elif args.track_computed_loss or args.track_free_loss:
        if args.balanced_sampling:
            # Optimized: use direct access to targets instead of iterating through dataset
            class_indices = {i: [] for i in range(num_classes)}
            
            # Get targets efficiently from the dataset
            if hasattr(dataset, 'targets'):
                targets = dataset.targets
                if hasattr(targets, 'numpy'):  # Convert tensor to numpy if needed
                    targets = targets.numpy()
            elif hasattr(dataset, 'data') and hasattr(dataset.data, 'targets'):
                targets = dataset.data.targets
            else:
                # Fallback to slow iteration if no direct access
                print("Warning: Using slow iteration method for balanced sampling")
                for _, label, idx in dataset:
                    class_indices[label].append(idx)
                targets = None
                
            if targets is not None:
                for idx, label in enumerate(targets):
                    class_indices[int(label)].append(idx)

            try:
                dataset_len = len(dataset)
            except (TypeError, AttributeError):
                dataset_len = 50000  # Default fallback
            samples_per_class = (dataset_len // num_classes) // 2
            select_indices = []
            for idxs in class_indices.values():
                if len(idxs) >= samples_per_class:
                    select_indices.extend(np.random.choice(idxs, samples_per_class, replace=False))
                else:
                    print(f"Warning: Not enough samples in class, using all {len(idxs)} samples")
                    select_indices.extend(idxs)

        else:
            print("Not using balanced sampling")
            try:
                dataset_len = len(dataset)
            except (TypeError, AttributeError):
                dataset_len = 50000  # Default fallback
            select_indices, _other_indices = train_test_split(list(range(dataset_len)), test_size=dataset_len // 2,
                                                              random_state=args.seed)

        os.makedirs(os.path.join(MODEL_DIR, args.exp_id), exist_ok=True)
        target_trained_on_path = os.path.join(MODEL_DIR, args.exp_id, 'target_trained_on')
        if os.path.exists(target_trained_on_path):
            print("TRAINING NEW TARGET - WILL NOT OVERWRITE TARGET_TRAINED_ON", file=sys.stderr)
        while os.path.exists(target_trained_on_path):
            target_trained_on_path += '_'
        torch.save(select_indices, target_trained_on_path)

    # Create new set
    elif args.balanced_sampling:  ## TODO: remove option as this is default, but shadow models have their own thing -- make this clear
        # Optimized: use direct access to targets instead of iterating through dataset
        class_indices = {i: [] for i in range(num_classes)}
        
        # Get targets efficiently from the dataset
        if hasattr(dataset, 'targets'):
            targets = dataset.targets
            if hasattr(targets, 'numpy'):  # Convert tensor to numpy if needed
                targets = targets.numpy()
        elif hasattr(dataset, 'data') and hasattr(dataset.data, 'targets'):
            targets = dataset.data.targets
        else:
            # Fallback to slow iteration if no direct access
            print("Warning: Using slow iteration method for balanced sampling")
            for _, label, idx in dataset:
                class_indices[label].append(idx)
            targets = None
            
        if targets is not None:
            for idx, label in enumerate(targets):
                class_indices[int(label)].append(idx)

        try:
            dataset_len = len(dataset)
        except (TypeError, AttributeError):
            dataset_len = 50000  # Default fallback
        samples_per_class = (dataset_len // num_classes) // 2
        select_indices = []
        for idxs in class_indices.values():
            if len(idxs) >= samples_per_class:
                select_indices.extend(np.random.choice(idxs, samples_per_class, replace=False))
            else:
                print(f"Warning: Not enough samples in class, using all {len(idxs)} samples")
                select_indices.extend(idxs)

    else:
        raise NotImplementedError('Unknown training mode.')

    return select_indices

def get_num_classes(dataset_name: str) -> int:
    if dataset_name == 'CIFAR10':
        num_classes = 10
    elif dataset_name == 'CIFAR100':
        num_classes = 100
    elif dataset_name == 'CINIC10':
        num_classes = 10
    elif dataset_name == 'CIFAR100Coarse':
        num_classes = 20
    elif dataset_name == 'RESISC45':
        num_classes = 45
    elif dataset_name == 'MNIST':
        num_classes = 10
    elif dataset_name == 'ImageNet':
        num_classes = 1000
    else:
        raise NotImplementedError(f'Dataset {dataset_name} is not supported.')

    return num_classes