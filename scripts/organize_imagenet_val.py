#!/usr/bin/env python3
"""
Script to organize ImageNet validation dataset into class subdirectories.
This is required for torchvision.datasets.ImageNet to work properly.
"""

import os
import shutil
from scipy.io import loadmat
import numpy as np

def organize_imagenet_validation():
    # Paths
    data_dir = "/data/euodia/data"
    val_dir = os.path.join(data_dir, "val")
    meta_file = os.path.join(data_dir, "ILSVRC2012_devkit_t12", "data", "meta.mat")
    val_labels_file = os.path.join(data_dir, "ILSVRC2012_devkit_t12", "data", "ILSVRC2012_validation_ground_truth.txt")
    
    # Create organized validation directory
    val_organized_dir = os.path.join(data_dir, "val_organized")
    
    if os.path.exists(val_organized_dir):
        print(f"Organized validation directory already exists: {val_organized_dir}")
        return val_organized_dir
    
    os.makedirs(val_organized_dir, exist_ok=True)
    
    # Load metadata to get synset names
    print("Loading metadata...")
    meta = loadmat(meta_file, squeeze_me=True)
    synsets = meta['synsets']
    
    # Create mapping from class index (1-based) to synset name
    class_to_synset = {}
    for i, synset in enumerate(synsets):
        # synset is a structured array with fields including 'WNID'
        synset_id = synset['WNID']
        class_idx = synset['ILSVRC2012_ID']  # 1-based index
        class_to_synset[class_idx] = synset_id
    
    # Load validation labels (1-based)
    print("Loading validation labels...")
    with open(val_labels_file, 'r') as f:
        val_labels = [int(line.strip()) for line in f]
    
    # Get list of validation images
    val_images = sorted([f for f in os.listdir(val_dir) if f.endswith('.JPEG')])
    
    print(f"Found {len(val_images)} validation images")
    print(f"Found {len(val_labels)} validation labels")
    
    if len(val_images) != len(val_labels):
        raise ValueError(f"Mismatch: {len(val_images)} images vs {len(val_labels)} labels")
    
    # Create class directories and move images
    print("Organizing validation images...")
    for i, (image_name, class_idx) in enumerate(zip(val_images, val_labels)):
        if i % 5000 == 0:
            print(f"Processed {i}/{len(val_images)} images...")
        
        synset_id = class_to_synset[class_idx]
        class_dir = os.path.join(val_organized_dir, synset_id)
        os.makedirs(class_dir, exist_ok=True)
        
        src_path = os.path.join(val_dir, image_name)
        dst_path = os.path.join(class_dir, image_name)
        
        # Copy instead of move to preserve original
        shutil.copy2(src_path, dst_path)
    
    print(f"Validation dataset organized in: {val_organized_dir}")
    return val_organized_dir

if __name__ == "__main__":
    organize_imagenet_validation()
