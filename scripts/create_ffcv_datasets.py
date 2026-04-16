#!/usr/bin/env python3
"""
Script to create FFCV datasets for all supported datasets.
Run this script before using the --use_ffcv flag in training.
"""

import argparse
import sys
import os

# Add parent directory to path to import from data_processing
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_processing.ffcv_utils import prepare_ffcv_datasets

def main():
    parser = argparse.ArgumentParser(description='Create FFCV datasets for fast data loading')
    parser.add_argument('--dataset', type=str, choices=['CIFAR10', 'CIFAR100', 'CINIC10', 'CIFAR100Coarse'], 
                       help='Dataset to create FFCV files for. If not specified, creates for all datasets.')
    parser.add_argument('--overwrite', action='store_true', 
                       help='Overwrite existing .beton files')
    
    args = parser.parse_args()
    
    if args.dataset:
        datasets = [args.dataset]
    else:
        datasets = ['CIFAR10', 'CIFAR100', 'CINIC10', 'CIFAR100Coarse']
    
    print("Creating FFCV datasets...")
    print(f"Datasets to process: {datasets}")
    print(f"Overwrite existing: {args.overwrite}")
    print()
    
    for dataset in datasets:
        try:
            print(f"Processing {dataset}...")
            prepare_ffcv_datasets(dataset, overwrite=args.overwrite)
            print(f"✓ {dataset} completed successfully")
        except Exception as e:
            print(f"✗ Error processing {dataset}: {e}")
        print()
    
    print("FFCV dataset creation completed!")
    print("\nTo use FFCV in training, add the --use_ffcv flag to your training command:")
    print("python main.py --dataset CIFAR10 --use_ffcv --arch simple_convnet")

if __name__ == '__main__':
    main() 