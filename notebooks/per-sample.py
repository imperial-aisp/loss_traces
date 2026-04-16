#@title Data loader method

from nanodo import data

import pyarrow.parquet as pq
import pyarrow as pa
import pandas as pd
from typing import List, Union

# Force TensorFlow to CPU-only BEFORE importing - avoids GPU memory conflict with PyTorch
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # Reduce TF logging
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')  # Force TF to CPU only - let PyTorch have the GPUs

import tensorflow_datasets as tfds
# from google.colab import drive
from tqdm import tqdm
import glob
import matplotlib.pyplot as plt
import math
import numpy as np
import pickle
import gc

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from torch.nn import functional as F

# Path where the C4 dataset is stored
c4_path = '/cpg_temp/'

# Configuration
BATCH_SIZE = 128  # Larger batch for better GPU utilization
OUTPUT_DIR = '/cpg_temp/model_level/token_level_losses_batches_pythia'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_parquet_to_dataframe(file_paths: Union[str, List[str]], concat=False) -> pd.DataFrame:
    """Loads Parquet file(s) from CNS into a Pandas DataFrame.

    Args:
        file_paths: A string representing a single file path, a glob pattern
                    for multiple files, or a list of file paths.

    Returns:
        A Pandas DataFrame containing the data from the Parquet file(s).
        Returns an empty DataFrame if no data is loaded or an error occurs.
    """
    if isinstance(file_paths, str):
        file_paths = [file_paths]

    all_tables = []
    for file_path in file_paths:
      try:
        if '*' in file_path:
            for individual_file_path in glob.glob(file_path):
                with open(individual_file_path, 'rb') as f:
                    table = pq.read_table(f)
                    all_tables.append(table)
        else:
            with open(file_path, 'rb') as f:
                table = pq.read_table(f)
                all_tables.append(table)
      except Exception as e:
          print(f"Error loading parquet file(s): {e}")
          continue

    if not all_tables:
        print("No data was loaded.")
        return pd.DataFrame()

    if concat:
      combined_table = pa.concat_tables(all_tables)
      return combined_table.to_pandas()
    else:
      return [table.to_pandas() for table in all_tables]



def load_c4_dataset(num_samples, batch_size=1):
    # Load a small subset of the C4 English dataset
    # Calculate how many batches we need to get exactly num_samples
    num_batches = math.ceil(num_samples / batch_size)
    
    train_ds = (
        tfds.load(
            "c4/en:3.0.1",
            download=False,
            data_dir=c4_path,
            split="train",
        )
        .take(num_samples)  # Take exactly num_samples individual samples
        .batch(batch_size)  # This creates batches
        .prefetch(1)
    )

    # Create an iterator to fetch batches
    dataset_iter = iter(train_ds)

    return dataset_iter, num_samples



def load_model(model_name="EleutherAI/pythia-70m-deduped"):
    print(f"Loading model: {model_name}")

    if model_name == "roneneldan/TinyStories-1M":
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Pythia-2.8-1B")
        model = AutoModelForCausalLM.from_pretrained("meta-llama/Pythia-2.8-1B", cache_dir="/home/euodia/rds/ephemeral/cache")
    elif model_name == "EleutherAI/pythia-70m-deduped":
        tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m-deduped", revision="step3000", cache_dir="/home/euodia/rds/ephemeral/cache")
        model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-70m-deduped", revision="step3000", cache_dir="/home/euodia/rds/ephemeral/cache", device_map="auto")
    # Setup tokenizer and model
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

    return tokenizer, model



def process_batch(batch_texts, batch_meta, model, tokenizer, device, max_length=512):
    """Process a batch of texts and return token losses."""
    # Tokenize batch with max length to prevent memory issues
    inputs = tokenizer(
        batch_texts,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=max_length,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Get model outputs
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        logits = outputs.logits
        
        # Shift logits and labels for next-token prediction
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = inputs["input_ids"][:, 1:].contiguous()
        
        # Compute per-token loss
        per_token_losses = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction='none'
        ).view(shift_labels.size(0), shift_labels.size(1))
        
        # Apply attention mask
        attn_mask = inputs["attention_mask"][:, 1:]
        per_token_losses = per_token_losses * attn_mask
        
        # Move to CPU immediately to free GPU memory
        per_token_losses_cpu = per_token_losses.cpu().numpy()
        attn_mask_cpu = attn_mask.cpu().numpy()
    
    # Prepare results
    batch_data = []
    for i in range(len(batch_texts)):
        valid_losses = per_token_losses_cpu[i][attn_mask_cpu[i] == 1]
        sample_info = {
            'sample_idx': batch_meta[i]['sample_idx'],
            # 'text': batch_texts[i],
            # 'tokens': inputs['input_ids'][i].cpu().numpy(),
            'per_token_losses': valid_losses,  # Only store valid tokens, not padded array
            'avg_loss': valid_losses.mean().item() if len(valid_losses) > 0 else 0.0,
            'target_membership': batch_meta[i]['target_membership'],
        }
        batch_data.append(sample_info)
    
    # Clean up
    del inputs, outputs, logits, shift_logits, shift_labels, per_token_losses, attn_mask
    del per_token_losses_cpu, attn_mask_cpu
    
    return batch_data

def process_text(text):
    """Process text to handle different formats."""
    if isinstance(text, np.ndarray):
        return str(text)
    else:
        # Handle TensorFlow tensor
        text = text.numpy()
        if isinstance(text, bytes):
            return text.decode('utf-8')
        else:
            return str(text)


def process_data(dataset_iter, model, tokenizer, device, per_example_table, max_samples):
    # Process data in batches
    sample_idx = 0
    batch_texts = []
    batch_meta = []
    batch_count = 0
    

    for sample in dataset_iter:
        # The dataset is batched, so we need to iterate through each item in the batch
        for i in range(len(sample['text'])):
            # Stop if we've reached the maximum number of samples
            if sample_idx >= max_samples:
                break
                
            text = process_text(sample['text'][i])
            
            batch_texts.append(text)
            batch_meta.append({
                'sample_idx': sample_idx,
                'target_membership': per_example_table.iloc[sample_idx]['target_membership'] 
                                    if sample_idx < len(per_example_table) else None
            })
            sample_idx += 1

            # Process when batch is full
            if len(batch_texts) == BATCH_SIZE:
                batch_data = process_batch(batch_texts, batch_meta, model, tokenizer, device)
                
                # Save batch to disk
                with open(f'{OUTPUT_DIR}/batch_{batch_count}.pkl', 'wb') as f:
                    pickle.dump(batch_data, f)
                
                batch_count += 1
                batch_texts = []
                batch_meta = []
                
                # Free memory more aggressively
                del batch_data
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                print(f"Processed {sample_idx} samples... (Saved batch {batch_count})")
        
        # Break outer loop if we've reached max samples
        if sample_idx >= max_samples:
            break

    # Handle remaining samples
    if batch_texts:
        batch_data = process_batch(batch_texts, batch_meta, model, tokenizer, device)
        
        with open(f'{OUTPUT_DIR}/batch_{batch_count}.pkl', 'wb') as f:
            pickle.dump(batch_data, f)
        
        batch_count += 1
        del batch_data
        gc.collect()
    
    print(f"Total samples processed: {sample_idx}")


def main():
    path_name = f"/cpg_temp/model_level/GPT2_604M.parquet-00000-of-00001"
    per_example_table = load_parquet_to_dataframe(path_name)[0]

    dataset_iter, max_samples = load_c4_dataset(len(per_example_table))
    tokenizer, model = load_model()
    model.eval()  # Set to eval mode to save memory
    
    # Get device from model (device_map="auto" places model on GPU automatically)
    # Use the device of the first parameter as the input device
    device = next(model.parameters()).device
    print(f"Model is on device: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")

    process_data(dataset_iter, model, tokenizer, device, per_example_table, max_samples)

if __name__ == "__main__":
    main()

