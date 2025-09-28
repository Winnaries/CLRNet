from clrnet.utils import Registry, build_from_cfg
import torch
import torch.nn as nn
from functools import partial
import numpy as np
import random
from torch.utils.data import default_collate
from torch.utils.data.dataloader import DataLoader

DATASETS = Registry('datasets')
PROCESS = Registry('process')

def build(cfg, registry, default_args=None):
    if isinstance(cfg, list):
        modules = [
            build_from_cfg(cfg_, registry, default_args) for cfg_ in cfg
        ]
        return nn.Sequential(*modules)
    else:
        return build_from_cfg(cfg, registry, default_args)

def build_dataset(split_cfg, cfg):
    return build(split_cfg, DATASETS, default_args=dict(cfg=cfg))

def worker_init_fn(worker_id, seed):
    worker_seed = worker_id + seed
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def custom_collate_fn(batch, samples_per_gpu=None):
    """
    Custom collate function to replace mmcv.parallel.collate
    
    Args:
        batch: List of samples from dataset
        samples_per_gpu: Number of samples per GPU (for compatibility)
    
    Returns:
        Collated batch
    """
    # For most cases, PyTorch's default_collate works fine
    # If you need special handling for specific data types, customize here
    
    if not batch:
        return {}
    
    # Handle different data types that might need special treatment
    if isinstance(batch[0], dict):
        # Handle dictionary batches (common in detection/segmentation)
        collated = {}
        for key in batch[0]:
            try:
                if key in ['img_metas', 'img_meta']:
                    # Don't stack metadata, keep as list
                    collated[key] = [item[key] for item in batch]
                else:
                    # Try to stack tensors normally
                    collated[key] = default_collate([item[key] for item in batch])
            except (TypeError, RuntimeError):
                # If stacking fails, keep as list
                collated[key] = [item[key] for item in batch]
        return collated
    else:
        # For simple tensor batches, use default collate
        return default_collate(batch)

def build_dataloader(split_cfg, cfg, is_train=True):
    if is_train:
        shuffle = True
    else:
        shuffle = False
    
    dataset = build_dataset(split_cfg, cfg)
    init_fn = partial(worker_init_fn, seed=cfg.seed)
    samples_per_gpu = cfg.batch_size // cfg.gpus
    
    data_loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.workers,
        pin_memory=False,
        drop_last=False,
        collate_fn=partial(custom_collate_fn, samples_per_gpu=samples_per_gpu),
        worker_init_fn=init_fn
    )
    return data_loader