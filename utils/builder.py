import os, sys
import torch
import torch.optim as optim
import torch.nn as nn
from utils import registry
from utils.misc import *
from timm.scheduler import CosineLRScheduler
MODELS = registry.Registry('models')
DATASETS = registry.Registry('dataset')


def build_dataset_from_cfg(cfg, default_args = None):
    return DATASETS.build(cfg, default_args = default_args)


def build_model_from_cfg(cfg, **kwargs):
    return MODELS.build(cfg, **kwargs)

def dataset_builder(args, config):
    dataset = build_dataset_from_cfg(config)
    shuffle = config.train
    sampler = None
    num_workers = int(args.num_workers)
    dataloader_kwargs = dict(
        batch_size=config.bs,
        shuffle=shuffle,
        drop_last=config.train,
        num_workers=num_workers,
        worker_init_fn=worker_init_fn,
        pin_memory=torch.cuda.is_available(),
    )

    # Keep workers alive across epochs to avoid "first batch each epoch is very slow".
    if num_workers > 0:
        dataloader_kwargs['persistent_workers'] = bool(getattr(args, 'persistent_workers', True))
        dataloader_kwargs['prefetch_factor'] = max(1, int(getattr(args, 'prefetch_factor', 2)))

    dataloader = torch.utils.data.DataLoader(dataset, **dataloader_kwargs)
    return sampler, dataloader

def model_builder(config):
    model = build_model_from_cfg(config)
    return model

def build_opti_sche(base_model, config):
    opti_config = config.optimizer
    if opti_config.type == 'AdamW':
        def add_weight_decay(model, weight_decay=1e-5, skip_list=()):
            decay = []
            no_decay = []
            # Handle both wrapped (DataParallel/DDP) and unwrapped models
            model_to_iterate = model.module if hasattr(model, 'module') else model
            for name, param in model_to_iterate.named_parameters():
                if not param.requires_grad:
                    continue  # frozen weights
                if len(param.shape) == 1 or name.endswith(".bias") or 'token' in name or name in skip_list:
                    # print(name)
                    no_decay.append(param)
                else:
                    decay.append(param)
            return [
                {'params': no_decay, 'weight_decay': 0.},
                {'params': decay, 'weight_decay': weight_decay}]
        param_groups = add_weight_decay(base_model, weight_decay=opti_config.kwargs.weight_decay)
        optimizer = optim.AdamW(param_groups, **opti_config.kwargs)
    elif opti_config.type == 'Adam':
        optimizer = optim.Adam(base_model.parameters(), **opti_config.kwargs)
    elif opti_config.type == 'SGD':
        optimizer = optim.SGD(base_model.parameters(), nesterov=True, **opti_config.kwargs)
    else:
        raise NotImplementedError()

    sche_config = config.scheduler
    if sche_config.type == 'LambdaLR':
        scheduler = build_lambda_sche(optimizer, sche_config.kwargs)  # misc.py
    elif sche_config.type == 'CosLR':
        scheduler = CosineLRScheduler(optimizer,
                t_initial=sche_config.kwargs.epochs,
                lr_min=1e-6,
                warmup_lr_init=1e-6,
                warmup_t=sche_config.kwargs.initial_epochs,
                cycle_limit=1,
                t_in_epochs=True)
    elif sche_config.type == 'StepLR':
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, **sche_config.kwargs)
    elif sche_config.type == 'function':
        scheduler = None
    else:
        raise NotImplementedError()
    
    if config.get('bnmscheduler') is not None:
        bnsche_config = config.bnmscheduler
        if bnsche_config.type == 'Lambda':
            bnscheduler = build_lambda_bnsche(base_model, bnsche_config.kwargs)  # misc.py
        scheduler = [scheduler, bnscheduler]
    
    return optimizer, scheduler

def resume_model(base_model, args, logger = None):
    ckpt_path = os.path.join(args.experiment_path, 'checkpoints', 'ckpt-last.pth')
    if not os.path.exists(ckpt_path):
        logger.info(f'[RESUME INFO] no checkpoint file from path {ckpt_path}...')
        return 0, 0
    logger.info(f'[RESUME INFO] Loading model weights from {ckpt_path}...')

    # load state dict
    # Load on CPU before Accelerate places the model on the current process'
    # device.  Recent Accelerate launchers do not add ``local_rank`` to the
    # application Namespace, so relying on args.local_rank breaks DDP resume.
    state_dict = torch.load(ckpt_path, map_location='cpu')
    base_ckpt = {k.replace("module.", ""): v for k, v in state_dict['base_model'].items()}
    base_model.load_state_dict(base_ckpt, strict = True)

    start_epoch = state_dict['epoch'] + 1
    best_metrics = state_dict['best_metrics']

    logger.info(f'[RESUME INFO] resume ckpts @ {start_epoch - 1} epoch( best_metrics = {str(best_metrics):s})')
    return start_epoch, best_metrics

def resume_from_checkpoint(base_model, args, logger = None):
    ckpt_path = args.ckpts
    if not os.path.exists(ckpt_path):
        logger.info(f'[RESUME INFO] no checkpoint file from path {ckpt_path}...')
        return 0, 0
    logger.info(f'[RESUME INFO] Loading model weights from {ckpt_path}...')

    state_dict = torch.load(ckpt_path, map_location='cpu')
    base_ckpt = {k.replace("module.", ""): v for k, v in state_dict['base_model'].items()}
    base_model.load_state_dict(base_ckpt, strict = True)

    start_epoch = state_dict['epoch'] + 1
    best_metrics = state_dict['best_metrics']

    logger.info(f'[RESUME INFO] resume ckpts @ {start_epoch - 1} epoch( best_metrics = {str(best_metrics):s})')
    return start_epoch, best_metrics

def resume_optimizer(optimizer, args, logger = None):
    ckpt_path = os.path.join(args.experiment_path, 'checkpoints', 'ckpt-last.pth')
    if not os.path.exists(ckpt_path):
        logger.info(f'[RESUME INFO] no checkpoint file from path {ckpt_path}...')
        return 0, 0, 0
    logger.info(f'[RESUME INFO] Loading optimizer from {ckpt_path}...')
    state_dict = torch.load(ckpt_path, map_location='cpu')
    optimizer.load_state_dict(state_dict['optimizer'])

def resume_optimizer_from_checkpoint(optimizer, args, logger = None):
    ckpt_path = args.ckpts
    if not os.path.exists(ckpt_path):
        logger.info(f'[RESUME INFO] no checkpoint file from path {ckpt_path}...')
        return 0, 0, 0
    logger.info(f'[RESUME INFO] Loading optimizer from {ckpt_path}...')
    state_dict = torch.load(ckpt_path, map_location='cpu')
    optimizer.load_state_dict(state_dict['optimizer'])

def save_checkpoint(base_model, optimizer, epoch, best_metrics, prefix, args, logger = None):
    """
    Save checkpoint without wrapper handling.
    Note: Caller should unwrap model first (e.g., accelerator.unwrap_model() for DDP).
    """
    dir_to_save = os.path.join(args.experiment_path, 'checkpoints')
    os.makedirs(dir_to_save, exist_ok=True)
    path_to_save = os.path.join(dir_to_save, prefix + '.pth')
    temporary_path = path_to_save + '.tmp'

    # Direct save - caller is responsible for unwrapping
    model_state = base_model.state_dict()

    torch.save({
                'base_model' : model_state,
                'optimizer' : optimizer.state_dict(),
                'epoch' : epoch,
                'best_metrics' : best_metrics,
                }, temporary_path)
    os.replace(temporary_path, path_to_save)
    logger.info(f"Save checkpoint at {path_to_save}")

def load_model_from_ckpt(model,ckpt_path):
    state_dict = torch.load(ckpt_path)
    model.load_state_dict(state_dict['base_model'],strict=True)
