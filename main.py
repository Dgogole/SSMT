from utils import dist_utils, misc
from utils.config import *
from loguru import logger
import argparse
import os
from pathlib import Path
import json
import subprocess
import sys
import torch
from tensorboardX import SummaryWriter
from datasets.DentalDataset import DentalDataset
from models.SSMT import SSMT
from accelerate import Accelerator, DataLoaderConfiguration, DistributedDataParallelKwargs
from runners.train_ssmt import train_ssmt
from runners.test_ssmt import test_ssmt


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, help='yaml config file')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument(
        '--batch_size_per_process',
        type=int,
        default=None,
        help='Override config.total_bs for each distributed process.',
    )
    parser.add_argument('--prefetch_factor', type=int, default=2,
                        help='Number of batches prefetched by each DataLoader worker.')
    parser.add_argument('--persistent_workers', dest='persistent_workers', action='store_true',
                        help='Keep DataLoader workers alive between epochs.')
    parser.add_argument('--no_persistent_workers', dest='persistent_workers', action='store_false',
                        help='Disable persistent DataLoader workers.')
    parser.set_defaults(persistent_workers=True)
    parser.add_argument('--deterministic', action='store_true',
                        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument('--save_root', type=str, required=True)
    parser.add_argument('--exp_name', type=str, required=True)
    parser.add_argument('--run_id', type=str, required=True, help='Unique ID for this run (timestamp from shell)')
    parser.add_argument('--ckpts', type=str, default='')
    parser.add_argument(
        '--init_geometry_ckpt',
        type=str,
        default='',
        help=(
            'Initialize only the frozen geometry submodel. This is distinct '
            'from --ckpts/--resume and never restores optimizer or epoch state.'
        ),
    )
    parser.add_argument('--encoder_ckpts', type=str, default='')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--val_freq', type=int, default=1, help='test freq')
    parser.add_argument('--save_freq', type=int, default=1,
                        help='Save ckpt-last every N completed epochs.')
    parser.add_argument('--test', action='store_true', default=False,
                        help='test mode for certain ckpt')
    parser.add_argument('--finetune_model', action='store_true', default=False,
                        help='finetune modelnet with pretrained weight')
    parser.add_argument(
        '--overfit_assert',
        action='store_true',
        help='Require a one-batch run whose final five loss/ADD medians improve.',
    )
    parser.add_argument(
        '--text_representation',
        choices=['pubmedbert', 'attribute_embedding', 'none'],
        default=None,
        help='Override the configured text representation.',
    )
    parser.add_argument(
        '--text_perturbation',
        choices=['clean', 'shuffled', 'random', 'masked', 'counterfactual'],
        default=None,
        help='Override the test-time text perturbation.',
    )
    parser.add_argument('--text_perturbation_seed', type=int, default=None)
    parser.add_argument('--attribute_source', type=str, default=None)
    parser.add_argument('--attribute_vocab', type=str, default=None)
    parser.add_argument('--text_reference_file', type=str, default=None)

    args = parser.parse_args()

    args.experiment_path = os.path.join(args.save_root, args.exp_name, args.run_id)
    args.tfboard_path = os.path.join(args.experiment_path, 'TFBoard')
    args.checkpoints_path = os.path.join(args.experiment_path, 'checkpoints')
    args.log_name = Path(args.config).stem
    return args


def create_experiment_dir(args):
    for path in [args.experiment_path, args.tfboard_path, args.checkpoints_path]:
        if not os.path.exists(path):
            os.makedirs(path)
            print('Created directory: %s' % path)


def _git_commit():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parent, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def write_run_metadata(args, config, accelerator):
    text_representation = str(
        config.model.get(
            'text_representation',
            'pubmedbert' if bool(config.model.get('use_text', True)) else 'none',
        )
    )
    metadata = {
        'run_id': args.run_id,
        'git_commit': _git_commit(),
        'command': [sys.executable, *sys.argv],
        'seed': args.seed,
        'mixed_precision': accelerator.mixed_precision,
        'num_processes': accelerator.num_processes,
        'visible_gpu_ids': os.environ.get('CUDA_VISIBLE_DEVICES', ''),
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'batch_size_per_process': int(config.total_bs),
        'effective_global_batch_size': int(config.total_bs) * accelerator.num_processes,
        'max_epochs': int(config.max_epoch),
        'val_freq': args.val_freq,
        'save_freq': args.save_freq,
        'num_workers_per_process': args.num_workers,
        'prefetch_factor': args.prefetch_factor,
        'persistent_workers': args.persistent_workers,
        'overfit_assert': bool(args.overfit_assert),
        'use_text': text_representation != 'none',
        'text_representation': text_representation,
        'text_conditioning': str(config.model.get('text_conditioning', 'legacy_pool')),
        'checkpoint_selection_metric': 'validation_ADD',
        'dataset_split_files': {
            split: os.path.abspath(str(config.dataset[split].file))
            for split in ('train', 'val', 'test')
            if config.dataset.get(split) is not None
        },
        'text_perturbation': str(config.dataset.test.get('text_perturbation', 'clean')),
        'text_perturbation_seed': int(config.dataset.test.get('text_perturbation_seed', 42)),
        'checkpoint': args.ckpts or None,
        'geometry_initialization_checkpoint': args.init_geometry_ckpt or None,
        'encoder_checkpoint': args.encoder_ckpts or None,
        'attribute_source': config.dataset.test.get('attribute_source'),
        'attribute_vocab': config.dataset.test.get('attribute_vocab'),
        'text_reference_file': config.dataset.test.get('text_reference_file'),
        'tf32_matmul': bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else False,
        'tf32_cudnn': bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else False,
    }
    metadata_path = os.path.join(args.experiment_path, 'run_metadata.json')
    with open(metadata_path, 'w', encoding='utf-8') as metadata_file:
        json.dump(metadata, metadata_file, indent=2, ensure_ascii=False)


_TEXT_REPRESENTATIONS = {'pubmedbert', 'attribute_embedding', 'none'}
_TEXT_PERTURBATIONS = {'clean', 'shuffled', 'random', 'masked', 'counterfactual'}


def normalize_text_config(config):
    """Resolve legacy text flags and keep model/dataset text settings consistent.

    ``model.text_representation`` is the public source of truth.  Legacy configs
    that only contain ``model.use_text`` remain valid and are resolved to the
    corresponding explicit representation before datasets or models are built.
    """
    configured_representation = config.model.get('text_representation')
    legacy_use_text = config.model.get('use_text')
    if configured_representation is None:
        configured_representation = (
            'pubmedbert' if bool(True if legacy_use_text is None else legacy_use_text) else 'none'
        )
    configured_representation = str(configured_representation)
    if configured_representation not in _TEXT_REPRESENTATIONS:
        raise ValueError(f'Unknown model.text_representation: {configured_representation}')

    expected_use_text = configured_representation != 'none'
    if legacy_use_text is not None and bool(legacy_use_text) != expected_use_text:
        raise ValueError(
            f'model.use_text={legacy_use_text} conflicts with '
            f'model.text_representation={configured_representation}'
        )
    config.model.text_representation = configured_representation
    config.model.use_text = expected_use_text

    for split in ('train', 'val', 'test'):
        split_config = config.dataset.get(split)
        if split_config is None:
            continue
        split_representation = split_config.get('text_representation')
        if (
            split_representation is not None
            and str(split_representation) != configured_representation
        ):
            raise ValueError(
                f'dataset.{split}.text_representation={split_representation} conflicts with '
                f'model.text_representation={configured_representation}'
            )
        split_config.text_representation = configured_representation
        perturbation = str(split_config.get('text_perturbation', 'clean'))
        if perturbation not in _TEXT_PERTURBATIONS:
            raise ValueError(f'Unknown dataset.{split}.text_perturbation: {perturbation}')
        if configured_representation != 'pubmedbert' and perturbation != 'clean':
            raise ValueError(
                f'dataset.{split}.text_perturbation={perturbation} is only valid for pubmedbert'
            )
        split_config.text_perturbation = perturbation
        split_config.text_perturbation_seed = int(
            split_config.get('text_perturbation_seed', 42)
        )


def apply_text_overrides(config, args):
    dataset_splits = [
        split for split in ('train', 'val', 'test') if config.dataset.get(split) is not None
    ]
    if args.text_representation is not None:
        config.model.text_representation = args.text_representation
        config.model.use_text = args.text_representation != 'none'
        for split in dataset_splits:
            config.dataset[split].text_representation = args.text_representation

    # CLI perturbations are test-only for --test and apply to every split otherwise.
    perturbation_splits = ['test'] if args.test and config.dataset.get('test') else dataset_splits
    if args.text_perturbation is not None:
        for split in perturbation_splits:
            config.dataset[split].text_perturbation = args.text_perturbation
    if args.text_perturbation_seed is not None:
        for split in perturbation_splits:
            config.dataset[split].text_perturbation_seed = args.text_perturbation_seed

    shared_overrides = {
        'attribute_source': args.attribute_source,
        'attribute_vocab': args.attribute_vocab,
        'text_reference_file': args.text_reference_file,
    }
    for key, value in shared_overrides.items():
        if value is not None:
            for split in dataset_splits:
                config.dataset[split][key] = value

    batch_size_per_process = getattr(args, 'batch_size_per_process', None)
    if batch_size_per_process is not None:
        if batch_size_per_process <= 0:
            raise ValueError('--batch_size_per_process must be positive')
        config.total_bs = batch_size_per_process

    # CLI arguments are intentional overrides; validate the fully resolved
    # configuration only after they have been propagated to every split.
    normalize_text_config(config)


def main():
    # --- Args & Config ---
    args = get_args()
    config = get_config(args, logger=logger)
    normalize_text_config(config)
    apply_text_overrides(config, args)
    config.dataset.train.bs = config.total_bs
    config.dataset.val.bs = config.total_bs
    if config.dataset.get('test'):
        config.dataset.test.bs = config.total_bs

    # --- GPU & Seed ---
    args.use_gpu = torch.cuda.is_available()
    if args.use_gpu:
        torch.backends.cudnn.benchmark = not args.deterministic
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
    misc.set_random_seed(args.seed, deterministic=args.deterministic)

    # --- Accelerator ---
    ddp_kwargs = DistributedDataParallelKwargs(
        find_unused_parameters=False,
        gradient_as_bucket_view=True,
        static_graph=True,
    )
    dataloader_config = DataLoaderConfiguration(even_batches=False, non_blocking=True)
    accelerator = Accelerator(
        dataloader_config=dataloader_config,
        kwargs_handlers=[ddp_kwargs],
    )

    # --- Main Process Setup ---
    if accelerator.is_main_process:
        create_experiment_dir(args)
        save_resolved_config(args, config, logger=logger)

        # Running log (excludes eval messages)
        logger.add(
            os.path.join(args.experiment_path, 'running.log'),
            filter=lambda record: record["extra"].get("type") != "eval"
        )

        log_args_to_file(args, logger, os.path.join(args.experiment_path, 'args.txt'))
        write_run_metadata(args, config, accelerator)

        if not args.test:
            train_writer = SummaryWriter(os.path.join(args.tfboard_path, 'train'))
            val_writer = SummaryWriter(os.path.join(args.tfboard_path, 'val'))
        else:
            train_writer = None
            val_writer = None
    else:
        train_writer = None
        val_writer = None

    accelerator.wait_for_everyone()

    # --- Run ---
    if args.test:
        test_ssmt(args, config, logger)
    else:
        train_ssmt(args, config, train_writer, val_writer, logger, accelerator)


if __name__ == '__main__':
    main()
