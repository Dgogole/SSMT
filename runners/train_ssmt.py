import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import builder
import json
import os
import time
from utils.AverageMeter import AverageMeter
from einops import rearrange
from utils.rotation import rotation_6d_to_matrix


# =============================================================================
# Loss Helpers
# =============================================================================

def get_matrix(centroid):
    return torch.cdist(centroid, centroid)


def get_matrix_mask(masks):
    f_masks = masks.float()
    matrix_mask = torch.bmm(f_masks.unsqueeze(-1), f_masks.unsqueeze(-2))
    return matrix_mask


def compute_add_tre(point_error_sq, masks, batch_size, num_teeth, scale=40.0):
    point_error = point_error_sq.sqrt().reshape(batch_size, num_teeth, -1)
    tooth_mean_point_error = point_error.mean(dim=-1) * scale
    valid_masks = masks.float()
    valid_count = valid_masks.sum(dim=1).clamp(min=1.0)
    return ((tooth_mean_point_error * valid_masks).sum(dim=1) / valid_count).mean()


def occlusion_min_gap_loss(predicted_points, target_points, masks, beta=0.01):
    """Match minimum surface gaps for corresponding upper/lower teeth.

    Upper tooth slot ``i`` is paired with lower tooth slot ``i + 16``.
    The loss is averaged over valid pairs within each case, then over cases
    containing at least one valid pair.

    Args:
        predicted_points: Predicted point clouds with shape [B, 32, P, 3].
        target_points: Ground-truth point clouds with shape [B, 32, P, 3].
        masks: Tooth-valid mask with shape [B, 32].
        beta: Smooth-L1 transition in normalized coordinate units.
    Returns:
        Scalar unweighted occlusion loss.
    """
    if predicted_points.ndim != 4 or predicted_points.shape[-1] != 3:
        raise ValueError(
            f"predicted_points must have shape [B, 32, P, 3], got {tuple(predicted_points.shape)}"
        )
    if target_points.shape != predicted_points.shape:
        raise ValueError(
            "target_points must match predicted_points, got "
            f"{tuple(target_points.shape)} and {tuple(predicted_points.shape)}"
        )
    if predicted_points.shape[1] != 32 or masks.shape != predicted_points.shape[:2]:
        raise ValueError(
            f"expected 32 tooth slots and masks [B, 32], got points={tuple(predicted_points.shape)} "
            f"masks={tuple(masks.shape)}"
        )
    if beta <= 0:
        raise ValueError(f"beta must be positive, got {beta}")

    valid_pairs = (masks[:, :16] > 0.5) & (masks[:, 16:32] > 0.5)
    pair_indices = torch.nonzero(valid_pairs, as_tuple=False)
    if pair_indices.numel() == 0:
        return predicted_points.sum() * 0.0

    batch_idx = pair_indices[:, 0]
    upper_idx = pair_indices[:, 1]
    lower_idx = upper_idx + 16

    predicted_gaps = torch.cdist(
        predicted_points[batch_idx, upper_idx],
        predicted_points[batch_idx, lower_idx],
    ).amin(dim=(1, 2))
    target_gaps = torch.cdist(
        target_points[batch_idx, upper_idx],
        target_points[batch_idx, lower_idx],
    ).amin(dim=(1, 2))
    pair_losses = F.smooth_l1_loss(
        predicted_gaps,
        target_gaps,
        beta=beta,
        reduction='none',
    )

    batch_size = predicted_points.shape[0]
    case_sums = pair_losses.new_zeros(batch_size).scatter_add(0, batch_idx, pair_losses)
    case_counts = valid_pairs.sum(dim=1)
    valid_cases = case_counts > 0
    case_means = case_sums[valid_cases] / case_counts[valid_cases].to(pair_losses.dtype)
    return case_means.mean()


def pairwise_min_distances_adjacent_vectorized(P_batch, masks, eps=1e-6):
    """
    Collision loss between adjacent teeth.

    Args:
        P_batch: [B, N, P, 3] predicted point clouds
        masks: [B, N] tooth-valid mask
    Returns:
        loss: scalar tensor
    """
    masks = masks > 0.5
    pairs = []

    for b in range(P_batch.shape[0]):
        valid = torch.nonzero(masks[b], as_tuple=False).squeeze(-1)
        valid = valid[~((valid == 15) | (valid == 31))]
        if valid.numel() < 2:
            continue
        i = valid[:-1]
        j = valid[1:]
        b_idx = torch.full_like(i, b)
        pairs.append(torch.stack([b_idx, i, j], dim=1))

    if not pairs:
        zero = P_batch.sum() * 0.0
        return zero

    all_pairs = torch.cat(pairs, dim=0)
    b_idx, i_idx, j_idx = all_pairs[:, 0], all_pairs[:, 1], all_pairs[:, 2]

    pc1 = P_batch[b_idx, i_idx]
    pc2 = P_batch[b_idx, j_idx]
    dists = torch.cdist(pc1, pc2)
    min_dists = torch.amin(dists, dim=(1, 2)) + eps

    c1 = torch.mean(pc1, dim=1)
    c2 = torch.mean(pc2, dim=1)
    center_dists = torch.norm(c1 - c2, dim=-1)

    pair_losses = (min_dists / (min_dists + center_dists + eps)).pow(2)
    loss = pair_losses.sum()
    return loss


# =============================================================================
# Training
# =============================================================================

def is_epoch_due(completed_epoch, max_epochs, frequency):
    """Return whether a periodic action is due, always including the final epoch."""
    if frequency <= 0:
        raise ValueError(f'frequency must be positive, got {frequency}')
    return completed_epoch % frequency == 0 or completed_epoch == max_epochs


def save_model_metadata(base_model, args):
    """Persist model-size metadata without changing the checkpoint payload."""
    if hasattr(base_model, 'parameter_metadata'):
        metadata = base_model.parameter_metadata()
    else:
        metadata = {
            'total_parameters': sum(parameter.numel() for parameter in base_model.parameters()),
            'trainable_parameters': sum(
                parameter.numel()
                for parameter in base_model.parameters()
                if parameter.requires_grad
            ),
        }
    metadata_path = os.path.join(args.experiment_path, 'model_metadata.json')
    temporary_path = metadata_path + '.tmp'
    os.makedirs(args.experiment_path, exist_ok=True)
    with open(temporary_path, 'w', encoding='utf-8') as metadata_file:
        json.dump(metadata, metadata_file, indent=2, ensure_ascii=False)
    os.replace(temporary_path, metadata_path)
    return metadata


def summarize_overfit_history(history):
    """Evaluate the predeclared first-five versus last-five overfit gate."""
    if len(history) < 10:
        raise ValueError('overfit history must contain at least 10 epochs')
    first_loss = float(torch.tensor([row['loss'] for row in history[:5]]).median().item())
    last_loss = float(torch.tensor([row['loss'] for row in history[-5:]]).median().item())
    first_add = float(torch.tensor([row['ADD'] for row in history[:5]]).median().item())
    last_add = float(torch.tensor([row['ADD'] for row in history[-5:]]).median().item())
    return {
        'passed': last_loss < first_loss and last_add < first_add,
        'first_five_median_loss': first_loss,
        'last_five_median_loss': last_loss,
        'first_five_median_ADD': first_add,
        'last_five_median_ADD': last_add,
        'history': history,
    }


def train_ssmt(args, config, train_writer, val_writer, logger, accelerator):
    # --- Build Dataset & Model ---
    config.model.args = args
    (train_sampler, train_dataloader), (_, test_dataloader) = builder.dataset_builder(args, config.dataset.train), \
                                                              builder.dataset_builder(args, config.dataset.val)
    base_model = builder.model_builder(config.model)
    text_representation = base_model.text_representation
    total_parameters = sum(parameter.numel() for parameter in base_model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in base_model.parameters() if parameter.requires_grad
    )

    loss_cfg = config.get('loss', None)
    collision_lambda = float(getattr(loss_cfg, 'collision_lambda', 1.0)) if loss_cfg is not None else 1.0
    collision_eps = float(getattr(loss_cfg, 'collision_eps', 1e-6)) if loss_cfg is not None else 1e-6
    occ_lambda = float(getattr(loss_cfg, 'occ_lambda', 0.0)) if loss_cfg is not None else 0.0
    occ_beta = float(getattr(loss_cfg, 'occ_beta', 0.01)) if loss_cfg is not None else 0.01

    # --- Resume / Load Checkpoint ---
    start_epoch = 0
    best_metrics = 99999
    geometry_initialization = None

    if args.init_geometry_ckpt:
        if args.resume or args.ckpts:
            raise ValueError(
                '--init_geometry_ckpt cannot be combined with --resume or --ckpts'
            )
        if not hasattr(base_model, 'load_geometry_checkpoint'):
            raise ValueError(
                '--init_geometry_ckpt is only valid for a model with a frozen '
                'geometry initialization interface'
            )
        geometry_initialization = base_model.load_geometry_checkpoint(
            args.init_geometry_ckpt
        )

    if args.resume:
        start_epoch, best_metrics = builder.resume_model(base_model, args, logger=logger)
    else:
        if args.ckpts != '':
            start_epoch, best_metrics = builder.resume_from_checkpoint(base_model, args, logger=logger)
        else:
            if accelerator.is_main_process:
                if geometry_initialization is None:
                    logger.info('Training from scratch')
                else:
                    logger.info(
                        '[Geometry Init] loaded_tensors=%d checkpoint=%s' % (
                            geometry_initialization['loaded_tensors'],
                            geometry_initialization['checkpoint'],
                        )
                    )

    if (
        hasattr(base_model, 'geometry_initialized')
        and not bool(base_model.geometry_initialized.item())
    ):
        raise ValueError(
            'SSMTResidualAdapter requires --init_geometry_ckpt for a fresh run; '
            'resume/test checkpoints already contain the frozen geometry weights'
        )

    if accelerator.is_main_process:
        model_metadata = save_model_metadata(base_model, args)
        logger.info('Using Distributed Data Parallel via Accelerate')
        logger.info(
            f'[Model] variant={base_model.text_representation} '
            f'use_text={base_model.use_text} total_parameters={total_parameters} '
            f'trainable_parameters={trainable_parameters}'
        )
        if text_representation == 'attribute_embedding':
            logger.info(
                '[Model] attribute_input_parameters=%d category_embeddings=%d '
                'field_embeddings=%d' % (
                    model_metadata['attribute_input_parameters'],
                    model_metadata['attribute_category_embedding_parameters'],
                    model_metadata['attribute_field_embedding_parameters'],
                )
            )
        logger.info(f'[Collision] collision_lambda={collision_lambda:.6f} collision_eps={collision_eps:.2e}')
        logger.info(f'[Occlusion] occ_lambda={occ_lambda:.6f} occ_beta={occ_beta:.6f}')

    # --- Optimizer & Scheduler ---
    optimizer, scheduler = builder.build_opti_sche(base_model, config)

    if args.resume:
        builder.resume_optimizer(optimizer, args, logger=logger)
    if args.ckpts != '':
        builder.resume_optimizer_from_checkpoint(optimizer, args, logger=logger)

    # --- Accelerator Prepare ---
    base_model, optimizer, train_dataloader, test_dataloader, scheduler = accelerator.prepare(
        base_model, optimizer, train_dataloader, test_dataloader, scheduler
    )

    # config.max_epoch is the number of training epochs, indexed internally from zero.
    max_epochs = int(config.max_epoch)
    if args.val_freq <= 0 or args.save_freq <= 0:
        raise ValueError(
            f'val_freq and save_freq must be positive, got {args.val_freq} and {args.save_freq}'
        )
    overfit_assert = bool(getattr(args, 'overfit_assert', False))
    if overfit_assert:
        if accelerator.num_processes != 1:
            raise ValueError('--overfit_assert requires a single process')
        if len(train_dataloader) != 1:
            raise ValueError(
                f'--overfit_assert requires exactly one training batch, got {len(train_dataloader)}'
            )
        if max_epochs < 10:
            raise ValueError('--overfit_assert requires at least 10 epochs')
    overfit_history = []

    # --- Training Loop ---
    for epoch in range(start_epoch, max_epochs):
        completed_epoch = epoch + 1
        if hasattr(train_dataloader, 'sampler') and hasattr(train_dataloader.sampler, 'set_epoch'):
            train_dataloader.sampler.set_epoch(epoch)

        base_model.train()

        epoch_start_time = time.time()
        batch_start_time = time.time()
        batch_time = AverageMeter()
        data_time = AverageMeter()
        n_batches = len(train_dataloader)
        losses = AverageMeter([
            'loss', 'loss1', 'loss2', 'loss3', 'loss_collision', 'loss_occ', 'add_tre'
        ])
        criterion1 = nn.MSELoss(reduction='none')

        for idx, (index, feats, center, cordinates, faces, Fs, before_points, after_points, centroid, after_centroid, gt_params, masks, text_feature) in enumerate(train_dataloader):
            optimizer.zero_grad(set_to_none=True)
            data_time.update(time.time() - batch_start_time)

            faces = faces.to(torch.float32)
            feats = feats.to(torch.float32)
            center = center.to(torch.float32)
            gt_params = gt_params.to(torch.float32)
            centroid = centroid.to(torch.float32)
            after_centroid = after_centroid.to(torch.float32)
            before_points = before_points.to(torch.float32)
            after_points = after_points.to(torch.float32)
            if text_representation == 'attribute_embedding':
                text_feature = text_feature.to(torch.long)
            else:
                text_feature = text_feature.to(torch.float32)
            masks = masks.to(torch.float32)

            model_out = base_model(faces, feats, center, Fs, cordinates, centroid, before_points, text_feature, gt_params)
            outputs = model_out[0].float() if isinstance(model_out, (tuple, list)) else model_out.float()
            predicted_centroid = outputs[:, :, :3]
            rot6d = rearrange(outputs[:, :, 3:], 'b n c -> (b n) c').float()
            rot_matrix = rotation_6d_to_matrix(rot6d)

            predicted_points = rearrange(before_points - centroid.unsqueeze(2), 'b n p c -> (b n) p c')
            predicted_points = torch.bmm(predicted_points, rot_matrix)
            predicted_points = predicted_points + rearrange(predicted_centroid, 'b n c->(b n) c').unsqueeze(1)
            predicted_points_bnpc = rearrange(
                predicted_points,
                '(b n) p c -> b n p c',
                b=before_points.shape[0],
                n=before_points.shape[1],
            )
            if occ_lambda != 0.0:
                loss_occ = occ_lambda * occlusion_min_gap_loss(
                    predicted_points_bnpc,
                    after_points,
                    masks,
                    beta=occ_beta,
                )
            else:
                loss_occ = predicted_points_bnpc.sum() * 0.0
            after_points = rearrange(after_points, 'b n p c -> (b n) p c')
            point_error_sq = criterion1(predicted_points, after_points).sum(dim=-1)

            # Metric (observation only, same formula as val)
            with torch.no_grad():
                add_tre = compute_add_tre(
                    point_error_sq,
                    masks,
                    batch_size=before_points.shape[0],
                    num_teeth=before_points.shape[1],
                )
            loss_collision = pairwise_min_distances_adjacent_vectorized(
                predicted_points_bnpc, masks, eps=collision_eps
            )
            loss_collision = collision_lambda * loss_collision

            loss1 = point_error_sq.sum(dim=1)
            loss1 = 0.001 * (loss1 * masks.flatten()).sum()
            loss2 = 0.03 * ((criterion1(outputs, gt_params).sum(dim=-1)) * masks).mean()
            loss3 = 0.001 * (criterion1(get_matrix(centroid), get_matrix(predicted_centroid)) * get_matrix_mask(masks)).sum()

            loss = loss1 + loss2 + loss3 + loss_collision + loss_occ

            accelerator.backward(loss)
            accelerator.clip_grad_norm_(base_model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.update([
                loss.item(), loss1.item(), loss2.item(), loss3.item(), loss_collision.item(),
                loss_occ.item(), add_tre.item()
            ])

            batch_time.update(time.time() - batch_start_time)
            batch_start_time = time.time()

            if idx % 5 == 0 and accelerator.is_main_process:
                logger.info('[Epoch %d/%d][Batch %d/%d] BatchTime = %.3f (s) DataTime = %.3f (s) '
                            'Loss = %.4f [loss1=%.4f, loss2=%.4f, loss3=%.4f, '
                            'loss_collision=%.4f, loss_occ=%.4f] '
                            '| ADD_TRE = %.4f | lr = %.6f' %
                            (completed_epoch, max_epochs, idx + 1, n_batches, batch_time.val(), data_time.val(),
                            losses.val()[0], losses.val()[1], losses.val()[2], losses.val()[3], losses.val()[4],
                            losses.val()[5], losses.val()[6], optimizer.param_groups[0]['lr']))

        if isinstance(scheduler, list):
            for item in scheduler:
                item.step(epoch)
        else:
            scheduler.step(epoch)
        epoch_end_time = time.time()

        # --- Epoch Logging ---
        if accelerator.is_main_process:
            if train_writer is not None:
                train_writer.add_scalar('Loss/Epoch/Loss', losses.avg(0), completed_epoch)
                train_writer.add_scalar('Loss/Epoch/Loss_PointCloud', losses.avg(1), completed_epoch)
                train_writer.add_scalar('Loss/Epoch/Loss_Diffusion', losses.avg(2), completed_epoch)
                train_writer.add_scalar('Loss/Epoch/Loss_Centroid', losses.avg(3), completed_epoch)
                train_writer.add_scalar('Loss/Epoch/Loss_Collision', losses.avg(4), completed_epoch)
                train_writer.add_scalar('Loss/Epoch/Loss_Occlusion', losses.avg(5), completed_epoch)
                train_writer.add_scalar('Metric/Epoch/ADD_TRE', losses.avg(6), completed_epoch)

            logger.info('[Training] EPOCH: %d EpochTime = %.3f (s) Loss = %.4f '
                        '[loss1=%.4f, loss2=%.4f, loss3=%.4f, loss_collision=%.4f, loss_occ=%.4f] '
                        '| ADD_TRE = %.4f | lr = %.6f' %
                (completed_epoch, epoch_end_time - epoch_start_time, losses.avg(0), losses.avg(1), losses.avg(2),
                 losses.avg(3), losses.avg(4), losses.avg(5), losses.avg(6), optimizer.param_groups[0]['lr']))
            if overfit_assert:
                overfit_history.append({
                    'epoch': completed_epoch,
                    'loss': float(losses.avg(0)),
                    'ADD': float(losses.avg(6)),
                })

        # --- Validation & Checkpoint ---
        should_validate = is_epoch_due(completed_epoch, max_epochs, args.val_freq)
        if should_validate:
            metrics = validate(
                base_model, test_dataloader, completed_epoch, val_writer,
                args, config, accelerator,
                text_representation=text_representation,
                logger=logger,
            )

            if accelerator.is_main_process:
                logger.info('[Validation] EPOCH: %d  Loss = %.4f' % (completed_epoch, metrics))
                if metrics < best_metrics:
                    best_metrics = metrics
                    unwrapped_model = accelerator.unwrap_model(base_model)
                    builder.save_checkpoint(unwrapped_model, optimizer, epoch, best_metrics, 'ckpt-best', args, logger=logger)

        should_save = is_epoch_due(completed_epoch, max_epochs, args.save_freq)
        if accelerator.is_main_process and should_save:
            unwrapped_model = accelerator.unwrap_model(base_model)
            builder.save_checkpoint(unwrapped_model, optimizer, epoch, best_metrics, 'ckpt-last', args, logger=logger)

        if accelerator.is_main_process:
            logger.info("--------------------------------------------------------------------------------------------")

    if accelerator.is_main_process:
        overfit_failure = None
        if overfit_assert:
            result = summarize_overfit_history(overfit_history)
            result_path = os.path.join(args.experiment_path, 'overfit_result.json')
            with open(result_path, 'w', encoding='utf-8') as result_file:
                json.dump(result, result_file, indent=2, ensure_ascii=False)
            if not result['passed']:
                overfit_failure = (
                    'One-batch overfit gate failed: '
                    f'loss {result["first_five_median_loss"]:.6f}->'
                    f'{result["last_five_median_loss"]:.6f}, '
                    f'ADD {result["first_five_median_ADD"]:.6f}->'
                    f'{result["last_five_median_ADD"]:.6f}'
                )
        if train_writer is not None:
            train_writer.close()
        if val_writer is not None:
            val_writer.close()
        if overfit_failure is not None:
            raise RuntimeError(overfit_failure)


# =============================================================================
# Validation
# =============================================================================

def validate(
    base_model,
    test_dataloader,
    epoch,
    val_writer,
    args,
    config,
    accelerator,
    text_representation,
    logger=None,
):
    if accelerator.is_main_process:
        logger.info(f"[Validation] Start validating epoch {epoch}")

    if text_representation not in {'pubmedbert', 'attribute_embedding', 'none'}:
        raise ValueError(f'Unknown text_representation for validation: {text_representation}')

    loss_cfg = config.get('loss', None)
    collision_lambda = float(getattr(loss_cfg, 'collision_lambda', 1.0)) if loss_cfg is not None else 1.0
    collision_eps = float(getattr(loss_cfg, 'collision_eps', 1e-6)) if loss_cfg is not None else 1e-6
    occ_lambda = float(getattr(loss_cfg, 'occ_lambda', 0.0)) if loss_cfg is not None else 0.0
    occ_beta = float(getattr(loss_cfg, 'occ_beta', 0.01)) if loss_cfg is not None else 0.01
    base_model.eval()
    losses = AverageMeter([
        'loss', 'loss1', 'loss2', 'loss3', 'loss_collision', 'loss_occ', 'add_tre'
    ])
    local_add_sum = 0.0
    local_sample_count = 0
    with torch.no_grad():
        for idx, (index, feats, center, cordinates, faces, Fs, before_points, after_points, centroid, after_centroid, gt_params, masks, text_feature) in enumerate(test_dataloader):
            faces = faces.to(torch.float32)
            feats = feats.to(torch.float32)
            center = center.to(torch.float32)
            gt_params = gt_params.to(torch.float32)
            centroid = centroid.to(torch.float32)
            after_centroid = after_centroid.to(torch.float32)
            before_points = before_points.to(torch.float32)
            after_points = after_points.to(torch.float32)
            masks = masks.to(torch.float32)
            if text_representation == 'attribute_embedding':
                text_feature = text_feature.to(torch.long)
            else:
                text_feature = text_feature.to(torch.float32)

            model_out = base_model(faces, feats, center, Fs, cordinates, centroid, before_points, text_feature, gt_params)
            outputs = model_out[0].float() if isinstance(model_out, (tuple, list)) else model_out.float()

            predicted_translation = outputs[:, :, :3]
            rot6d = rearrange(outputs[:, :, 3:], 'b n c -> (b n) c')
            criterion = nn.MSELoss(reduction='none')
            rot_matrix = rotation_6d_to_matrix(rot6d)
            predicted_points = rearrange(before_points - centroid.unsqueeze(2), 'b n p c -> (b n) p c')
            predicted_points = torch.bmm(predicted_points, rot_matrix)
            predicted_points = predicted_points + rearrange(predicted_translation, 'b n c->(b n) c').unsqueeze(1)
            predicted_points_bnpc = rearrange(
                predicted_points,
                '(b n) p c -> b n p c',
                b=before_points.shape[0],
                n=before_points.shape[1],
            )
            if occ_lambda != 0.0:
                loss_occ = occ_lambda * occlusion_min_gap_loss(
                    predicted_points_bnpc,
                    after_points,
                    masks,
                    beta=occ_beta,
                )
            else:
                loss_occ = predicted_points_bnpc.sum() * 0.0
            after_points = rearrange(after_points, 'b n p c -> (b n) p c')

            point_error_sq = criterion(predicted_points, after_points).sum(dim=-1)
            add_tre = compute_add_tre(
                point_error_sq,
                masks,
                batch_size=before_points.shape[0],
                num_teeth=before_points.shape[1],
            )
            batch_size = int(before_points.shape[0])
            local_add_sum += float(add_tre.item()) * batch_size
            local_sample_count += batch_size
            loss1 = point_error_sq.sum(dim=1)
            loss1 = 0.001 * (loss1 * masks.flatten()).sum()
            loss2 = 0.03 * ((criterion(outputs, gt_params).sum(dim=-1)) * masks).mean()
            loss3 = 0.001 * (
                criterion(get_matrix(centroid), get_matrix(predicted_translation)) * get_matrix_mask(masks)
            ).sum()
            loss_collision = pairwise_min_distances_adjacent_vectorized(
                predicted_points_bnpc, masks, eps=collision_eps
            )
            loss_collision = collision_lambda * loss_collision
            loss = loss1 + loss2 + loss3 + loss_collision + loss_occ

            losses.update([
                loss.item(), loss1.item(), loss2.item(), loss3.item(), loss_collision.item(),
                loss_occ.item(), add_tre.item()
            ])

    # Aggregate across processes
    avg_losses = losses.avg()
    reduced = []
    for value in avg_losses:
        value_tensor = torch.tensor(value, device=accelerator.device)
        reduced.append(accelerator.reduce(value_tensor, reduction="mean").item())
    add_totals = torch.tensor(
        [local_add_sum, float(local_sample_count)],
        device=accelerator.device,
        dtype=torch.float64,
    )
    add_totals = accelerator.reduce(add_totals, reduction="sum")
    if add_totals[1].item() <= 0:
        raise RuntimeError('validation dataloader produced zero samples')
    final_loss = float((add_totals[0] / add_totals[1]).item())
    reduced[6] = final_loss

    if accelerator.is_main_process and val_writer is not None:
        val_writer.add_scalar('Loss/Epoch/Loss', reduced[0], epoch)
        val_writer.add_scalar('Loss/Epoch/Loss_PointCloud', reduced[1], epoch)
        val_writer.add_scalar('Loss/Epoch/Loss_Diffusion', reduced[2], epoch)
        val_writer.add_scalar('Loss/Epoch/Loss_Centroid', reduced[3], epoch)
        val_writer.add_scalar('Loss/Epoch/Loss_Collision', reduced[4], epoch)
        val_writer.add_scalar('Loss/Epoch/Loss_Occlusion', reduced[5], epoch)
        val_writer.add_scalar('Metric/Epoch/ADD_TRE', reduced[6], epoch)

    if accelerator.is_main_process and logger is not None:
        logger.info('[Validation] EPOCH: %d Loss = %.4f [loss1=%.4f, loss2=%.4f, loss3=%.4f, '
                    'loss_collision=%.4f, loss_occ=%.4f] '
                    '| ADD_TRE = %.4f' %
                    (epoch, reduced[0], reduced[1], reduced[2], reduced[3], reduced[4], reduced[5], reduced[6]))

    return final_loss
