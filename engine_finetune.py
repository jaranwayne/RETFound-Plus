# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------

import math
import sys
from typing import Iterable

import numpy as np
import torch

import util.misc as misc
import util.lr_sched as lr_sched

from util.utils import loglogistic_activation, logistic_nll_loss, concordance_index, integrated_brier_score, \
    logistic_survival_fn_gen


def train_one_epoch(model: torch.nn.Module, data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = None,
                    log_writer=None, args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    accum_iter = args.accum_iter
    use_cuda = device.type == 'cuda'  # mixed precision only on GPU; CPU runs in fp32

    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, (samples, tte, events, _) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        samples = samples.to(device, non_blocking=True)
        tte = tte.to(device, non_blocking=True)
        events = events.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=use_cuda):
            outputs = model(samples)
        # survival head and loss in full precision
        mu, log_sigma = loglogistic_activation(outputs.float())
        loss = logistic_nll_loss(mu, log_sigma, tte, events)

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        loss /= accum_iter
        loss_scaler(loss, optimizer, clip_grad=max_norm,
                    parameters=model.parameters(), create_graph=False,
                    update_grad=(data_iter_step + 1) % accum_iter == 0)
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        if use_cuda:
            torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)
        max_lr = 0.
        for group in optimizer.param_groups:
            max_lr = max(max_lr, group["lr"])

        metric_logger.update(lr=max_lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', max_lr, epoch_1000x)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(data_loader, model, device, args, eval_times, mode='val'):
    """
    Evaluate in full precision (fp32, no autocast).

    :param eval_times: truncation times tau (same unit as tte, e.g. years). C-index and IBS are reported
                       for each tau; the first one is used as the main score for model selection.
    :return: dict with per-tau metrics, plus 'c-index_scores' / 'ibs_scores' for the first tau and 'loss'
    """
    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Test ({}):'.format(mode)

    model.eval()

    idx_list, t_list, e_list, m_list, s_list = [], [], [], [], []
    loss_sum, n_seen = 0., 0
    for images, tte, events, idx in metric_logger.log_every(data_loader, 10, header):
        images = images.to(device, non_blocking=True)
        tte = tte.to(device, non_blocking=True)
        events = events.to(device, non_blocking=True)

        output = model(images).float()
        mu, log_sigma = loglogistic_activation(output)
        loss = logistic_nll_loss(mu, log_sigma, tte, events)

        batch_size = images.shape[0]
        loss_sum += loss.item() * batch_size
        n_seen += batch_size
        metric_logger.update(loss=loss.item())

        idx_list.append(idx.cpu())
        t_list.append(tte.cpu())
        e_list.append(events.cpu())
        m_list.append(mu.cpu())
        s_list.append(torch.exp(log_sigma).cpu())

    idx_np = torch.cat(idx_list).numpy()
    t_np = torch.cat(t_list).double().numpy()
    e_np = torch.cat(e_list).double().numpy()
    m_np = torch.cat(m_list).double().numpy()
    s_np = torch.cat(s_list).double().numpy()

    # with --dist_eval each process only sees a shard: gather everything and drop the
    # duplicated samples added by DistributedSampler padding
    if misc.get_world_size() > 1 and getattr(args, 'dist_eval', False):
        gathered = misc.all_gather_object((idx_np, t_np, e_np, m_np, s_np, loss_sum, n_seen))
        idx_np = np.concatenate([g[0] for g in gathered])
        t_np = np.concatenate([g[1] for g in gathered])
        e_np = np.concatenate([g[2] for g in gathered])
        m_np = np.concatenate([g[3] for g in gathered])
        s_np = np.concatenate([g[4] for g in gathered])
        loss_sum = sum(g[5] for g in gathered)
        n_seen = sum(g[6] for g in gathered)
        _, first = np.unique(idx_np, return_index=True)
        t_np, e_np, m_np, s_np = t_np[first], e_np[first], m_np[first], s_np[first]

    stats = {'loss': loss_sum / max(n_seen, 1), 'n_samples': int(len(t_np))}
    survival_fn = logistic_survival_fn_gen(m_np, s_np)
    for i, eval_time in enumerate(eval_times):
        c_index = concordance_index(eval_time, t_np, m_np, e_np)
        ibs = integrated_brier_score(survival_fn, t_np, e_np, t_max=eval_time)
        print('* [{mode}] c-index {c:.4f}  ibs {ibs:.4f}  at tau = {t:g} years'.format(
            mode=mode, c=c_index, ibs=ibs, t=eval_time))
        stats['c-index@{:g}'.format(eval_time)] = c_index
        stats['ibs@{:g}'.format(eval_time)] = ibs
        if i == 0:
            stats['c-index_scores'] = c_index
            stats['ibs_scores'] = ibs
            stats['eval_times'] = float(eval_time)

    return stats
