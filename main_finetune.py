# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# MAE: https://github.com/facebookresearch/mae
# RETFound: https://github.com/rmaphoh/RETFound
# --------------------------------------------------------

import argparse
import datetime
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

from timm.models.layers import trunc_normal_

import util.lr_decay as lrd
import util.misc as misc
from util.pos_embed import interpolate_pos_embed
from util.misc import NativeScalerWithGradNormCount as NativeScaler

from models import vision_transformer as models_vit
from engine_finetune import train_one_epoch, evaluate

from util.datasets import SurvDataSet


def get_args_parser():
    parser = argparse.ArgumentParser('RETFound Plus fine-tuning for time-to-event prediction')
    parser.add_argument('--batch_size', default=16, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus)')
    parser.add_argument('--epochs', default=50, type=int)
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')

    # Model parameters
    parser.add_argument('--model', default='retfound_plus', type=str, metavar='MODEL',
                        help='Name of model to train (a factory function in models/vision_transformer.py)')
    parser.add_argument('--input_size', default=224, type=int,
                        help='images input size')
    parser.add_argument('--drop_path', type=float, default=0.2, metavar='PCT',
                        help='Drop path rate (default: 0.2)')

    # Optimizer parameters
    parser.add_argument('--clip_grad', type=float, default=None, metavar='NORM',
                        help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')
    parser.add_argument('--blr', '--lr', dest='blr', type=float, default=2e-4, metavar='LR',
                        help='base learning rate (default: 2e-4). It is used directly as the peak learning rate '
                             'and is NOT scaled by the batch size; --lr is an alias of --blr')
    parser.add_argument('--layer_decay', type=float, default=0.65,
                        help='layer-wise lr decay from ELECTRA/BEiT')
    parser.add_argument('--min_lr', type=float, default=1e-6, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')
    parser.add_argument('--warmup_epochs', type=int, default=10, metavar='N',
                        help='epochs to warmup LR')

    # Fine-tuning params
    parser.add_argument('--finetune', type=str, default='', metavar='PATH',
                        help='pre-trained RETFound Plus checkpoint to fine-tune from')
    parser.add_argument('--task', default='', type=str,
                        help='task name, used as the output sub-folder, e.g. dr_incidence')

    # Evaluation parameters
    parser.add_argument('--eval_times', type=float, nargs='+', default=[5.0, 10.0],
                        help='truncation times tau (in the unit of tte, i.e. years) at which C-index and IBS are '
                             'computed. The FIRST value is used to select the best epoch. '
                             'Default: 5 10 (results are reported at 5 years; tau = 10 years is the default '
                             'cutoff in the paper)')

    # Dataset parameters
    parser.add_argument('--data_path', type=str, required=True,
                        help='dataset path (contains images/, train.csv and val.csv)')

    parser.add_argument('--output_dir', default='./output_dir',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default='./output_dir/log',
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='',
                        help='resume from a fine-tuned checkpoint (checkpoint-latest.pth to continue training, '
                             'or checkpoint-best.pth together with --eval)')

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true',
                        help='Perform evaluation only (requires --resume)')
    parser.add_argument('--dist_eval', action='store_true', default=False,
                        help='Enable distributed evaluation (predictions are gathered from all GPUs before '
                             'computing the metrics)')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    parser.add_argument('--savemodel', action='store_true', dest='savemodel',
                        help='Save checkpoints (default: on)')
    parser.add_argument('--no_savemodel', action='store_false', dest='savemodel',
                        help='Do not save checkpoints')
    parser.set_defaults(savemodel=True)
    return parser


def load_pretrained_weights(model, path):
    """
    Load a pre-trained encoder and fail loudly if the backbone weights do not match.
    Handles checkpoints stored under 'model' / 'state_dict' / 'student' / 'teacher' and
    keys prefixed with 'module.' and / or 'backbone.'.
    """
    checkpoint = misc.torch_load(path, map_location='cpu')
    print("Load pre-trained checkpoint from: %s" % path)

    checkpoint_model = checkpoint
    if isinstance(checkpoint, dict):
        for key in ['model', 'state_dict', 'student', 'teacher']:
            if key in checkpoint and isinstance(checkpoint[key], dict):
                print("Using weights stored under '%s'" % key)
                checkpoint_model = checkpoint[key]
                break

    checkpoint_model = {(k[len('module.'):] if k.startswith('module.') else k): v
                        for k, v in checkpoint_model.items()}
    if any(k.startswith('backbone.') for k in checkpoint_model):
        checkpoint_model = {k[len('backbone.'):]: v for k, v in checkpoint_model.items()
                            if k.startswith('backbone.')}

    state_dict = model.state_dict()
    for k in list(checkpoint_model.keys()):
        if k.startswith('head.') and (k not in state_dict or checkpoint_model[k].shape != state_dict[k].shape):
            print(f"Removing key {k} from pretrained checkpoint")
            del checkpoint_model[k]

    # interpolate position embedding
    interpolate_pos_embed(model, checkpoint_model)

    msg = model.load_state_dict(checkpoint_model, strict=False)
    print(msg)
    missing = [k for k in msg.missing_keys if not k.startswith('head.')]
    if missing:
        raise RuntimeError('Pre-trained checkpoint does not match the model, missing keys: %s' % missing)

    # manually initialize the survival head
    trunc_normal_(model.head.weight, std=2e-5)
    torch.nn.init.zeros_(model.head.bias)


def main(args):
    if args.eval and not args.resume:
        raise ValueError('--eval requires --resume pointing to a fine-tuned checkpoint (e.g. checkpoint-best.pth)')

    misc.init_distributed_mode(args)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    cudnn.benchmark = True

    num_tasks = misc.get_world_size()
    global_rank = misc.get_rank()

    if args.output_dir and global_rank == 0:
        os.makedirs(os.path.join(args.output_dir, args.task), exist_ok=True)

    dataset_val = SurvDataSet(args, is_train=False)
    if args.dist_eval and num_tasks > 1:
        if len(dataset_val) % num_tasks != 0:
            print('Distributed evaluation: the eval set is not divisible by the number of processes; '
                  'padded duplicates are removed before computing the metrics.')
        sampler_val = torch.utils.data.DistributedSampler(
            dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False)
    else:
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    model = models_vit.__dict__[args.model](
        img_size=args.input_size,
        num_classes=2,  # outputs (mu, log_sigma) of the log-logistic survival model
        drop_path_rate=args.drop_path,
    )

    if args.finetune and not args.eval:
        load_pretrained_weights(model, args.finetune)

    model.to(device)

    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params (M): %.2f' % (n_parameters / 1.e6))

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    # The learning rate is NOT scaled by the batch size: lr == blr
    args.lr = args.blr
    print("lr: %.2e (not scaled by batch size)" % args.lr)
    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module

    # build optimizer with layer-wise lr decay (lrd)
    param_groups = lrd.param_groups_lrd(model_without_ddp, args.weight_decay,
                                        no_weight_decay_list=model_without_ddp.no_weight_decay(),
                                        layer_decay=args.layer_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    loss_scaler = NativeScaler(enabled=device.type == 'cuda')  # mixed precision only on GPU

    best_score, best_epoch = misc.load_model(args=args, model_without_ddp=model_without_ddp,
                                             optimizer=optimizer, loss_scaler=loss_scaler)

    if args.eval:
        test_stats = evaluate(data_loader_val, model, device, args, eval_times=args.eval_times, mode='eval')
        if args.output_dir and misc.is_main_process():
            with open(os.path.join(args.output_dir, args.task, "eval_results.json"), mode="w",
                      encoding="utf-8") as f:
                json.dump(test_stats, f, indent=2)
        return

    dataset_train = SurvDataSet(args, is_train=True)
    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True)
    print("Sampler_train = %s" % str(sampler_train))
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )
    if len(data_loader_train) == 0:
        raise ValueError(
            'train.csv has %d valid samples (%d per process with %d process(es)), fewer than --batch_size %d. '
            'The last incomplete batch is dropped, so there is nothing to train on: use a smaller --batch_size '
            'or fewer GPUs.' % (len(dataset_train), len(sampler_train), num_tasks, args.batch_size))

    if global_rank == 0 and args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    max_score = best_score if best_score is not None else -math.inf
    best_epoch = best_epoch if best_epoch is not None else -1

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        data_loader_train.sampler.set_epoch(epoch)
        train_stats = train_one_epoch(
            model, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad,
            log_writer=log_writer,
            args=args
        )
        val_stats = evaluate(data_loader_val, model, device, args, eval_times=args.eval_times, mode='val')
        val_score = val_stats["c-index_scores"]
        if np.isfinite(val_score) and val_score > max_score:
            max_score = val_score
            best_epoch = epoch
            if args.output_dir and args.savemodel:
                misc.save_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer,
                                loss_scaler=loss_scaler, epoch=epoch, mode='best',
                                best_score=max_score, best_epoch=best_epoch)
        if args.output_dir and args.savemodel:
            misc.save_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer,
                            loss_scaler=loss_scaler, epoch=epoch, mode='latest',
                            best_score=max_score, best_epoch=best_epoch)
        if best_epoch >= 0:
            print("Best epoch = %d, best val c-index@%g = %.4f" % (best_epoch, args.eval_times[0], max_score))
        else:
            print("No valid val c-index yet (no comparable pairs before tau = %g)" % args.eval_times[0])

        if log_writer is not None:
            log_writer.add_scalar('perf/val_loss', val_stats['loss'], epoch)
            for t in args.eval_times:
                log_writer.add_scalar('perf/val_c-index@%g' % t, val_stats['c-index@%g' % t], epoch)
                log_writer.add_scalar('perf/val_ibs@%g' % t, val_stats['ibs@%g' % t], epoch)

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                     **{f'val_{k}': v for k, v in val_stats.items()},
                     'epoch': epoch,
                     'best_epoch': best_epoch,
                     'n_parameters': n_parameters}

        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, args.task, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    main(args)
