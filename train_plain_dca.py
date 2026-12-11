import argparse
import logging
import os
import random
import shutil
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from dataloader.dataset import build_Dataset
from dataloader.TwoStreamBatchSampler import TwoStreamBatchSampler
from trainer_plain_dca import Trainer
from utils.transforms import ForegroundAwareRandomCrop, RandomRotFlip, ToTensor
from utils.utils import patients_to_slices
from prediction import has_validation_split


parser = argparse.ArgumentParser()
parser.add_argument('--data_path', type=str, default='./data_3D',
                    help='dataset root path')
parser.add_argument('--dataset', type=str, default='/Pancreas',
                    help='dataset name')
parser.add_argument('--labeled_num', type=int, default=20,
                    help='label setting used by patients_to_slices')
parser.add_argument('--decoder', choices=['mean', 'first', 'second'], default='mean',
                    help='decoder probabilities used for validation')
parser.add_argument('--nms', type=int, default=0,
                    help='apply largest connected component during validation')
parser.add_argument('--in_channels', type=int, default=1,
                    help='network input channels')
parser.add_argument('--num_classes', type=int, default=2,
                    help='number of segmentation classes')
parser.add_argument('--patch_size', type=int, nargs=3, default=[96, 96, 96],
                    help='network input patch size')
parser.add_argument('--batch_size', type=int, default=4,
                    help='batch size per GPU')
parser.add_argument('--labeled_bs', type=int, default=2,
                    help='labeled batch size per GPU')
parser.add_argument('--seed', type=int, default=42,
                    help='random seed')
parser.add_argument('--base_lr', type=float, default=0.01,
                    help='segmentation network learning rate')
parser.add_argument('--max_iterations', type=int, default=30000,
                    help='maximum training iterations')
parser.add_argument('--mixed_iterations', type=int, default=10000,
                    help='start reliable DCA after this iteration')
parser.add_argument('--eval_start_iter', type=int, default=4000,
                    help='start validation after this iteration')
parser.add_argument('--eval_interval', type=int, default=200,
                    help='validation interval in iterations')
parser.add_argument('--save_last', action='store_true',
                    help='save final checkpoint after training')
parser.add_argument('--debug_stop_iter', type=int, default=-1,
                    help='save Last_Model and exit at this iteration; -1 disables it')
parser.add_argument('--snapshot_root', type=str, default='./Results',
                    help='root directory for experiment outputs')
parser.add_argument('--exp_name', type=str, default='',
                    help='experiment directory name; empty uses an automatic method name')
parser.add_argument('--num_workers', type=int, default=1,
                    help='number of dataloader workers')
parser.add_argument('--n_fold', type=int, default=1,
                    help='number of folds to run')
parser.add_argument('--consistency_rampup', type=float, default=200.0,
                    help='consistency ramp-up length')
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--temperature', type=float, default=0.1,
                    help='kept for compatibility with the original parser')
parser.add_argument('--consistency', type=float, default=0.1,
                    help='global semi-supervised consistency weight')
parser.add_argument('--cog_weight', type=float, default=0.0,
                    help='deprecated; CSA/cog loss is replaced by RT-CL')
parser.add_argument('--loss_weit', type=float, default=1.0,
                    help='kept for compatibility with model/loss code')
parser.add_argument('--n_ctx', type=int, default=4,
                    help='prompt context length')
parser.add_argument('--prompt_mode', type=str, default='medical_multi',
                    choices=['single', 'medical_multi'],
                    help='text prompt mode')

# EMA soft pseudo FG base.
parser.add_argument('--ema_decay', type=float, default=0.99,
                    help='EMA teacher decay')
parser.add_argument('--soft_pseudo_temperature', type=float, default=1.0,
                    help='temperature for EMA soft pseudo labels')
parser.add_argument('--foreground_crop_prob', type=float, default=0.7,
                    help='probability of sampling a labeled crop around foreground')

# RT-CL: region-level text-visual prototype calibration.
parser.add_argument('--rtcl_weight', type=float, default=0.1,
                    help='RT-CL loss weight')
parser.add_argument('--rtcl_temperature', type=float, default=0.2,
                    help='RT-CL contrastive temperature')
parser.add_argument('--rtcl_proto_momentum', type=float, default=0.9,
                    help='visual prototype bank momentum')
parser.add_argument('--rtcl_text_alpha', type=float, default=0.5,
                    help='text/visual fused prototype text ratio')
parser.add_argument('--rtcl_fg_weight', type=float, default=2.0,
                    help='foreground class weight in RT-CL')
parser.add_argument('--rtcl_bg_weight', type=float, default=0.25,
                    help='background class weight in RT-CL')

# TUR-DCA: text-guided uncertainty rectification and reliable mixed DCA.
parser.add_argument('--tur_weight', type=float, default=1.0,
                    help='TUR soft pseudo consistency weight before global consistency')
parser.add_argument('--tur_fg_conf_thresh', type=float, default=0.50,
                    help='foreground pseudo confidence threshold')
parser.add_argument('--tur_bg_conf_thresh', type=float, default=0.70,
                    help='background pseudo confidence threshold')
parser.add_argument('--tur_reliability_thresh', type=float, default=0.0,
                    help='minimum semantic reliability')
parser.add_argument('--tur_fg_ce_weight', type=float, default=1.0,
                    help='foreground CE weight in TUR')
parser.add_argument('--tur_bg_ce_weight', type=float, default=0.1,
                    help='background CE weight in TUR')
parser.add_argument('--tur_dice_weight', type=float, default=1.0,
                    help='foreground soft Dice weight in TUR')
parser.add_argument('--tur_bg_to_fg_ratio', type=float, default=3.0,
                    help='max reliable background voxels per reliable foreground voxel')
parser.add_argument('--tur_bg_fallback_ratio', type=float, default=0.01,
                    help='background keep ratio when no reliable foreground exists')
parser.add_argument('--tur_reliability_mode', type=str, default='auto',
                    choices=['auto', 'confidence', 'confidence_text', 'confidence_hn', 'confidence_text_hn'],
                    help='TUR reliability components used for ablation')
parser.add_argument('--tur_dca_weight', type=float, default=1.0,
                    help='reliable DCA mixed loss weight')
parser.add_argument('--dca_update_mode', type=str, default='weak',
                    choices=['both', 'weak'],
                    help='DCA update mode: both uses both heads; weak uses only the poorer supervised head')
parser.add_argument('--dca_ramp_mode', type=str, default='none',
                    choices=['linear', 'none'],
                    help='linear keeps the DCA ramp; none applies full DCA weight after mixed_iterations')
parser.add_argument('--tur_dca_rampup_iters', type=int, default=1000,
                    help='reliable DCA ramp-up length after mixed_iterations')
parser.add_argument('--tur_dca_min_fg_ratio', type=float, default=1e-5,
                    help='skip reliable DCA when reliable foreground is too sparse')
parser.add_argument('--hard_negative_mode', type=str, default='hard',
                    choices=['off', 'hard', 'soft'],
                    help='hard-negative semantic mode: off disables negative prototypes; hard gates foreground by margin; soft softly reweights reliability by margin')
parser.add_argument('--hard_negative_margin', type=float, default=0.0,
                    help='minimum foreground-vs-hard-negative text margin')
parser.add_argument('--hard_negative_fg_conf_thresh', type=float, default=0.60,
                    help='foreground confidence threshold when hard-negative gating is enabled')
parser.add_argument('--hard_negative_bg_conf_thresh', type=float, default=0.80,
                    help='background confidence threshold when hard-negative gating is enabled')
parser.add_argument('--semantic_log_interval', type=int, default=100,
                    help='diagnostic log interval for RT-CL/TUR-DCA')

args = parser.parse_args()
args.method = 'ema_soft_fg_rtcl_turdca'
if args.prompt_mode == 'medical_multi':
    args.method += '_mp'
if args.hard_negative_mode == 'hard':
    args.method += '_hn'
elif args.hard_negative_mode == 'soft':
    args.method += '_soft_hn'
if args.tur_reliability_mode != 'auto':
    args.method += '_' + args.tur_reliability_mode
if args.dca_update_mode == 'weak':
    args.method += '_weakdca'
if args.dca_ramp_mode == 'none':
    args.method += '_noramp'
args.method += '_plaindca'


def get_dataset_tag(dataset):
    return dataset.strip('/').replace('/', '_')


def worker_init_fn(worker_id):
    random.seed(args.seed + worker_id)


def build_crop_transform(patch_size):
    return ForegroundAwareRandomCrop(
        patch_size,
        foreground_prob=args.foreground_crop_prob,
        use_unlabeled_labels=False,
    )


def save_last_checkpoint(trainer, snapshot_path, iter_num):
    save_last = os.path.join(snapshot_path, 'Last_Model_iter_' + str(iter_num) + '.pth')
    checkpoint = {
        'model_dict': trainer.ema_model.state_dict(),
        'prompt_dict': trainer.prompt_maker.prompt_learner.state_dict(),
        'prompt_mode': args.prompt_mode,
        'hard_negative_mode': args.hard_negative_mode,
        'tur_reliability_mode': args.tur_reliability_mode,
        'ema_model_dict': trainer.ema_model.state_dict(),
        'student_model_dict': trainer.model.state_dict(),
        'visual_prototypes': trainer.visual_prototypes.detach().cpu(),
        'prototype_initialized': trainer.prototype_initialized.detach().cpu(),
        'eval_model': 'ema_teacher',
        'method': args.method,
    }
    torch.save(checkpoint, save_last)
    logging.info('saved last checkpoint to {}'.format(save_last))


def build_train_dataset(args, labeled_slice):
    if args.dataset == '/Pancreas':
        return build_Dataset(
            data_dir=args.data_path + args.dataset,
            split='train_Pancreas',
            transform=transforms.Compose([build_crop_transform(args.patch_size), ToTensor()]),
            labeled_slice=labeled_slice,
        )
    if args.dataset == '/BraTS2019':
        return build_Dataset(
            data_dir=args.data_path + args.dataset,
            split='train_BraTS2019',
            transform=transforms.Compose([RandomRotFlip(), build_crop_transform(args.patch_size), ToTensor()]),
            labeled_slice=labeled_slice,
        )
    if args.dataset == '/Lung':
        return build_Dataset(
            data_dir=args.data_path + args.dataset,
            split='train_Lung',
            transform=transforms.Compose([RandomRotFlip(), build_crop_transform(args.patch_size), ToTensor()]),
            labeled_slice=labeled_slice,
        )
    if args.dataset == '/LA':
        return build_Dataset(
            data_dir=os.path.join(args.data_path, 'LA'),
            split='train_LA',
            transform=transforms.Compose([RandomRotFlip(), build_crop_transform(args.patch_size), ToTensor()]),
            labeled_slice=labeled_slice,
        )
    if args.dataset == '/ACDC_LV':
        return build_Dataset(
            data_dir=os.path.join(args.data_path, 'ACDC'),
            split='train_ACDC_LV',
            transform=transforms.Compose([build_crop_transform(args.patch_size), ToTensor()]),
            labeled_slice=labeled_slice,
        )
    if args.dataset == '/MMWHS_LV500':
        return build_Dataset(
            data_dir=os.path.join(args.data_path, 'MMWHS_LV500'),
            split='train_MMWHS_LV500',
            transform=transforms.Compose([RandomRotFlip(), build_crop_transform(args.patch_size), ToTensor()]),
            labeled_slice=labeled_slice,
        )
    if args.dataset == '/Spleen':
        return build_Dataset(
            data_dir=os.path.join(args.data_path, 'Spleen'),
            split='train_Spleen',
            transform=transforms.Compose([RandomRotFlip(), build_crop_transform(args.patch_size), ToTensor()]),
            labeled_slice=labeled_slice,
        )
    if args.dataset == '/KiTS_Kidney':
        return build_Dataset(
            data_dir=os.path.join(args.data_path, 'KiTS_Kidney'),
            split='train_KiTS_Kidney',
            transform=transforms.Compose([RandomRotFlip(), build_crop_transform(args.patch_size), ToTensor()]),
            labeled_slice=labeled_slice,
        )
    raise ValueError('Unsupported dataset: {}'.format(args.dataset))


def validate_two_stream_split(args, total_slices, labeled_slice):
    unlabeled_count = total_slices - labeled_slice
    secondary_batch_size = args.batch_size - args.labeled_bs
    logging.info(
        'dataset split: dataset={}, labeled_num={}, total={}, labeled={}, '
        'unlabeled={}, batch_size={}, labeled_bs={}'.format(
            args.dataset,
            args.labeled_num,
            total_slices,
            labeled_slice,
            unlabeled_count,
            args.batch_size,
            args.labeled_bs,
        )
    )
    if args.labeled_bs <= 0 or args.labeled_bs >= args.batch_size:
        raise ValueError(
            'Invalid two-stream batch config: labeled_bs={} must be > 0 '
            'and < batch_size={} so each batch has unlabeled samples.'.format(
                args.labeled_bs, args.batch_size)
        )
    if labeled_slice <= 0:
        raise ValueError(
            'Invalid labeled split: patients_to_slices({}, {}) returned {}.'.format(
                args.dataset, args.labeled_num, labeled_slice)
        )
    if labeled_slice >= total_slices:
        raise ValueError(
            'No unlabeled samples left for TwoStreamBatchSampler: dataset={} '
            'labeled_num={} maps to labeled_slice={}, but only {} training '
            'samples were loaded. Check the dataset train.list/val.list split '
            'or use a smaller --labeled_num.'.format(
                args.dataset, args.labeled_num, labeled_slice, total_slices)
        )
    if unlabeled_count < secondary_batch_size:
        raise ValueError(
            'Not enough unlabeled samples for one batch: unlabeled_count={} '
            'but secondary_batch_size=batch_size-labeled_bs={}. Use a smaller '
            '--labeled_num, lower --batch_size, or lower --labeled_bs.'.format(
                unlabeled_count, secondary_batch_size)
        )


def train(args, snapshot_path):
    use_validation = has_validation_split(args)
    if not use_validation:
        logging.info('No independent validation list. Saving the final checkpoint.')
    trainer = Trainer(args)
    labeled_slice = patients_to_slices(args.dataset, args.labeled_num)
    train_dataset = build_train_dataset(args, labeled_slice)

    total_slices = len(train_dataset)
    validate_two_stream_split(args, total_slices, labeled_slice)
    labeled_idxs = list(range(0, labeled_slice))
    unlabeled_idxs = list(range(labeled_slice, total_slices))
    batch_sampler = TwoStreamBatchSampler(
        labeled_idxs,
        unlabeled_idxs,
        args.batch_size,
        args.batch_size - args.labeled_bs,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=batch_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )

    logging.info('{} iterations per epoch'.format(len(train_loader)))
    max_epoch = args.max_iterations // len(train_loader) + 1
    iterator = tqdm(range(max_epoch), ncols=70)
    iter_num = 0

    for _ in iterator:
        for _, sampled_batch in enumerate(train_loader):
            volume_batch = sampled_batch['image'].to(args.device)
            label_batch = sampled_batch['label'].to(args.device)
            trainer.train(volume_batch, label_batch, iter_num)
            iter_num += 1

            if use_validation and iter_num > args.eval_start_iter and iter_num % args.eval_interval == 0:
                trainer.test(snapshot_path, iter_num)
            if args.debug_stop_iter > 0 and iter_num >= args.debug_stop_iter:
                save_last_checkpoint(trainer, snapshot_path, iter_num)
                logging.info('debug_stop_iter {} reached; exiting training'.format(args.debug_stop_iter))
                return
            if iter_num >= args.max_iterations:
                if args.save_last or not use_validation:
                    save_last_checkpoint(trainer, snapshot_path, iter_num)
                return


if __name__ == '__main__':
    for fold in range(args.n_fold):
        random.seed(fold * 5 + args.seed)
        np.random.seed(fold * 10 + args.seed)
        torch.manual_seed(fold * 100 + args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(fold * 1000 + args.seed)

        exp_name = args.exp_name
        if not exp_name:
            exp_name = 'result_{}_{}_{}'.format(
                get_dataset_tag(args.dataset),
                args.labeled_num,
                args.method,
            )
        snapshot_path = os.path.join(args.snapshot_root, exp_name, 'fold_' + str(fold))

        os.makedirs(snapshot_path, exist_ok=True)
        code_path = os.path.join(snapshot_path, 'code')
        if os.path.exists(code_path):
            shutil.rmtree(code_path)
        os.makedirs(code_path, exist_ok=True)

        for src, dst in [
            ('train_plain_dca.py', 'train_plain_dca.py'),
            ('trainer_plain_dca.py', 'trainer_plain_dca.py'),
            ('prediction.py', 'prediction.py'),
            (os.path.join('dataloader', 'dataset.py'), 'dataset.py'),
            (os.path.join('utils', 'transforms.py'), 'transforms.py'),
            (os.path.join('utils', 'utils.py'), 'utils.py'),
            (os.path.join('utils', 'prompt_bank.py'), 'prompt_bank.py'),
        ]:
            shutil.copyfile(src, os.path.join(code_path, dst))

        logging.basicConfig(
            filename=os.path.join(snapshot_path, 'log.txt'),
            level=logging.INFO,
            filemode='w',
            format='[%(asctime)s.%(msecs)03d] %(message)s',
            datefmt='%H:%M:%S',
        )
        logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
        logging.info(str(args))

        train(args, snapshot_path)
