import tqdm
import math
import h5py
import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
from skimage.measure import label

from utils.utils import calculate_metric_percase
from utils.prompt_bank import get_prompt_groups


def getLargestCC(segmentation):
    labels = label(segmentation)
    #assert( labels.max() != 0 ) # assume at least 1 CC
    if labels.max() != 0:
        largestCC = labels == np.argmax(np.bincount(labels.flat)[1:])+1
    else:
        largestCC = segmentation
    return largestCC


def getTopKCC(segmentation, k=2):
    labels = label(segmentation)
    if labels.max() == 0 or k <= 0:
        return segmentation
    counts = np.bincount(labels.flat)
    counts[0] = 0
    keep = np.argsort(counts)[-int(k):]
    keep = keep[counts[keep] > 0]
    if keep.size == 0:
        return segmentation
    return np.isin(labels, keep)


def postprocess_prediction(args, prediction):
    nms = int(getattr(args, "nms", 1))
    if nms <= 0:
        return prediction
    if args.dataset == "/KiTS_Kidney":
        if nms >= 2:
            return getTopKCC(prediction, k=nms)
        return prediction
    return getLargestCC(prediction)


def has_validation_split(args):
    if args.dataset == "/ACDC_LV":
        # The existing ACDC training loader combines train.list and val.list.
        return False
    root = Path(args.data_path) / args.dataset.strip("/")
    if "BraTS" in args.dataset:
        root = root / "data"
    val_list = root / "val.list"
    if not val_list.is_file():
        return False

    def read_ids(name):
        return set((root / name).read_text(encoding="utf-8").split())

    val_ids = read_ids("val.list")
    if not val_ids or val_ids & (read_ids("train.list") | read_ids("test.list")):
        raise ValueError(f"Validation cases must be nonempty and disjoint from train and test: {val_list}")
    return True


def test_single_case(model, prompt_maker, image, stride_xy, stride_z, patch_size,
                     num_classes, decoder="mean"):
    device = next(model.parameters()).device
    w, h, d = image.shape

    # if the size of image is less than patch_size, then padding it
    add_pad = False
    if w < patch_size[0]:
        w_pad = patch_size[0]-w
        add_pad = True
    else:
        w_pad = 0
    if h < patch_size[1]:
        h_pad = patch_size[1]-h
        add_pad = True
    else:
        h_pad = 0
    if d < patch_size[2]:
        d_pad = patch_size[2]-d
        add_pad = True
    else:
        d_pad = 0
    wl_pad, wr_pad = w_pad//2, w_pad-w_pad//2
    hl_pad, hr_pad = h_pad//2, h_pad-h_pad//2
    dl_pad, dr_pad = d_pad//2, d_pad-d_pad//2
    if add_pad:
        image = np.pad(image, [(wl_pad, wr_pad), (hl_pad, hr_pad), (dl_pad, dr_pad)], mode='constant', constant_values=0)
    ww, hh, dd = image.shape

    sx = math.ceil((ww - patch_size[0]) / stride_xy) + 1
    sy = math.ceil((hh - patch_size[1]) / stride_xy) + 1
    sz = math.ceil((dd - patch_size[2]) / stride_z) + 1
    # print("{}, {}, {}".format(sx, sy, sz))
    score_map = np.zeros((num_classes, ) + image.shape).astype(np.float32)
    cnt = np.zeros(image.shape).astype(np.float32)

    for x in range(0, sx):
        xs = min(stride_xy*x, ww-patch_size[0])
        for y in range(0, sy):
            ys = min(stride_xy * y, hh-patch_size[1])
            for z in range(0, sz):
                zs = min(stride_z * z, dd-patch_size[2])
                test_patch = image[xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]]
                test_patch = np.expand_dims(np.expand_dims(test_patch, axis=0), axis=0).astype(np.float32)
                test_patch = torch.from_numpy(test_patch).to(device)

                with torch.no_grad():
                    txt_embed = prompt_maker().unsqueeze(0).float()

                    outputs, _ = model(test_patch, txt_embed)
                    if decoder == "mean":
                        y = 0.5 * (outputs[0].softmax(dim=1) + outputs[1].softmax(dim=1))
                    else:
                        head = {"first": 0, "second": 1}[decoder]
                        y = outputs[head].softmax(dim=1)

                y = y.cpu().data.numpy()
                y = y[0]

                score_map[:, xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]] = score_map[:, xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]] + y
                cnt[xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]] = cnt[xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]] + 1

    score_map = score_map/np.expand_dims(cnt, axis=0)
    label_map = np.argmax(score_map, axis=0).astype(np.int64)

    if add_pad:
        label_map = label_map[wl_pad:wl_pad+w, hl_pad:hl_pad+h, dl_pad:dl_pad+d]
        score_map = score_map[:, wl_pad:wl_pad+w, hl_pad:hl_pad+h, dl_pad:dl_pad+d]
    # return label_map
    return label_map, score_map


def test_calculate_metric(args, model, prompt_maker, val=False):
    if val and not has_validation_split(args):
        raise ValueError(f"No independent validation list for {args.dataset}")
    list_name = "val.list" if val else "test.list"
    if args.dataset == "/ACDC_LV":
        args.root_path = os.path.join(args.data_path, "ACDC")
    elif args.dataset == "/MMWHS_LV500":
        args.root_path = os.path.join(args.data_path, "MMWHS_LV500")
    elif args.dataset == "/Spleen":
        args.root_path = os.path.join(args.data_path, "Spleen")
    elif args.dataset == "/KiTS_Kidney":
        args.root_path = os.path.join(args.data_path, "KiTS_Kidney")
    elif args.dataset == "/LA":
        args.root_path = os.path.join(args.data_path, "LA")
    else:
        args.root_path = args.data_path + args.dataset
    if args.dataset == "/Pancreas":
        with open(os.path.join(args.root_path, list_name), 'r') as f:
            image_list = f.readlines()
        image_list = [args.root_path + "/Pancreas_h5/" + item.replace('\n', '') + "_norm.h5" for item in image_list]
    elif args.dataset == "/Lung":
        with open(os.path.join(args.root_path, list_name), 'r') as f:
            image_list = f.readlines()
        image_list = [args.root_path + "/lung_h5/" + item.replace('\n', '') + ".h5" for item in image_list]
    elif args.dataset == "/ACDC_LV":
        with open(os.path.join(args.root_path, list_name), 'r') as f:
            image_list = f.readlines()
        image_list = [args.root_path + "/data/" + item.replace('\n', '') + ".h5" for item in image_list]
    elif args.dataset == "/MMWHS_LV500":
        with open(os.path.join(args.root_path, list_name), 'r') as f:
            image_list = f.readlines()
        image_list = [
            os.path.join(args.root_path, "MMWHS_h5", item.replace('\n', '') + ".h5")
            for item in image_list
        ]
    elif args.dataset == "/Spleen":
        with open(os.path.join(args.root_path, list_name), 'r') as f:
            image_list = f.readlines()
        image_list = [
            os.path.join(args.root_path, "Spleen_h5", item.replace('\n', '') + ".h5")
            for item in image_list
        ]
    elif args.dataset == "/KiTS_Kidney":
        with open(os.path.join(args.root_path, list_name), 'r') as f:
            image_list = f.readlines()
        image_list = [
            os.path.join(args.root_path, "KiTS_Kidney_h5", item.replace('\n', '') + ".h5")
            for item in image_list
        ]
    elif args.dataset == "/LA":
        with open(os.path.join(args.root_path, list_name), 'r') as f:
            image_list = f.readlines()
        image_list = [
            os.path.join(args.root_path, "LA_h5", item.replace('\n', '') + ".h5")
            for item in image_list
        ]
    elif "BraTS" in args.dataset:
        if val:
            with open(args.root_path + '/data/val.list', 'r') as f:
                image_list = f.readlines()
        else:
            with open(args.root_path + '/data/test.list', 'r') as f:
                image_list = f.readlines()
        image_list = [args.root_path + "/data/" + item.replace('\n', '') + ".h5" for item in image_list]
    else:
        with open(os.path.join(args.root_path, list_name), 'r') as f:
            image_list = f.readlines()
        image_list = [args.root_path + "/" + item.replace('\n', '') + "/mri_norm2.h5" for item in image_list]

    if "BraTS2019" in args.dataset:
        stride_xy = 64
        stride_z = 64
    elif "Pancreas" in args.dataset:
        stride_xy = 16
        stride_z = 16
    elif "Lung" in args.dataset:
        stride_xy = 18
        stride_z = 4
    elif "ACDC_LV" in args.dataset:
        stride_xy = 32
        stride_z = 8
    elif "MMWHS_LV500" in args.dataset:
        stride_xy = 32
        stride_z = 16
    elif "Spleen" in args.dataset:
        stride_xy = 32
        stride_z = 32
    elif "KiTS_Kidney" in args.dataset:
        stride_xy = 32
        stride_z = 16
    elif args.dataset == "/LA":
        stride_xy = 32
        stride_z = 16
    else:
        stride_xy = 18
        stride_z = 4

    patch_size = args.patch_size
    avg_dice_list = []
    avg_hd95_list = []
    avg_asd_list = []
    avg_iou_list = []
    ith = 0
    for image_path in image_list:
        h5f = h5py.File(image_path, 'r')
        image = h5f['image'][:]
        label = h5f['label'][:]
        if args.dataset == "/ACDC_LV":
            label = (label == 3).astype(np.uint8)

        label_batch = torch.from_numpy(label.astype("float32"))

        prediction, _ = test_single_case(model, prompt_maker, image, stride_xy, stride_z, patch_size, num_classes=args.num_classes,
                                         decoder=getattr(args, "decoder", "mean"))
        prediction = postprocess_prediction(args, prediction)

        dice, iou, hd95, asd = calculate_metric_percase(label_batch, prediction, thr=0.5)


        if not val:
            print(dice, iou, hd95, asd)

        avg_dice_list.append(dice)
        avg_hd95_list.append(hd95)
        avg_iou_list.append(iou)
        avg_asd_list.append(asd)
        ith += 1

    avg_dice = np.mean(avg_dice_list)
    avg_hd95 = np.mean(avg_hd95_list)
    avg_iou = np.mean(avg_iou_list)
    avg_asd = np.mean(avg_asd_list)

    if not val:
        print("avg_dice: ", avg_dice)
        print("avg_hd95: ", avg_hd95)
        print("avg_iou: ", avg_iou)
        print("avg_asd: ", avg_asd)

    return avg_dice, avg_hd95


if __name__ == '__main__':
    from model.MC_CLIP import MC_Clip_3D
    from model.CLIP.clip import clip
    from model.CoOp import PromptMaker

    parser = argparse.ArgumentParser()

    parser.add_argument('--data_path', type=str, default='./data_3D',
                        help='Name of Experiment')

    parser.add_argument('--dataset', type=str, default='/Pancreas',
                        help='Name of Experiment')
    # parser.add_argument('--dataset', type=str, default='/BraTS2019',
    #                 help='Name of Experiment')
    # parser.add_argument('--dataset', type=str, default='/Lung',
    #                     help='Name of Experiment')

    parser.add_argument('--in_channels', type=int,  default=1,
                    help='output channel of network')
    parser.add_argument('--num_classes', type=int,  default=2,
                    help='output channel of network')

    parser.add_argument('--detail', type=int,  default=1,
                        help='print metrics for every samples?')
    parser.add_argument('--nms', type=int, default=0,
                        help='connected-component postprocessing (0 disables it)')

    parser.add_argument('--patch_size', type=int, nargs=3, default=[96, 96, 96],
                        help='patch size of network input')


    parser.add_argument('--model_path', type=str,
                        default="",
                        help='model weight path')
    parser.add_argument('--n_ctx', type=int, default=4,
                    help='prompt max len')
    parser.add_argument('--prompt_mode', type=str, default='auto',
                        choices=['auto', 'single', 'medical_multi'],
                        help='prompt mode; auto reads it from checkpoint when available')

    parser.add_argument('--device', type=str, default='cuda:0')

    parser.add_argument('--decoder', choices=['mean', 'first', 'second'], default='mean')
    args = parser.parse_args()

    # init clip
    Clip, _ = clip.load("ViT-B/32", device=args.device)

    checkpoint = torch.load(args.model_path, map_location=args.device)
    if args.prompt_mode == 'auto':
        args.prompt_mode = checkpoint.get('prompt_mode', 'single')
    prompts = get_prompt_groups(args.dataset, args.prompt_mode)

    prompt_maker = PromptMaker(args=args, prompts=prompts, clip_model=Clip, n_ctx=args.n_ctx).to(args.device).eval()

    # init Seg model
    model = MC_Clip_3D(args=args, n_channels=args.in_channels, n_classes=args.num_classes).to(args.device).eval()

    # load checkpoint
    model.load_state_dict(checkpoint["model_dict"])
    prompt_maker.prompt_learner.load_state_dict(checkpoint['prompt_dict'])


    print("init weight from {}".format(args.model_path))
    metric = test_calculate_metric(args, model, prompt_maker, val=False)
