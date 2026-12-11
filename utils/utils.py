import torch
import numpy as np
from medpy import metric
import torch.nn.functional as F
import matplotlib.pyplot as plt
from hausdorff import hausdorff_distance
from scipy.spatial.distance import cdist
from scipy.spatial.distance import directed_hausdorff


def calculate_metric_percase(y_true, y_pred, thr=0.5):
    y_true = y_true.to(torch.float32).cpu().detach().numpy().astype(bool)
    y_pred = (y_pred > thr).astype(bool)

    if y_pred.sum() == 0:
        dice = 0
        jc = 0
        hd = 100
        asd = 100
    else:
        dice = metric.binary.dc(y_pred, y_true)
        jc = metric.binary.jc(y_pred, y_true)
        hd = metric.binary.hd95(y_pred, y_true)
        asd = metric.binary.asd(y_pred, y_true)
    return dice, jc, hd, asd



def patients_to_slices(dataset, patiens_num):
    ref_dict = {}
    dataset_name = dataset.strip("/")
    if "ACDC_LV" in dataset:
        ref_dict = {"5": 8, "10": 16, "20": 32, "30": 48, "40": 64}
    elif "ACDC" in dataset:
        ref_dict = {"3": 68, "7": 136,
                    "14": 256, "21": 396, "28": 512, "35": 664, "140": 1312}
    elif "tumor" in dataset:
        ref_dict = {"30": 435}
    elif "ISIC" in dataset:
        ref_dict = {"30": 622}
    elif "LA_Seg_Training" in dataset:
        ref_dict = {"5": 4, "10": 8, "20": 16, "30": 24, "40": 32}
    elif "Pancreas" in dataset:
        ref_dict = {"5": 3, "10": 6, "20": 12, "30": 18}

    elif "BraTS" in dataset:
        ref_dict = {"5": 12, "10": 25, "20": 50}
    elif "Lung" in dataset:
        ref_dict = {"20": 10, "40": 20}
    elif dataset_name == "LA" or "LA_Seg" in dataset or "2018LA" in dataset:
        ref_dict = {"5": 4, "10": 8, "20": 16, "30": 24, "40": 32}
    elif "MMWHS_LV500" in dataset:
        ref_dict = {"10": 2, "20": 3, "30": 5, "40": 6}
    elif "Spleen" in dataset:
        ref_dict = {"10": 3, "20": 7, "30": 10, "40": 13}
    elif "KiTS_Kidney" in dataset:
        ref_dict = {"5": 10, "10": 21, "20": 42, "30": 63, "40": 84}
    else:
        print("Error")
    return ref_dict[str(patiens_num)]
