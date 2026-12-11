import os
import h5py
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader


class build_Dataset(Dataset):
    def __init__(self, data_dir, split, transform=None, model="None",
                 labeled_slice=None):
        self.data_dir = data_dir
        self.split = split
        self.transform = transform
        self.sample_list = []
        self.model = model
        self.labeled_slice = labeled_slice
        self.binary_label_id = None

        if self.split == "train_Pancreas":
            labeled_path = os.path.join(self.data_dir + "/train.list")
            with open(labeled_path, 'r') as f:
                self.image_list = f.readlines()
            self.image_list = [item.replace('\n','') for item in self.image_list]
            self.sample_list = [self.data_dir + "/Pancreas_h5/" + image_name + "_norm.h5" for image_name in self.image_list]
            print("train_Pancreas total {} samples".format(len(self.sample_list)))
        elif self.split == "train_BraTS2019":
            labeled_path = os.path.join(self.data_dir + "/data/train.list")
            with open(labeled_path, 'r') as f:
                self.image_list = f.readlines()
            self.image_list = [item.replace('\n', '') for item in self.image_list]
            self.sample_list = [self.data_dir + "/data/" + image_name + ".h5" for image_name in self.image_list]
            print("train_BraTS2019 total {} samples".format(len(self.sample_list)))
        elif self.split == "train_Lung":
            labeled_path = os.path.join(self.data_dir + "/train.list")
            with open(labeled_path, 'r') as f:
                self.image_list = f.readlines()
            self.image_list = [item.replace('\n', '') for item in self.image_list]
            self.sample_list = [self.data_dir + "/lung_h5/" + image_name + ".h5" for image_name in self.image_list]
            print("train_Lung total {} samples".format(len(self.sample_list)))
        elif self.split == "train_LA":
            labeled_path = os.path.join(self.data_dir, "train.list")
            with open(labeled_path, 'r') as f:
                self.image_list = f.readlines()
            self.image_list = [item.replace('\n', '') for item in self.image_list if item.strip()]
            self.sample_list = [
                os.path.join(self.data_dir, "LA_h5", image_name + ".h5")
                for image_name in self.image_list
            ]
            print("train_LA total {} samples".format(len(self.sample_list)))
        elif self.split == "train_ACDC_LV":
            self.image_list = []
            for list_name in ("train.list", "val.list"):
                labeled_path = os.path.join(self.data_dir, list_name)
                if os.path.exists(labeled_path):
                    with open(labeled_path, 'r') as f:
                        self.image_list.extend(f.readlines())
            self.image_list = [item.replace('\n', '') for item in self.image_list if item.strip()]
            self.sample_list = [self.data_dir + "/data/" + image_name + ".h5" for image_name in self.image_list]
            self.binary_label_id = 3
            print("train_ACDC_LV total {} samples".format(len(self.sample_list)))
        elif self.split == "train_MMWHS_LV500":
            labeled_path = os.path.join(self.data_dir, "train.list")
            with open(labeled_path, 'r') as f:
                self.image_list = f.readlines()
            self.image_list = [item.replace('\n', '') for item in self.image_list if item.strip()]
            self.sample_list = [
                os.path.join(self.data_dir, "MMWHS_h5", image_name + ".h5")
                for image_name in self.image_list
            ]
            print("train_MMWHS_LV500 total {} samples".format(len(self.sample_list)))
        elif self.split == "train_Spleen":
            labeled_path = os.path.join(self.data_dir, "train.list")
            with open(labeled_path, 'r') as f:
                self.image_list = f.readlines()
            self.image_list = [item.replace('\n', '') for item in self.image_list if item.strip()]
            self.sample_list = [
                os.path.join(self.data_dir, "Spleen_h5", image_name + ".h5")
                for image_name in self.image_list
            ]
            print("train_Spleen total {} samples".format(len(self.sample_list)))
        elif self.split == "train_KiTS_Kidney":
            labeled_path = os.path.join(self.data_dir, "train.list")
            with open(labeled_path, 'r') as f:
                self.image_list = f.readlines()
            self.image_list = [item.replace('\n', '') for item in self.image_list if item.strip()]
            self.sample_list = [
                os.path.join(self.data_dir, "KiTS_Kidney_h5", image_name + ".h5")
                for image_name in self.image_list
            ]
            print("train_KiTS_Kidney total {} samples".format(len(self.sample_list)))

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        case = self.sample_list[idx]
        h5f = h5py.File(case, 'r')
        image = h5f['image'][:]
        label = h5f['label'][:]
        if self.binary_label_id is not None:
            label = (label == self.binary_label_id).astype(np.uint8)
        sample = {'image': image, 'label': label}
        if self.labeled_slice is not None:
            sample['is_labeled'] = idx < self.labeled_slice
        if self.transform:
            sample = self.transform(sample)
        return sample
