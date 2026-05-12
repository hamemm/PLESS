import os
import re
import random
import numpy as np
import h5py
import pandas as pd
import torch
from scipy import ndimage
from scipy.ndimage.interpolation import zoom
from torch.utils.data import Dataset


def random_rot_flip(image, label, gt, enh=None):
    k = np.random.randint(0, 4)
    axis = np.random.randint(0, 2)
    image = np.flip(np.rot90(image, k), axis=axis).copy()
    label = np.flip(np.rot90(label, k), axis=axis).copy()
    gt = np.flip(np.rot90(gt, k), axis=axis).copy()
    if enh is not None:
        enh = np.flip(np.rot90(enh, k), axis=axis).copy()
    return image, label, gt, enh


def random_rotate(image, label, gt, cval, enh=None):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False, mode="constant", cval=cval)
    gt = ndimage.rotate(gt, angle, order=0, reshape=False, mode="constant", cval=0)
    if enh is not None:
        enh = ndimage.rotate(enh, angle, order=0, reshape=False)
    return image, label, gt, enh


class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label, gt = sample['image'], sample['label'], sample['gt']
        enh = sample.get('enh', None)

        if random.random() > 0.5:
            image, label, gt, enh = random_rot_flip(image, label, gt, enh)
        elif random.random() > 0.5:
            cval = 4 if 4 in np.unique(label) else 0
            image, label, gt, enh = random_rotate(image, label, gt, cval, enh)

        x, y = image.shape
        image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        gt = zoom(gt, (self.output_size[0] / x, self.output_size[1] / y), order=0)

        sample['image'] = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        sample['label'] = torch.from_numpy(label.astype(np.uint8))
        sample['gt'] = torch.from_numpy(gt.astype(np.uint8))

        if enh is not None:
            enh = zoom(enh, (self.output_size[0] / x, self.output_size[1] / y), order=0)
            sample['enh'] = torch.from_numpy(enh.astype(np.uint8))

        return sample


class ACDCDataSets(Dataset):
    FOLD_RANGES = {
        "fold1": range(1, 21),
        "fold2": range(21, 41),
        "fold3": range(41, 61),
        "fold4": range(61, 81),
        "fold5": range(81, 101),
    }

    def __init__(self, base_dir, split='train', transform=None, fold="fold1", sup_type="scribble",
                 train_dir="/ACDC_training_slices", val_dir="/ACDC_training_volumes",
                 enh_train_dir=None):
        self._base_dir = base_dir
        self.sample_list = []
        self.split = split
        self.sup_type = sup_type
        self.transform = transform
        self.train_dir = train_dir
        self.val_dir = val_dir
        self.enh_train_dir = enh_train_dir

        if fold not in self.FOLD_RANGES:
            raise ValueError("Unknown fold: {}. Choose from {}".format(fold, list(self.FOLD_RANGES)))
        all_cases = ["patient{:0>3}".format(i) for i in range(1, 101)]
        test_ids = ["patient{:0>3}".format(i) for i in self.FOLD_RANGES[fold]]
        train_ids = [i for i in all_cases if i not in test_ids]

        self.catagory_list = pd.read_excel(os.path.join(self._base_dir, 'slice_classification.xlsx'))
        self.catagory_list.set_index('slice', inplace=True)
        self.catagory_list = self.catagory_list.astype(bool)

        if self.split == 'train':
            all_slices = os.listdir(self._base_dir + self.train_dir)
            for ids in train_ids:
                self.sample_list.extend([x for x in all_slices if re.match('{}.*'.format(ids), x)])
        elif self.split == 'val':
            all_volumes = os.listdir(self._base_dir + self.val_dir)
            for ids in test_ids:
                self.sample_list.extend([x for x in all_volumes if re.match('{}.*'.format(ids), x)])
        print("total {} {} samples".format(len(self.sample_list), split))

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        case = self.sample_list[idx]
        if self.split == "train":
            with h5py.File(self._base_dir + self.train_dir + "/{}".format(case), 'r') as h5f:
                sample = {
                    'image': h5f['image'][:],
                    'label': h5f[self.sup_type][:],
                    'gt': h5f['label'][:],
                    'category': torch.from_numpy(self.catagory_list.loc[case].values)
                }
            if self.enh_train_dir is not None:
                with h5py.File(self._base_dir + self.enh_train_dir + "/{}".format(case), 'r') as h5f_enh:
                    sample['enh'] = h5f_enh['scribble'][:]
            if self.transform:
                sample = self.transform(sample)
        else:
            with h5py.File(self._base_dir + self.val_dir + "/{}".format(case), 'r') as h5f:
                image = h5f['image'][:]
                label = h5f['label'][:]
            sample = {'image': image, 'label': label.astype(np.int8)}
        sample["idx"] = case
        return sample


class MSCMRDataSets(Dataset):
    TRAIN_IDS = ["patient{:0>2}".format(i) for i in
                 [13, 14, 15, 18, 19, 20, 21, 22, 24, 25, 26, 27, 2, 31, 32, 34, 37, 39, 42, 44, 45, 4, 6, 7, 9]]
    TEST_IDS = ["patient{:0>2}".format(i) for i in [1, 29, 36, 41, 8]]

    def __init__(self, base_dir, split='train', transform=None, fold="fold1", sup_type="scribble",
                 train_dir="/MSCMR_training_slices", val_dir="/MSCMR_validation_volumes",
                 enh_train_dir=None):
        self._base_dir = base_dir
        self.sample_list = []
        self.split = split
        self.sup_type = sup_type
        self.transform = transform
        self.train_dir = train_dir
        self.val_dir = val_dir
        self.enh_train_dir = enh_train_dir

        self.catagory_list = pd.read_excel(os.path.join(self._base_dir, 'slice_classification.xlsx'))
        self.catagory_list.set_index('slice', inplace=True)
        self.catagory_list = self.catagory_list.astype(bool)

        if self.split == 'train':
            all_slices = os.listdir(self._base_dir + self.train_dir)
            for ids in self.TRAIN_IDS:
                self.sample_list.extend([x for x in all_slices if re.match('{}.*'.format(ids), x)])
        elif self.split == 'val':
            all_volumes = os.listdir(self._base_dir + self.val_dir)
            for ids in self.TEST_IDS:
                self.sample_list.extend([x for x in all_volumes if re.match('{}.*'.format(ids), x)])
        print("total {} {} samples".format(len(self.sample_list), split))

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        case = self.sample_list[idx]
        if self.split == "train":
            with h5py.File(self._base_dir + self.train_dir + "/{}".format(case), 'r') as h5f:
                sample = {
                    'image': h5f['image'][:],
                    'label': h5f[self.sup_type][:],
                    'gt': h5f['label'][:],
                    'category': torch.from_numpy(self.catagory_list.loc[case].values)
                }
            if self.enh_train_dir is not None:
                with h5py.File(self._base_dir + self.enh_train_dir + "/{}".format(case), 'r') as h5f_enh:
                    sample['enh'] = h5f_enh['scribble'][:]
            if self.transform:
                sample = self.transform(sample)
        else:
            with h5py.File(self._base_dir + self.val_dir + "/{}".format(case), 'r') as h5f:
                image = h5f['image'][:]
                label = h5f['label'][:]
            sample = {'image': image, 'label': label.astype(np.int8)}
        sample["idx"] = case
        return sample
