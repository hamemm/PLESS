import argparse
import os
import shutil
import warnings
warnings.filterwarnings('ignore')

import h5py
import numpy as np
import SimpleITK as sitk
import torch
from medpy import metric
from scipy.ndimage.interpolation import zoom
from tqdm import tqdm

from networks.net_factory import net_factory

parser = argparse.ArgumentParser()
parser.add_argument('--test_dir', type=str, required=True,
                    help='directory containing test H5 volumes (e.g. ../data/ACDC/ACDC_testing)')
parser.add_argument('--ori_img_path', type=str, default=None,
                    help='directory with .nii.gz files for voxel spacing; falls back to (1,1,1) if absent')
parser.add_argument('--exp', type=str, default='ACDC/debug')
parser.add_argument('--model', type=str, default='unet')
parser.add_argument('--fold', type=str, default='fold1')
parser.add_argument('--num_classes', type=int, default=4)
parser.add_argument('--sup_type', type=str, default='scribble')
parser.add_argument('--gpu', type=str, default='0')
FLAGS = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = FLAGS.gpu


def calculate_metric_percase(pred, gt, spacing):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() == 0 or gt.sum() == 0:
        return 0, 0, 0
    dice = metric.binary.dc(pred, gt)
    asd = metric.binary.asd(pred, gt, voxelspacing=spacing)
    hd95 = metric.binary.hd95(pred, gt, voxelspacing=spacing)
    return dice, hd95, asd


def get_spacing(case_name, ori_img_path):
    if ori_img_path:
        nii_path = os.path.join(ori_img_path, "{}.nii.gz".format(case_name))
        if os.path.exists(nii_path):
            itk = sitk.ReadImage(nii_path)
            sp = itk.GetSpacing()
            return (sp[2], sp[0], sp[1])
    return (1.0, 1.0, 1.0)


def test_single_volume(case, net, FLAGS):
    with h5py.File(os.path.join(FLAGS.test_dir, case), 'r') as h5f:
        image = h5f['image'][:]
        label = h5f['label'][:]
    prediction = np.zeros_like(label)
    size = 256
    for ind in range(image.shape[0]):
        sl = image[ind, :, :]
        x, y = sl.shape
        sl = zoom(sl, (size / x, size / y), order=0)
        inp = torch.from_numpy(sl).unsqueeze(0).unsqueeze(0).float().cuda()
        with torch.no_grad():
            out = torch.argmax(torch.softmax(net(inp), dim=1), dim=1).squeeze(0)
            prediction[ind] = zoom(out.cpu().numpy(), (x / size, y / size), order=0)

    case_name = case.replace(".h5", "")
    spacing = get_spacing(case_name, FLAGS.ori_img_path)
    first_metric = calculate_metric_percase(prediction == 1, label == 1, spacing)
    second_metric = calculate_metric_percase(prediction == 2, label == 2, spacing)
    third_metric = calculate_metric_percase(prediction == 3, label == 3, spacing)
    return first_metric, second_metric, third_metric


def Inference(FLAGS):
    image_list = sorted(f for f in os.listdir(FLAGS.test_dir) if f.endswith('.h5'))
    if not image_list:
        raise FileNotFoundError("No .h5 files found in {}".format(FLAGS.test_dir))
    print("Found {} test volumes in {}".format(len(image_list), FLAGS.test_dir))

    snapshot_path = "../model/{}_{}/{}".format(FLAGS.exp, FLAGS.fold, FLAGS.sup_type)
    test_save_path = "../model/{}_{}/{}/{}_predictions/".format(
        FLAGS.exp, FLAGS.fold, FLAGS.sup_type, FLAGS.model)
    if os.path.exists(test_save_path):
        shutil.rmtree(test_save_path)
    os.makedirs(test_save_path)

    net = net_factory(net_type=FLAGS.model, in_chns=1, class_num=FLAGS.num_classes)
    save_mode_path = os.path.join(snapshot_path, 'unet_best_model.pth')
    net.load_state_dict(torch.load(save_mode_path))
    print("init weight from {}".format(save_mode_path))
    net.eval()

    first_total = 0.0
    second_total = 0.0
    third_total = 0.0
    for case in tqdm(image_list):
        print(case)
        first_metric, second_metric, third_metric = test_single_volume(case, net, FLAGS)
        first_total += np.asarray(first_metric)
        second_total += np.asarray(second_metric)
        third_total += np.asarray(third_metric)

    avg_metric = [first_total / len(image_list),
                  second_total / len(image_list),
                  third_total / len(image_list)]
    print(avg_metric)
    print((avg_metric[0] + avg_metric[1] + avg_metric[2]) / 3)
    return ((avg_metric[0] + avg_metric[1] + avg_metric[2]) / 3)[0]


if __name__ == '__main__':
    mean_dice = Inference(FLAGS)
    print(mean_dice)
