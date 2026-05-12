import argparse
import logging
import os
import random
import sys

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from dataloaders.datasets import ACDCDataSets, MSCMRDataSets, RandomGenerator
from networks.net_factory import net_factory
from utils import losses, ramps
from utils.util import process_pseudo_label, enhance_pseudo_label
from val_2D import test_single_volume

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default='../data/ACDC')
parser.add_argument('--exp', type=str, default='ACDC/debug')
parser.add_argument('--data', type=str, default='ACDC', choices=['ACDC', 'MSCMR'])
parser.add_argument('--PLESS', type=int, default=0,
                    help='enable PLESS pseudo-label enhancement (1) or disable (0)')
parser.add_argument('--tolerance', type=float, default=0.25,
                    help='fraction of total epochs to apply PLESS enhancement')
parser.add_argument('--enh_train_dir', type=str, default=None,
                    help='subdirectory with enhanced scribble H5 files; required when --PLESS 1')
parser.add_argument('--tau', type=float, default=0.5)
parser.add_argument('--fold', type=str, default='fold1')
parser.add_argument('--sup_type', type=str, default='scribble')
parser.add_argument('--model', type=str, default='unet')
parser.add_argument('--num_classes', type=int, default=4)
parser.add_argument('--max_iterations', type=int, default=60000)
parser.add_argument('--batch_size', type=int, default=12)
parser.add_argument('--deterministic', type=int, default=1)
parser.add_argument('--base_lr', type=float, default=0.01)
parser.add_argument('--patch_size', type=list, default=[256, 256])
parser.add_argument('--seed', type=int, default=2022)
parser.add_argument('--gpu', type=str, default='0')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu


def get_current_consistency_weight(epoch):
    return 1 * ramps.sigmoid_rampup(epoch, 40)


def create_model(ema=False, num_classes=4):
    net = net_factory(net_type=args.model, in_chns=1, class_num=num_classes)
    model = net.cuda()
    if ema:
        for param in model.parameters():
            param.detach_()
    return model


class WeightEMA(object):
    def __init__(self, model, ema_model, alpha=0.999):
        self.model = model
        self.ema_model = ema_model
        self.alpha = alpha
        self.params = list(model.state_dict().values())
        self.ema_params = list(ema_model.state_dict().values())
        self.wd = 0.02 * 0.01

        for param, ema_param in zip(self.params, self.ema_params):
            param.data.copy_(ema_param.data)

    def step(self):
        one_minus_alpha = 1.0 - self.alpha
        for param, ema_param in zip(self.params, self.ema_params):
            if ema_param.dtype == torch.float32:
                ema_param.mul_(self.alpha)
                ema_param.add_(param * one_minus_alpha)
                param.mul_(1 - self.wd)


def train(args, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size
    max_iterations = args.max_iterations
    model = create_model(ema=False, num_classes=num_classes)
    model_ema = create_model(ema=True, num_classes=num_classes)

    DatasetClass = ACDCDataSets if args.data == 'ACDC' else MSCMRDataSets
    transform = transforms.Compose([RandomGenerator(args.patch_size)])
    enh_dir = args.enh_train_dir if args.PLESS else None
    db_train = DatasetClass(base_dir=args.root_path, split="train", transform=transform,
                            fold=args.fold, sup_type=args.sup_type, enh_train_dir=enh_dir)
    db_val = DatasetClass(base_dir=args.root_path, split="val", fold=args.fold)

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, pin_memory=True, worker_init_fn=worker_init_fn)
    valloader = DataLoader(db_val, batch_size=1, shuffle=False)

    model.train()
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    ema_optimizer = WeightEMA(model, model_ema, alpha=0.99)
    ce_loss = CrossEntropyLoss(ignore_index=4)
    dice_loss = losses.pDLoss(num_classes, ignore_index=4)

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("{} iterations per epoch".format(len(trainloader)))

    iter_num = 0
    max_epoch = max_iterations // len(trainloader) + 1
    best_performance = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)
    alpha = 1.0

    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):
            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()
            if args.PLESS:
                enh_label_batch = sampled_batch['enh'].cuda()

            with torch.no_grad():
                ema_output = model_ema(volume_batch)
                outputs_soft_ema = torch.softmax(ema_output, dim=1)
            outputs = model(volume_batch)
            outputs_soft1 = torch.softmax(outputs, dim=1)
            pseudo_label = process_pseudo_label(outputs_soft_ema, tau=args.tau)
            pseudo_label_stu = process_pseudo_label(outputs_soft1, tau=args.tau)

            if args.PLESS and epoch_num <= int(max_epoch * args.tolerance):
                pseudo_label = enhance_pseudo_label(pseudo_label, enh_label_batch)
                pseudo_label_stu = enhance_pseudo_label(pseudo_label_stu, enh_label_batch)

            loss_ce = ce_loss(outputs, label_batch[:].long())
            loss_ce_pseudo = ce_loss(ema_output, label_batch[:].long())
            if loss_ce > loss_ce_pseudo:
                loss_pseudo_ce = ce_loss(outputs, pseudo_label[:].long())
                loss_pseudo_dc = dice_loss(outputs_soft1, pseudo_label.unsqueeze(1))
            else:
                loss_pseudo_ce = ce_loss(outputs, pseudo_label_stu[:].long())
                loss_pseudo_dc = dice_loss(outputs_soft1, pseudo_label_stu.unsqueeze(1))

            consistency_weight = get_current_consistency_weight(iter_num // 300)
            loss_pse_sup = (loss_pseudo_dc + loss_pseudo_ce) * 0.5 * consistency_weight
            loss = loss_ce + loss_pse_sup
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ema_optimizer.step()

            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num += 1
            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/consistency_weight', consistency_weight, iter_num)
            writer.add_scalar('info/loss_ce', loss_ce, iter_num)

            if iter_num % 200 == 0:
                logging.info(
                    'iteration %d : loss : %f, loss_ce: %f, loss_pse_sup: %f, alpha: %f' %
                    (iter_num, loss.item(), loss_ce.item(), loss_pse_sup.item(), alpha))

            if iter_num > 1:
                model.eval()
                metric_list = 0.0
                for val_batch in valloader:
                    metric_i = test_single_volume(
                        val_batch["image"], val_batch["label"], model, classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_val)
                for class_i in range(num_classes - 1):
                    writer.add_scalar('info/val_{}_dice'.format(class_i + 1),
                                      metric_list[class_i, 0], iter_num)
                    writer.add_scalar('info/val_{}_hd95'.format(class_i + 1),
                                      metric_list[class_i, 1], iter_num)

                performance = np.mean(metric_list, axis=0)[0]
                mean_hd95 = np.mean(metric_list, axis=0)[1]
                writer.add_scalar('info/val_mean_dice', performance, iter_num)
                writer.add_scalar('info/val_mean_hd95', mean_hd95, iter_num)

                if performance > best_performance:
                    best_performance = performance
                    save_mode_path = os.path.join(
                        snapshot_path, 'iter_{}_dice_{}.pth'.format(iter_num, round(best_performance, 4)))
                    save_best = os.path.join(snapshot_path, '{}_best_model.pth'.format(args.model))
                    torch.save(model.state_dict(), save_mode_path)
                    torch.save(model.state_dict(), save_best)

                logging.info('iteration %d : mean_dice : %f mean_hd95 : %f' %
                             (iter_num, performance, mean_hd95))
                model.train()

            if iter_num > 0 and iter_num % 500 == 0:
                alpha = max(alpha - 0.01, 0.01)

            if iter_num % 3000 == 0:
                save_mode_path = os.path.join(snapshot_path, 'iter_' + str(iter_num) + '.pth')
                torch.save(model.state_dict(), save_mode_path)
                logging.info("save model to {}".format(save_mode_path))

            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break

    writer.close()
    return "Training Finished!"


if __name__ == "__main__":
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    snapshot_path = "../model/{}_{}/{}".format(args.exp, args.fold, args.sup_type)
    os.makedirs(snapshot_path, exist_ok=True)

    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    train(args, snapshot_path)
