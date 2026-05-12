import torch


def enhance_pseudo_label(pseudo_supervision, enh_labels):
    # Where enh_labels has a confident class (0-3) override the pseudo label;
    # value 4 (ignore index) means no enhancement — keep pseudo as-is.
    mask = enh_labels < 4
    return torch.where(mask, enh_labels, pseudo_supervision)


def process_pseudo_label(outputs_soft_ema, tau=0.5):
    pre_argmax = torch.argmax(outputs_soft_ema, dim=1)
    pseudo_label_0s = outputs_soft_ema[:, 0, :, :]
    pseudo_label_1s = outputs_soft_ema[:, 1, :, :]
    pseudo_label_2s = outputs_soft_ema[:, 2, :, :]
    pseudo_label_3s = outputs_soft_ema[:, 3, :, :]
    a0 = torch.where((pseudo_label_0s > tau) & (pre_argmax == 0), 5, 0)
    a1 = torch.where((pseudo_label_1s > tau) & (pre_argmax == 1), 1, 0)
    a2 = torch.where((pseudo_label_2s > tau) & (pre_argmax == 2), 2, 0)
    a3 = torch.where((pseudo_label_3s > tau) & (pre_argmax == 3), 3, 0)
    pseudo_label_used = ((a0 + a1 + a2 + a3) > 0).to(torch.int32)
    pseudo_label_no_used = torch.ones_like(pseudo_label_used) - pseudo_label_used
    pseudo_label = a0 + a1 + a2 + a3 + 4 * pseudo_label_no_used
    pseudo_label[pseudo_label == 5] = 0
    return pseudo_label
