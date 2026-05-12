
import numpy as np

from scipy.ndimage import label as label_cc
from scipy.ndimage import binary_dilation, generate_binary_structure

from skimage.exposure import equalize_hist


import Waterfall.Watershed as Watershed


def construct_waterfall(img, seg_type='w5'):
    n_layers = int(seg_type[1:])
    seg = Watershed.gaussian_smoothing(img)
    seg = equalize_hist(seg) * 255
    seg = seg.astype(int)
    seg = Watershed.gradient_magnitude(seg)
    seg = np.rint(seg)
    seg = Watershed.waterfall(seg, n_layers)
    seg = [Watershed.fix_range(s) for s in seg]
    return seg


def enhance_label(img, label, ignore_label=4):
    label_enhanced = np.full(label.shape, ignore_label, dtype=label.dtype)
    watersheds = construct_waterfall(img, 'w5')
    watersheds.reverse()

    label_flat   = label.ravel()
    labeled_mask = label_flat != ignore_label

    for ws in watersheds:
        ws_flat   = np.asarray(ws).ravel().astype(np.int64)
        n_regions = int(ws_flat.max()) + 1

        region_ids = ws_flat[labeled_mask]
        class_ids  = label_flat[labeled_mask]

        assigned   = np.zeros(n_regions, dtype=bool)
        conflict   = np.zeros(n_regions, dtype=bool)
        assignment = np.full(n_regions, ignore_label, dtype=label.dtype)

        for cls in np.unique(class_ids):
            present    = np.bincount(region_ids[class_ids == cls],
                                     minlength=n_regions).astype(bool)
            conflict  |= present & assigned & (assignment != cls)
            new_assign = present & ~assigned
            assignment[new_assign] = cls
            assigned  |= present

        assignment[conflict] = ignore_label
        new_result  = assignment[ws_flat].reshape(label.shape)
        update_mask = new_result != ignore_label
        label_enhanced[update_mask] = new_result[update_mask]

    for cls in np.unique(label):
        if cls != ignore_label:
            label_enhanced[label == cls] = cls

    return label_enhanced


def fill_unlabeled_bg(label_enhanced, unlabeled_value=4, background_label=0):
    result = label_enhanced.copy()
    unlabeled_mask = result == unlabeled_value
    if not np.any(unlabeled_mask):
        return result

    active = (result != background_label) & (result != unlabeled_value)
    struct = generate_binary_structure(result.ndim, result.ndim)   # full connectivity
    borders_active = binary_dilation(active, structure=struct) & unlabeled_mask

    labeled_cc, _ = label_cc(unlabeled_mask)
    keep_ids = set(np.unique(labeled_cc[borders_active])) - {0}

    if keep_ids:
        fill_mask = unlabeled_mask & ~np.isin(labeled_cc, list(keep_ids))
    else:
        fill_mask = unlabeled_mask

    result[fill_mask] = background_label
    return result