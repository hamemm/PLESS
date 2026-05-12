import os
import pycuda.compiler as nvcc
import pycuda.gpuarray as gpu
import pycuda.driver as cuda
import pycuda.autoinit          # creates the CUDA context once at import time
import numpy as np
import cv2

_CU_PATH = os.path.join(os.path.dirname(__file__), "APRUF2D.cu")

BLOCK_X, BLOCK_Y = 16, 16

def waterfall(img, layer_num):
    # print("Compiling APRUF CUDA kernels...")
    kernel_source = open(_CU_PATH).read()
    waterfall_all_layers = []
    
    module = nvcc.SourceModule(kernel_source)
    initialise_state_kernel = module.get_function("initialise_state")
    resolve_plateaux_kernel = module.get_function("resolve_plateaux")
    propagate_labels_kernel = module.get_function("propagate_labels")
    unify_plateau_labels_kernel = module.get_function("unify_plateau_labels")
    find_new_minima_kernel = module.get_function("find_new_minima")
    update_array_kernel = module.get_function("update_array")

    NY, NX = img.shape
    NS = NX * NY

    NX = np.intc(NX)
    NY = np.intc(NY)
    NS = np.intc(NS)

    bx = 1 + int((NX-1)/BLOCK_X)
    by = 1 + int((NY-1)/BLOCK_Y)

    block_size = (BLOCK_X, BLOCK_Y, 1)
    grid_size = (bx, by)

    img = np.ubyte(img)
    label = np.intc(np.zeros(NS))
    state = np.intc(np.zeros(NS))
    new = np.intc(np.zeros(NS))

    d_array = gpu.to_gpu_async(img)
    d_label = gpu.to_gpu_async(label)
    d_state = gpu.to_gpu_async(state)
    d_new = gpu.to_gpu_async(new)

    for n in range(layer_num):
        # Execute GPU kernel to initialise state
        initialise_state_kernel(NX, NY, d_array, d_label, d_state, block=block_size, grid=grid_size)

        # Execute GPU kernel to resolve plateaux
        change, _ = module.get_global("change")
        h_change = np.bool_(True)
        while (h_change):
            h_change = np.bool_(False)
            cuda.memcpy_htod(change, h_change)

            resolve_plateaux_kernel(NX, NY, d_array, d_label, d_state, d_new, block=block_size, grid=grid_size)

            d_temp = d_state
            d_state = d_new
            d_new = d_temp
            
            h_change_copy = np.empty_like(h_change)
            cuda.memcpy_dtoh(h_change_copy, change)
            h_change = h_change_copy

        # Execute GPU kernel to propagate labels (run the CA iterations)
        propagate_labels_kernel(NX, NY, d_label, block=block_size, grid=grid_size)

        # Execute GPU kernel to unify minimal plateau labels
        unify_plateau_labels_kernel(NX, NY, d_label, d_state, block=block_size, grid=grid_size)

        # Execute GPU kernel to propagate labels (run the CA iterations)
        propagate_labels_kernel(NX, NY, d_label, block=block_size, grid=grid_size)

        h_label = d_label.get()
        h_label = np.reshape(h_label, (NY, NX))
        waterfall_all_layers.append(h_label)

        if n + 1 < layer_num:
            # set the new label minima to a large value
            new = np.intc(np.full(NS, 9999999))
            d_new = gpu.to_gpu_async(new)

            # Execute GPU kernel to find new minimum for each label
            find_new_minima_kernel(NX, NY, d_array, d_label, d_new, block=block_size, grid=grid_size);

            # Execute GPU kernel to transform landscape using new minima
            # smaller image values are replaced with new minima
            update_array_kernel(NX, NY, d_array, d_label, d_new, block=block_size, grid=grid_size);
		
    h_label = d_label.get()
    h_label = np.reshape(h_label, (NY, NX))
    del d_array, d_label, d_state, d_new
    return waterfall_all_layers

def gaussian_smoothing(img):
        # gaussian smoothing
        img = np.asarray(img, dtype=np.uint8)
        img = cv2.GaussianBlur(img, (3,3), 0)

        return img

def gradient_magnitude(img):
    """Vectorized gradient_magnitude — same result, no Python pixel loops."""
    img = np.asarray(img, dtype=np.uint8)
    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    gm_array = np.sqrt(sobelx ** 2 + sobely ** 2)
    maxgr = gm_array.max() + 0.001
    return (gm_array * (256.0 / maxgr)).astype(np.uint8)

def fix_range(img):
    """Vectorized fix_range via np.searchsorted — same result, no Python loops."""
    img = np.asarray(img)
    unique_vals = np.unique(img)
    return np.searchsorted(unique_vals, img).astype(img.dtype)

def rgb2gray(rgb):
    r, g, b = rgb[:,:,0], rgb[:,:,1], rgb[:,:,2]
    gray = 0.2989 * r + 0.5870 * g + 0.1140 * b

    return gray

