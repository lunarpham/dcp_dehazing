import numpy as np
from scipy.ndimage import minimum_filter, uniform_filter
import matplotlib.pyplot as plt
from imageio.v3 import imread
import os
import math
import cv2
from skimage.metrics import structural_similarity as ssim

# ==========================================
# DARK CHANNEL PRIOR IMPLEMENTATION
# ==========================================
# This block calculates the dark channel of an image.
# According to the Dark Channel Prior (DCP), most non-sky patches in haze-free 
# outdoor images contain at least one color channel with very low intensity.
# We extract this by finding the minimum channel and applying a minimum filter.
def get_dark_channel(img, patch_size=15):
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Image must be RGB (H, W, 3)")
    min_channel = np.min(img, axis=2)
    dark = minimum_filter(min_channel, size=patch_size, mode='constant', cval=1.0)
    return dark

# This block estimates the atmospheric light (A) which represents the brightest ambient 
# light scattered by the haze. It picks the top brightest pixels in the dark channel 
# and finds their corresponding intensity in the original hazy image.
def estimate_atmospheric_light(img, dark_channel, percent=0.001):
    num_pixels = int(img.shape[0] * img.shape[1] * percent)
    flat_dark = dark_channel.ravel()
    flat_img = img.reshape(-1, 3)
    
    indices = np.argsort(flat_dark)[-num_pixels:]
    candidates = flat_img[indices]
    
    max_idx = np.argmax(np.max(candidates, axis=1))
    A = candidates[max_idx]
    return A

# This block calculates the coarse transmission map (t). The transmission map 
# defines how much of the original light reaches the camera before scattering.
# A small constant (omega) is used to keep a natural amount of haze for depth perception.
def estimate_transmission(img, A, omega=0.95, tmin=0.1, patch_size=15):
    img_norm = img / np.maximum(A, 1e-6)[np.newaxis, np.newaxis, :]
    dark_norm = get_dark_channel(img_norm, patch_size)
    transmission = 1 - omega * dark_norm
    return np.maximum(transmission, tmin)

# This block refines the coarse transmission map using a simple guided filter.
# The guided filter preserves sharp edges using the original image as a guide,
# preventing halo artifacts in the final dehazed image.
def simple_guided_filter(guide, src, radius=60, eps=1e-3):
    guide = np.mean(guide, axis=2) if guide.ndim == 3 else guide
    
    mean_guide = uniform_filter(guide, size=radius)
    mean_src   = uniform_filter(src, size=radius)
    mean_guide_src = uniform_filter(guide * src, size=radius)
    mean_guide_sq = uniform_filter(guide**2, size=radius)
    
    cov = mean_guide_src - mean_guide * mean_src
    var = mean_guide_sq - mean_guide**2
    
    a = cov / (var + eps)
    b = mean_src - a * mean_guide
    
    mean_a = uniform_filter(a, size=radius)
    mean_b = uniform_filter(b, size=radius)
    
    refined = mean_a * guide + mean_b
    return refined

# This block combines all previous functions into the final dehazing pipeline.
# It computes the atmospheric light and transmission map, refines the map, 
# and applies the atmospheric scattering model to recover the original scene colors.
def dehaze(img, omega=0.95, tmin=0.1, patch_size=15, radius=60, eps=1e-3):
    dark = get_dark_channel(img, patch_size)
    A = estimate_atmospheric_light(img, dark)
    coarse_t = estimate_transmission(img, A, omega, tmin, patch_size)
    t_refined = simple_guided_filter(img, coarse_t, radius=radius, eps=eps)
    
    t = t_refined[..., np.newaxis]
    dehazed = (img - A) / np.maximum(t, 1e-4) + A
    dehazed = np.clip(dehazed, 0.0, 1.0)
    
    return dehazed, A, t_refined, dark, coarse_t

# ==========================================
# METRICS & EVALUATION
# ==========================================
# This block calculates the Peak Signal-to-Noise Ratio (PSNR) between the haze-free 
# estimation and the original image to evaluate structural distortion.
def calculate_psnr(img1, img2):
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100
    max_pixel = 1.0
    psnr_val = 10 * math.log10(max_pixel**2 / mse)
    return psnr_val

# This block calculates the Structural Similarity Index Measure (SSIM) between images.
def calculate_ssim(img1, img2):
    return ssim(img1, img2, data_range=1.0, channel_axis=2)

# ==========================================
# COMPARISON METHODS
# ==========================================
# Comparison Method 1: Global Histogram Equalization
# Applied exclusively to the Luminance (Y) channel to amplify global contrast without shifting hue.
def compare_histogram_equalization(img):
    img_uint8 = (img * 255).astype(np.uint8)
    img_yuv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2YUV)
    img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
    img_rgb = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
    return img_rgb.astype(np.float32) / 255.0

# Comparison Method 2: CLAHE (Contrast Limited Adaptive Histogram Equalization)
# Applied locally across regions to prevent noise over-amplification, acting as a dynamic enhancement.
def compare_clahe(img):
    img_uint8 = (img * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_yuv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2YUV)
    img_yuv[:, :, 0] = clahe.apply(img_yuv[:, :, 0])
    img_rgb = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
    return img_rgb.astype(np.float32) / 255.0

# ==========================================
# VISUALIZATION
# ==========================================
# This block plots the results in a 2x3 grid using Matplotlib.
# It pairs the visualizations with their corresponding accuracy metrics (PSNR and SSIM) 
# relative to the original hazy image.
def plot_results(hazy, dehazed_dcp, dark, t_refined, dehazed_he, dehazed_clahe):
    plt.figure(figsize=(18, 10))
    
    plt.subplot(2, 3, 1)
    plt.imshow(hazy)
    plt.title('Original Hazy Image')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(dark, cmap='gray')
    plt.title('Dark Channel')
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.imshow(t_refined, cmap='gray')
    plt.title('Refined Transmission Map')
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    plt.imshow(dehazed_he)
    plt.title(f'Histogram Equalization\nPSNR: {calculate_psnr(hazy, dehazed_he):.2f} dB, SSIM: {calculate_ssim(hazy, dehazed_he):.4f}')
    plt.axis('off')
    
    plt.subplot(2, 3, 5)
    plt.imshow(dehazed_clahe)
    plt.title(f'CLAHE\nPSNR: {calculate_psnr(hazy, dehazed_clahe):.2f} dB, SSIM: {calculate_ssim(hazy, dehazed_clahe):.4f}')
    plt.axis('off')

    plt.subplot(2, 3, 6)
    plt.imshow(dehazed_dcp)
    plt.title(f'DCP Dehazed Image\nPSNR: {calculate_psnr(hazy, dehazed_dcp):.2f} dB, SSIM: {calculate_ssim(hazy, dehazed_dcp):.4f}')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

# ==========================================
# SCRIPT EXECUTION
# ==========================================
# The main execution block. Reads the test image, runs the three enhancement methods, 
# and plots the comparison if the image file exists.
if __name__ == '__main__':
    hazy_img_path = 'hazytest.png'
    
    if os.path.exists(hazy_img_path):
        hazy = imread(hazy_img_path).astype(np.float32) / 255.0
        
        print("Running Dark Channel Prior Dehazing...")
        dehazed_dcp, A_est, t_map, dark, coarse_t = dehaze(hazy)
        
        print("Running Global Histogram Equalization...")
        dehazed_he = compare_histogram_equalization(hazy)
        
        print("Running CLAHE...")
        dehazed_clahe = compare_clahe(hazy)
        
        print("Dehazing complete. Rendering visualizations...")
        plot_results(hazy, dehazed_dcp, dark, t_map, dehazed_he, dehazed_clahe)
    else:
        print(f"File '{hazy_img_path}' not found. Please provide an image to test.")
