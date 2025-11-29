# -*- coding: utf-8 -*-
"""Stegno_RGB_v2.0"""
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim

plt.switch_backend("Agg")

DEFAULT_SECRET_PATH = Path("256X256.png")
IMAGE_DIRECTORIES = [Path("images"), Path("ucid"), Path("sipi")]
LABELS_DIRECTORY = Path("data")
IMAGE_EXTENSIONS = {".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg"}

aes_key = "2b7e151628aed2a6abf7158809cf4f3c"
master_key = "a9b"

BLTM_COVER = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1]])
BLTM_2BIT = np.array([[1, 0], [1, 1]])
V_N_MAP = {
    "000": "000",
    "001": "001",
    "010": "011",
    "011": "010",
    "100": "110",
    "101": "111",
    "110": "101",
    "111": "100",
}
VN_MAP_2BIT = {"00": "00", "01": "01", "10": "11", "11": "10"}


def hex_to_bin(hex_str: str) -> str:
    return bin(int(hex_str, 16))[2:].zfill(len(hex_str) * 4)


def load_labels(labels_csv: str | Path) -> List[int]:
    df = pd.read_csv(labels_csv, header=None)
    column = pd.to_numeric(df.iloc[:, -1], errors="coerce").dropna()
    labels = column.astype(int).tolist()
    if not labels:
        raise ValueError(f"No numeric labels found in {labels_csv}")
    return labels


def pixel_to_binary(pixel: int) -> str:
    return format(int(pixel) % 256, "08b")


def prepare_secret_data(secret_image_path: str) -> str:
    secret_image = cv2.imread(secret_image_path, cv2.IMREAD_GRAYSCALE)
    if secret_image is None:
        raise FileNotFoundError(f"Secret image not found at {secret_image_path}")
    payload = "".join(pixel_to_binary(int(px)) for px in secret_image.flatten())
    print(f"Prepared GREYSCALE payload: {len(payload)} bits")
    return payload


def get_embed_bits(secret_val: int, vc: List[int], mode: int) -> int:
    vc_arr = np.array(vc, dtype=np.int16).reshape(-1, 1)
    if mode == 1:
        z = (BLTM_2BIT @ vc_arr) % 2
        delta = np.bitwise_xor(z.flatten().astype(int), np.array(list(format(secret_val, "02b")), dtype=int))
        vn = VN_MAP_2BIT["".join(map(str, delta))]
        vs = np.bitwise_xor(vc_arr.flatten().astype(int), np.array(list(vn), dtype=int))
        return int("".join(map(str, vs)), 2)
    if mode == 2:
        z = (BLTM_COVER @ vc_arr) % 2
        delta = np.bitwise_xor(z.flatten().astype(int), np.array(list(format(secret_val, "03b")), dtype=int))
        vn = V_N_MAP["".join(map(str, delta))]
        vs = np.bitwise_xor(vc_arr.flatten().astype(int), np.array(list(vn), dtype=int))
        return int("".join(map(str, vs)), 2)
    raise ValueError(f"Unsupported mode {mode}")


def embed_data_in_blocks(
    block1: np.ndarray, block2: np.ndarray, secret_bits_chunk: str, mode: int
) -> Tuple[np.ndarray, np.ndarray, int, int, int]:
    stego_block1 = block1.astype(np.int16).copy()
    stego_block2 = block2.astype(np.int16).copy()
    stego_block2[1, 1] = (stego_block2[1, 1] + mode) % 256

    center_binary = pixel_to_binary(int(stego_block1[1, 1]))
    bits_consumed = 0
    bits_s1 = 0
    bits_s2 = 0

    if mode == 0:
        rows_to_change: List[Tuple[int, int]]
        if center_binary[:2] == "01":
            rows_to_change = [(1, 0), (2, 2)]
        elif center_binary[:2] == "10":
            rows_to_change = [(2, 0), (1, 2)]
        elif center_binary[:2] == "11":
            rows_to_change = [(2, 0), (2, 2)]
        else:
            rows_to_change = [(1, 0), (1, 2)]

        bits_required = len(rows_to_change) * 3
        if len(secret_bits_chunk) < bits_required:
            return block1, block2, 0, 0, 0

        blocks = {1: stego_block1, 2: stego_block2}
        vcs: List[np.ndarray] = []
        for stego_idx, row_idx in rows_to_change:
            x1, x2, x3 = blocks[stego_idx][row_idx]
            x1_cap = int(x2)
            x2_cap = int(np.round((x1 + x3) / 2.0))
            x3_cap = int(x2)
            e1, e2, e3 = x1 - x1_cap, x2 - x2_cap, x3 - x3_cap
            vcs.append(np.array([e1 % 2, e2 % 2, e3 % 2], dtype=int))

        delta_vectors = []
        for idx in range(len(rows_to_change)):
            secret_bits = np.array(list(secret_bits_chunk[idx * 3 : idx * 3 + 3]), dtype=int)
            z = (BLTM_COVER @ vcs[idx].reshape(-1, 1)) % 2
            delta_vectors.append(np.bitwise_xor(z.flatten().astype(int), secret_bits))

        vs_list = [
            np.bitwise_xor(vcs[idx], np.array(list(V_N_MAP["".join(map(str, delta))]), dtype=int))
            for idx, delta in enumerate(delta_vectors)
        ]

        for (stego_idx, row_idx), vs_bits in zip(rows_to_change, vs_list):
            current_row = blocks[stego_idx][row_idx]
            cleared_row = np.bitwise_and(current_row, ~1)
            updated_row = cleared_row | vs_bits.astype(np.int16)
            blocks[stego_idx][row_idx] = np.clip(updated_row, 0, 255)
            if stego_idx == 1:
                bits_s1 += 3
            else:
                bits_s2 += 3

        bits_consumed = bits_required
        return blocks[1].astype(np.uint8), blocks[2].astype(np.uint8), bits_consumed, bits_s1, bits_s2

    mask = 0b11 if mode == 1 else 0b111
    step = 2 if mode == 1 else 3
    blocks = {1: stego_block1, 2: stego_block2}
    k = 0

    for i in range(6):
        if k + step > len(secret_bits_chunk):
            break
        secret_val = int(secret_bits_chunk[k : k + step], 2)
        center_bit = center_binary[i]
        target_block = 2 if center_bit == "1" else 1
        row_idx = 0 if i < 3 else 2
        col_idx = i if i < 3 else i % 3

        pixel_value = int(blocks[target_block][row_idx, col_idx])
        last_bits = [int(b) for b in format(pixel_value & mask, f"0{step}b")]
        embed_bits = get_embed_bits(secret_val, last_bits, mode)

        cleared_value = pixel_value & ~mask
        new_value = (cleared_value | embed_bits) % 256
        blocks[target_block][row_idx, col_idx] = new_value

        k += step
        bits_consumed += step
        if target_block == 1:
            bits_s1 += step
        else:
            bits_s2 += step

    return blocks[1].astype(np.uint8), blocks[2].astype(np.uint8), bits_consumed, bits_s1, bits_s2


def run_steganography_process(
    cover_image: np.ndarray, secret_data_string: str, labels: List[int], verbose: bool = False
) -> Tuple[np.ndarray, np.ndarray, int, int, int]:
    if cover_image is None:
        raise ValueError("cover_image is None")
    if not labels:
        raise ValueError("Label sequence is empty.")

    stego_image_1 = cover_image.copy()
    stego_image_2 = cover_image.copy()
    h, w = cover_image.shape
    bits_embedded = 0
    bits_in_s1 = 0
    bits_in_s2 = 0
    label_len = len(labels)
    t = 0

    for i in range(0, h - (h % 3), 3):
        if bits_embedded >= len(secret_data_string) or t >= label_len:
            break
        for j in range(0, w - (w % 3), 3):
            if bits_embedded >= len(secret_data_string) or t >= label_len:
                break

            mode = int(labels[t])
            t += 1

            chunk_size = {0: 6, 1: 12, 2: 18}.get(mode)
            if chunk_size is None:
                raise ValueError(f"Unsupported label mode {mode}")

            secret_chunk = secret_data_string[bits_embedded : bits_embedded + chunk_size]
            block1 = stego_image_1[i : i + 3, j : j + 3]
            block2 = stego_image_2[i : i + 3, j : j + 3]

            mod_block1, mod_block2, consumed, bits_s1, bits_s2 = embed_data_in_blocks(block1, block2, secret_chunk, mode)
            if consumed == 0:
                return (
                    stego_image_1,
                    stego_image_2,
                    bits_embedded,
                    bits_in_s1,
                    bits_in_s2,
                )

            stego_image_1[i : i + 3, j : j + 3] = mod_block1
            stego_image_2[i : i + 3, j : j + 3] = mod_block2
            bits_embedded += consumed
            bits_in_s1 += bits_s1
            bits_in_s2 += bits_s2

        if bits_embedded >= len(secret_data_string) or t >= label_len:
            break

    if verbose:
        print(f"Process complete. Total bits embedded: {bits_embedded}")
    return stego_image_1, stego_image_2, bits_embedded, bits_in_s1, bits_in_s2


def compare_rgb_layers(
    original: np.ndarray,
    stego1: np.ndarray,
    stego2: np.ndarray,
    save_path: Path | None = None,
    display: bool = False,
) -> None:
    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    stego1_rgb = cv2.cvtColor(stego1, cv2.COLOR_BGR2RGB)
    stego2_rgb = cv2.cvtColor(stego2, cv2.COLOR_BGR2RGB)

    oR, oG, oB = cv2.split(original_rgb)
    s1R, s1G, s1B = cv2.split(stego1_rgb)
    s2R, s2G, s2B = cv2.split(stego2_rgb)

    diff_R_1 = cv2.absdiff(oR, s1R)
    diff_R_2 = cv2.absdiff(oR, s2R)
    diff_G_1 = cv2.absdiff(oG, s1G)
    diff_G_2 = cv2.absdiff(oG, s2G)
    diff_B_1 = cv2.absdiff(oB, s1B)
    diff_B_2 = cv2.absdiff(oB, s2B)

    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    fig.suptitle("RGB Layer-wise Steganography Difference Analysis", fontsize=18)

    axes[0, 0].imshow(oR, cmap="gray")
    axes[0, 0].set_title("Original - R")
    axes[0, 1].imshow(diff_R_1, cmap="hot")
    axes[0, 1].set_title("R Difference (Stego1)")
    axes[0, 2].imshow(diff_R_2, cmap="hot")
    axes[0, 2].set_title("R Difference (Stego2)")

    axes[1, 0].imshow(oG, cmap="gray")
    axes[1, 0].set_title("Original - G")
    axes[1, 1].imshow(diff_G_1, cmap="hot")
    axes[1, 1].set_title("G Difference (Stego1)")
    axes[1, 2].imshow(diff_G_2, cmap="hot")
    axes[1, 2].set_title("G Difference (Stego2)")

    axes[2, 0].imshow(oB, cmap="gray")
    axes[2, 0].set_title("Original - B")
    axes[2, 1].imshow(diff_B_1, cmap="hot")
    axes[2, 1].set_title("B Difference (Stego1)")
    axes[2, 2].imshow(diff_B_2, cmap="hot")
    axes[2, 2].set_title("B Difference (Stego2)")

    for ax in axes.flatten():
        ax.axis("off")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    if display:
        plt.show()
    else:
        plt.close(fig)



def plot_rgb_histogram(image: np.ndarray, title: str, ax: plt.Axes) -> None:
    colors = ("b", "g", "r")
    for idx, col in enumerate(colors):
        hist = cv2.calcHist([image], [idx], None, [256], [0, 256])
        ax.plot(hist, color=col)
    ax.set_xlim([0, 256])
    ax.set_title(title)
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Frequency")


def plot_histogram_grayscale(image: np.ndarray, title: str, ax: plt.Axes, ylim: float, color: str = 'blue') -> None:
    # Calculate histogram
    hist = cv2.calcHist([image], [0], None, [256], [0, 256]).flatten()
    
    # Plot simple blue histogram
    ax.bar(range(256), hist, color='blue', width=1.0, edgecolor='none')
    
    # Set limits and labels
    ax.set_ylim(0, ylim)
    ax.set_xlim(0, 255)
    ax.set_title(title)
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Frequency")


def plot_histogram_diff(image1: np.ndarray, image2: np.ndarray, title: str, ax: plt.Axes, ylim: float, color: str = 'red') -> None:
    hist1 = cv2.calcHist([image1], [0], None, [256], [0, 256]).flatten()
    hist2 = cv2.calcHist([image2], [0], None, [256], [0, 256]).flatten()
    hist_diff = np.abs(hist1 - hist2)
    
    # Create gradient colors for difference plot
    if color == 'darkred':
        # Red gradient for difference
        colors = plt.cm.Reds(np.linspace(0.4, 1.0, 256))
    elif color == 'darkgreen':
        # Green gradient for difference
        colors = plt.cm.Greens(np.linspace(0.4, 1.0, 256))
    elif color == 'navy':
        # Blue gradient for difference
        colors = plt.cm.Blues(np.linspace(0.4, 1.0, 256))
    else:
        # Default orange/red gradient for differences
        colors = plt.cm.Oranges(np.linspace(0.4, 1.0, 256))
    
    # Plot bars with gradient colors
    ax.bar(range(256), hist_diff, color=colors, width=1.0, edgecolor='none')
    ax.set_ylim(0, ylim)
    ax.set_xlim(0, 255)
    ax.set_title(title)
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Absolute Difference")


def save_rgb_histogram_analysis(
    cover_img: np.ndarray,
    stego_image_1: np.ndarray,
    stego_image_2: np.ndarray,
    output_dir: Path,
    stem: str,
) -> None:
    from skimage.exposure import match_histograms
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert BGR to RGB
    cover_rgb = cv2.cvtColor(cover_img, cv2.COLOR_BGR2RGB)
    stego1_rgb = cv2.cvtColor(stego_image_1, cv2.COLOR_BGR2RGB)
    stego2_rgb = cv2.cvtColor(stego_image_2, cv2.COLOR_BGR2RGB)
    
    # Split channels
    cover_R, cover_G, cover_B = cv2.split(cover_rgb)
    stego1_R, stego1_G, stego1_B = cv2.split(stego1_rgb)
    stego2_R, stego2_G, stego2_B = cv2.split(stego2_rgb)
    
    # Calculate global y-limit for each channel
    def get_ylimit(channel):
        return cv2.calcHist([channel], [0], None, [256], [0, 256]).max()
    
    ylim_R = max(get_ylimit(cover_R), get_ylimit(stego1_R), get_ylimit(stego2_R))
    ylim_G = max(get_ylimit(cover_G), get_ylimit(stego1_G), get_ylimit(stego2_G))
    ylim_B = max(get_ylimit(cover_B), get_ylimit(stego1_B), get_ylimit(stego2_B))
    
    # Histogram matching
    matched_stego1_R = match_histograms(stego1_R, cover_R, channel_axis=None).astype(np.uint8)
    matched_stego1_G = match_histograms(stego1_G, cover_G, channel_axis=None).astype(np.uint8)
    matched_stego1_B = match_histograms(stego1_B, cover_B, channel_axis=None).astype(np.uint8)
    
    matched_stego2_R = match_histograms(stego2_R, cover_R, channel_axis=None).astype(np.uint8)
    matched_stego2_G = match_histograms(stego2_G, cover_G, channel_axis=None).astype(np.uint8)
    matched_stego2_B = match_histograms(stego2_B, cover_B, channel_axis=None).astype(np.uint8)
    
    # Create figure with 4 rows (R, G, B, Original) and 4 columns
    fig, axs = plt.subplots(4, 4, figsize=(18, 16))
    
    # Red Channel (Row 0)
    axs[0, 0].imshow(cover_R, cmap='Reds')
    axs[0, 0].axis('off')
    axs[0, 0].set_title(r"Original R Channel")
    plot_histogram_grayscale(cover_R, r"Histogram (R)", axs[0, 1], ylim_R)
    axs[0, 1].tick_params(colors='red')
    plot_histogram_diff(cover_R, stego1_R, r"Abs Diff R: $D$ vs $D_1$", axs[0, 2], ylim_R)
    axs[0, 2].tick_params(colors='red')
    plot_histogram_grayscale(matched_stego1_R, r"Matched $D_1$ (R)", axs[0, 3], ylim_R)
    axs[0, 3].tick_params(colors='red')
    
    # Green Channel (Row 1)
    axs[1, 0].imshow(cover_G, cmap='Greens')
    axs[1, 0].axis('off')
    axs[1, 0].set_title(r"Original G Channel")
    plot_histogram_grayscale(cover_G, r"Histogram (G)", axs[1, 1], ylim_G)
    axs[1, 1].tick_params(colors='green')
    plot_histogram_diff(cover_G, stego1_G, r"Abs Diff G: $D$ vs $D_1$", axs[1, 2], ylim_G)
    axs[1, 2].tick_params(colors='green')
    plot_histogram_grayscale(matched_stego1_G, r"Matched $D_1$ (G)", axs[1, 3], ylim_G)
    axs[1, 3].tick_params(colors='green')
    
    # Blue Channel (Row 2)
    axs[2, 0].imshow(cover_B, cmap='Blues')
    axs[2, 0].axis('off')
    axs[2, 0].set_title(r"Original B Channel")
    plot_histogram_grayscale(cover_B, r"Histogram (B)", axs[2, 1], ylim_B)
    axs[2, 1].tick_params(colors='blue')
    plot_histogram_diff(cover_B, stego1_B, r"Abs Diff B: $D$ vs $D_1$", axs[2, 2], ylim_B)
    axs[2, 2].tick_params(colors='blue')
    plot_histogram_grayscale(matched_stego1_B, r"Matched $D_1$ (B)", axs[2, 3], ylim_B)
    axs[2, 3].tick_params(colors='blue')
    
    # Row 3: Original RGB composite comparison
    axs[3, 0].imshow(cover_rgb)
    axs[3, 0].axis('off')
    axs[3, 0].set_title(r"Original Image ($D$)")
    plot_histogram_grayscale(cover_R, r"Original R Histogram", axs[3, 1], ylim_R)
    axs[3, 1].tick_params(colors='red')
    plot_histogram_grayscale(cover_G, r"Original G Histogram", axs[3, 2], ylim_G)
    axs[3, 2].tick_params(colors='green')
    plot_histogram_grayscale(cover_B, r"Original B Histogram", axs[3, 3], ylim_B)
    axs[3, 3].tick_params(colors='blue')
    
    plt.suptitle(f'RGB Channel Histogram Analysis - {stem}', fontsize=16, y=0.995)
    plt.tight_layout()
    fig.savefig(output_dir / f"{stem}_rgb_histogram_D1.png", dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    # Second figure for D2
    fig2, axs2 = plt.subplots(4, 4, figsize=(18, 16))
    
    # Red Channel (Row 0)
    axs2[0, 0].imshow(cover_R, cmap='Reds')
    axs2[0, 0].axis('off')
    axs2[0, 0].set_title(r"Original R Channel")
    plot_histogram_grayscale(cover_R, r"Histogram (R)", axs2[0, 1], ylim_R)
    axs2[0, 1].tick_params(colors='red')
    plot_histogram_diff(cover_R, stego2_R, r"Abs Diff R: $D$ vs $D_2$", axs2[0, 2], ylim_R)
    axs2[0, 2].tick_params(colors='red')
    plot_histogram_grayscale(matched_stego2_R, r"Matched $D_2$ (R)", axs2[0, 3], ylim_R)
    axs2[0, 3].tick_params(colors='red')
    
    # Green Channel (Row 1)
    axs2[1, 0].imshow(cover_G, cmap='Greens')
    axs2[1, 0].axis('off')
    axs2[1, 0].set_title(r"Original G Channel")
    plot_histogram_grayscale(cover_G, r"Histogram (G)", axs2[1, 1], ylim_G)
    axs2[1, 1].tick_params(colors='green')
    plot_histogram_diff(cover_G, stego2_G, r"Abs Diff G: $D$ vs $D_2$", axs2[1, 2], ylim_G)
    axs2[1, 2].tick_params(colors='green')
    plot_histogram_grayscale(matched_stego2_G, r"Matched $D_2$ (G)", axs2[1, 3], ylim_G)
    axs2[1, 3].tick_params(colors='green')
    
    # Blue Channel (Row 2)
    axs2[2, 0].imshow(cover_B, cmap='Blues')
    axs2[2, 0].axis('off')
    axs2[2, 0].set_title(r"Original B Channel")
    plot_histogram_grayscale(cover_B, r"Histogram (B)", axs2[2, 1], ylim_B)
    axs2[2, 1].tick_params(colors='blue')
    plot_histogram_diff(cover_B, stego2_B, r"Abs Diff B: $D$ vs $D_2$", axs2[2, 2], ylim_B)
    axs2[2, 2].tick_params(colors='blue')
    plot_histogram_grayscale(matched_stego2_B, r"Matched $D_2$ (B)", axs2[2, 3], ylim_B)
    axs2[2, 3].tick_params(colors='blue')
    
    # Row 3: Original RGB composite comparison
    axs2[3, 0].imshow(cover_rgb)
    axs2[3, 0].axis('off')
    axs2[3, 0].set_title(r"Original Image ($D$)")
    plot_histogram_grayscale(cover_R, r"Original R Histogram", axs2[3, 1], ylim_R)
    axs2[3, 1].tick_params(colors='red')
    plot_histogram_grayscale(cover_G, r"Original G Histogram", axs2[3, 2], ylim_G)
    axs2[3, 2].tick_params(colors='green')
    plot_histogram_grayscale(cover_B, r"Original B Histogram", axs2[3, 3], ylim_B)
    axs2[3, 3].tick_params(colors='blue')
    
    plt.suptitle(f'RGB Channel Histogram Analysis - {stem}', fontsize=16, y=0.995)
    plt.tight_layout()
    fig2.savefig(output_dir / f"{stem}_rgb_histogram_D2.png", dpi=300, bbox_inches='tight')
    plt.close(fig2)


def pearson_channel(c_img: np.ndarray, s_img: np.ndarray) -> float:
    c = c_img.flatten().astype(np.float64)
    s = s_img.flatten().astype(np.float64)
    c_std = np.std(c)
    s_std = np.std(s)
    if c_std == 0 or s_std == 0:
        return 1.0 if np.allclose(c, s) else 0.0
    return float(np.corrcoef(c, s)[0, 1])


def mean_pearson_per_channel(cover_bgr: np.ndarray, stego_bgr: np.ndarray) -> float:
    correlations = [
        pearson_channel(c_chan, s_chan)
        for c_chan, s_chan in zip(cv2.split(cover_bgr), cv2.split(stego_bgr))
    ]
    return float(np.mean(correlations))


def mse_psnr(original: np.ndarray, stego: np.ndarray) -> Tuple[float, float]:
    diff = original.astype(np.float32) - stego.astype(np.float32)
    mse = float(np.mean(diff ** 2))
    if mse == 0:
        # identical images
        return float("inf"), 0.0
    # correct PSNR formula:
    psnr = 10 * np.log10((255.0 ** 2) / mse)
    return float(psnr), mse


from skimage.metrics import structural_similarity as ssim

def ssim_full_image(
    original: np.ndarray,
    stego: np.ndarray,
    title: str,
    save_prefix: str = "ssim_output",
    display: bool = False,
) -> float:
    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    stego_rgb = cv2.cvtColor(stego, cv2.COLOR_BGR2RGB)

    ssim_val, ssim_map = ssim(original_rgb, stego_rgb, data_range=255, channel_axis=-1, full=True)

    prefix_path = Path(save_prefix)
    prefix_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert 3-channel SSIM map to single channel (mean across channels)
    if ssim_map.ndim == 3:
        ssim_map_gray = np.mean(ssim_map, axis=2)
    else:
        ssim_map_gray = ssim_map
    
    # Normalize to show variation better
    ssim_min = ssim_map_gray.min()
    ssim_max = ssim_map_gray.max()
    
    # If nearly identical, use a tighter range
    if ssim_max - ssim_min < 0.01:
        vmin = max(0.95, ssim_min)
        vmax = 1.0
    else:
        vmin = ssim_min
        vmax = ssim_max
    
    plt.imsave(f"{save_prefix}_ssim_map.png", ssim_map_gray, cmap="jet", vmin=vmin, vmax=vmax)

    fig = plt.figure(figsize=(8, 7))
    im = plt.imshow(ssim_map_gray, cmap="jet", vmin=vmin, vmax=vmax)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(f"SSIM Heatmap - {title}\n(SSIM={ssim_val:.6f}, range=[{ssim_min:.6f}, {ssim_max:.6f}])")
    plt.axis("off")
    plt.tight_layout()
    fig.savefig(f"{save_prefix}_ssim_map_display.png", dpi=300, bbox_inches="tight")

    if display:
        plt.show()
    else:
        plt.close(fig)

    return float(ssim_val)

def process_single_image(
    cover_path: Path,
    labels_path: Path,
    secret_path: Path,
    output_dir: Path,
) -> Dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = load_labels(labels_path)
    
    if not secret_path.exists():
        raise FileNotFoundError(f"Secret image not found: {secret_path}")
    
    secret_bits = prepare_secret_data(str(secret_path))
    if not secret_bits:
        raise RuntimeError("Secret data could not be prepared.")

    cover_img = cv2.imread(str(cover_path), cv2.IMREAD_COLOR)
    if cover_img is None:
        raise FileNotFoundError(f"Cannot load cover image: {cover_path}")

    B_cover, G_cover, R_cover = cv2.split(cover_img)

    stego_R_1, stego_R_2, embedded_r, bits_r_s1, bits_r_s2 = run_steganography_process(
        R_cover, secret_bits, labels
    )
    remaining_secret_bits = secret_bits[embedded_r:]

    stego_G_1, stego_G_2, embedded_g, bits_g_s1, bits_g_s2 = run_steganography_process(
        G_cover, remaining_secret_bits, labels
    )
    remaining_secret_bits = remaining_secret_bits[embedded_g:]

    stego_B_1, stego_B_2, embedded_b, bits_b_s1, bits_b_s2 = run_steganography_process(
        B_cover, remaining_secret_bits, labels
    )

    stego_image_1 = cv2.merge([stego_B_1, stego_G_1, stego_R_1])
    stego_image_2 = cv2.merge([stego_B_2, stego_G_2, stego_R_2])

    cv2.imwrite(str(output_dir / f"{cover_path.stem}_stego1.png"), stego_image_1)
    cv2.imwrite(str(output_dir / f"{cover_path.stem}_stego2.png"), stego_image_2)

    save_rgb_histogram_analysis(cover_img, stego_image_1, stego_image_2, output_dir, cover_path.stem)
    compare_rgb_layers(
        cover_img,
        stego_image_1,
        stego_image_2,
        save_path=output_dir / f"{cover_path.stem}_rgb_differences.png",
        display=False,
    )

    ssim1 = ssim_full_image(
        cover_img,
        stego_image_1,
        f"{cover_path.stem} Stego1",
        save_prefix=str(output_dir / f"{cover_path.stem}_stego1"),
        display=False,
    )
    ssim2 = ssim_full_image(
        cover_img,
        stego_image_2,
        f"{cover_path.stem} Stego2",
        save_prefix=str(output_dir / f"{cover_path.stem}_stego2"),
        display=False,
    )

    psnr1, _ = mse_psnr(cover_img, stego_image_1)
    psnr2, _ = mse_psnr(cover_img, stego_image_2)

    pearson_s1 = mean_pearson_per_channel(cover_img, stego_image_1)
    pearson_s2 = mean_pearson_per_channel(cover_img, stego_image_2)

    embedding_capacity_1 = bits_r_s1 + bits_g_s1 + bits_b_s1
    embedding_capacity_2 = bits_r_s2 + bits_g_s2 + bits_b_s2
    total_embedding_capacity = embedded_r + embedded_g + embedded_b

    return {
        "Image_Name": cover_path.stem,
        "PSNR_Stego1": float(psnr1),
        "PSNR_Stego2": float(psnr2),
        "SSIM_Stego1": float(ssim1),
        "SSIM_Stego2": float(ssim2),
        "Embedding_Capacity_1": float(embedding_capacity_1),
        "Embedding_Capacity_2": float(embedding_capacity_2),
        "Total Embedding Capacity": float(total_embedding_capacity),
        "Pearson_CC_Stego1": float(pearson_s1),
        "Pearson_CC_Stego2": float(pearson_s2),
    }


def process_dataset(
    image_dirs: List[Path],
    labels_dir: Path,
    secret_path: Path,
    output_root: Path,
    csv_path: Path,
) -> pd.DataFrame:
    output_root.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, float]] = []
    image_jobs: List[Tuple[Path, Path]] = []

    for image_dir in image_dirs:
        dir_path = image_dir.resolve()
        if not dir_path.exists():
            print(f"[skip] Directory not found: {dir_path}")
            continue
        for image_path in sorted(dir_path.glob("*")):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            label_path = labels_dir / f"{image_path.stem}.csv"
            if not label_path.exists():
                print(f"[skip] Missing label file for {image_path.name}")
                continue
            image_jobs.append((image_path, label_path))

    total = len(image_jobs)
    if not total:
        raise RuntimeError("No images processed; verify directories and labels.")

    for idx, (image_path, label_path) in enumerate(image_jobs, start=1):
        print(f"[{idx}/{total}] Processing {image_path.name}")
        image_output_dir = output_root / image_path.stem
        metrics = process_single_image(image_path, label_path, secret_path, image_output_dir)
        results.append(metrics)

    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    return df


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    secret_img = base_dir / DEFAULT_SECRET_PATH
    if not secret_img.exists():
        raise FileNotFoundError(f"Secret image not found at {secret_img}")

    image_dirs = [(base_dir / d).resolve() for d in IMAGE_DIRECTORIES]
    labels_dir = (base_dir / LABELS_DIRECTORY).resolve()
    output_root = base_dir / "outputs"
    csv_path = output_root / "stego_metrics.csv"

    metrics_df = process_dataset(image_dirs, labels_dir, secret_img, output_root, csv_path)
    print(f"Saved metrics for {len(metrics_df)} images to {csv_path}")

