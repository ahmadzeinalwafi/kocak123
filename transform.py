import cv2
import numpy as np
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm  # Progress bar library
import multiprocessing

# ==========================================
# 1. CONFIGURATION
# ==========================================

INPUT_ROOT_DIR = "CNR-EXT_FULL_IMAGE_1000x750/FULL_IMAGE_1000x750"
OUTPUT_ROOT_DIR = "PROCESSED_DATASET"
BATCH_SIZE = 10 # How many images a worker processes at a time (chunksize)

# Degradation Config [cite: 197]
DEGRADATIONS = {
    "Gaussian_Noise": {
        "func": "noise",
        "params": {"Low": 5, "Medium": 15, "High": 25}
    },
    "Shot_Noise": {
        "func": "shot_noise",
        "params": {"Low": 0.25, "Medium": 0.15, "High": 0.1}
    },
    "Salt_Pepper_Noise": {
        "func": "sp_noise",
        "params": {"Low": 0.02, "Medium": 0.03, "High": 0.04}
    },
    "Motion_Blur": {
        "func": "motion_blur",
        "params": {"Low": 5, "Medium": 10, "High": 15}
    },
    "Defocus_Blur": {
        "func": "defocus_blur",
        "params": {"Low": (3, 2), "Medium": (7, 3), "High": (11, 5)} 
    }
}

# ==========================================
# 2. DEGRADATION FUNCTIONS (Optimized)
# ==========================================
def apply_gaussian_noise(image, sigma):
    # [cite: 160-165]
    noise = np.random.normal(0, sigma, image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

def apply_shot_noise(image, alpha):
    # [cite: 166-172]
    img_float = image.astype(np.float32)
    # Using 'maximum' to prevent negative values in Poisson
    scaled = np.maximum(img_float * alpha, 0)
    noisy_scaled = np.random.poisson(scaled).astype(np.float32)
    # Avoid division by zero
    return np.clip(noisy_scaled / (alpha if alpha > 0 else 1), 0, 255).astype(np.uint8)

def apply_sp_noise(image, density):
    # [cite: 173-177]
    out = image.copy()
    h, w = out.shape[:2]
    mask = np.random.choice([0, 1, 2], size=(h, w), p=[1 - density, density/2, density/2])
    # 1 = Salt (255), 2 = Pepper (0)
    out[mask == 1] = 255
    out[mask == 2] = 0
    return out

def apply_motion_blur(image, kernel_size):
    # [cite: 180-185]
    kernel = np.zeros((kernel_size, kernel_size))
    np.fill_diagonal(kernel, 1)
    kernel /= kernel_size
    return cv2.filter2D(image, -1, kernel)

def apply_defocus_blur(image, params):
    # [cite: 184-190]
    k_size, sigma = params
    if k_size % 2 == 0: k_size += 1
    return cv2.GaussianBlur(image, (k_size, k_size), sigma)

def process_single_image(args):
    """
    Worker function to process a single image path.
    Args: (img_path, input_root, output_root)
    """
    img_path, input_root_str, output_root_str = args
    
    # Reload paths inside worker (multiprocessing safe)
    img_path = Path(img_path)
    input_root = Path(input_root_str)
    output_root = Path(output_root_str)

    # Load Image
    original_img = cv2.imread(str(img_path))
    if original_img is None:
        return f"Failed: {img_path.name}"

    try:
        # Determine Relative Path (to keep folder structure)
        # e.g., SUNNY/2015-11-12/camera1/
        relative_path = img_path.relative_to(input_root / "SUNNY")
    except ValueError:
        # Fallback if path structure is unexpected
        relative_path = Path(img_path.name)

    # Loop through all degradations
    for deg_name, deg_config in DEGRADATIONS.items():
        func_type = deg_config["func"]
        
        for level_name, level_param in deg_config["params"].items():
            
            # 1. Apply Logic
            if func_type == "noise":
                processed = apply_gaussian_noise(original_img, level_param)
            elif func_type == "shot_noise":
                processed = apply_shot_noise(original_img, level_param)
            elif func_type == "sp_noise":
                processed = apply_sp_noise(original_img, level_param)
            elif func_type == "motion_blur":
                processed = apply_motion_blur(original_img, level_param)
            elif func_type == "defocus_blur":
                processed = apply_defocus_blur(original_img, level_param)
            else:
                processed = original_img

            # 2. Save
            # Structure: PROCESSED / DegName / Level / SUNNY / ...
            save_dir = output_root / deg_name / level_name / "SUNNY" / relative_path.parent
            save_dir.mkdir(parents=True, exist_ok=True)
            
            save_path = save_dir / img_path.name
            cv2.imwrite(str(save_path), processed)
            
    return None # Success

# ==========================================
# 3. MAIN EXECUTOR
# ==========================================
def main():
    input_path = Path(INPUT_ROOT_DIR) / "SUNNY"
    
    if not input_path.exists():
        print(f"Error: Directory not found: {input_path}")
        return

    # 1. Gather Files
    print("Scanning files...")
    all_files = list(input_path.rglob("*.jpg")) + list(input_path.rglob("*.png"))
    total_files = len(all_files)
    
    print(f"Found {total_files} images.")
    print(f"Process will generate {total_files * 15} new images.")
    
    # 2. Prepare Arguments for Workers
    # We pass strings for paths to avoid pickling issues on Windows
    tasks = [(str(f), str(INPUT_ROOT_DIR), str(OUTPUT_ROOT_DIR)) for f in all_files]

    # 3. Run Multiprocessing
    # Use roughly 75% of available CPU cores to avoid freezing the OS
    max_workers = max(1, int(os.cpu_count() * 0.75))
    
    print(f"Starting batch processing with {max_workers} CPU cores...")
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Use tqdm to show a progress bar
        results = list(tqdm(executor.map(process_single_image, tasks, chunksize=BATCH_SIZE), 
                            total=total_files, 
                            unit="img"))
        
    # 4. Report
    errors = [r for r in results if r is not None]
    if errors:
        print(f"\nCompleted with {len(errors)} errors:")
        for e in errors[:5]: print(e)
    else:
        print("\nSuccess! All images processed and saved.")

if __name__ == '__main__':
    # This protection is required for multiprocessing on Windows
    multiprocessing.freeze_support()
    main()