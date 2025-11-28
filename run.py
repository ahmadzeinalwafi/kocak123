import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from pathlib import Path
import math
import os
import torch
from tqdm import tqdm  # <--- NEW: Progress Bar

# ==========================================
# 1. CONFIGURATION
# ==========================================
CONFIG = {
    # Path to original CLEAN images (for baseline)
    "clean_images_path": "CNR-EXT_FULL_IMAGE_1000x750/FULL_IMAGE_1000x750/SUNNY",
    
    # Path to the DEGRADED dataset
    "degraded_images_path": "PROCESSED_DATASET",
    
    "output_dir": "RESULTS_CSVS",
    
    # Batch size: Increase to 32 if you have >8GB VRAM for more speed
    "batch_size": 32,  
    
    # DEVICE SELECTION
    # automatically selects '0' (GPU) if available, else 'cpu'
    "device": 'cuda' if torch.cuda.is_available() else 'cpu',

    "models": {
        "YOLOv3": "yolov3-tinyu.pt",
        "YOLOv5": "yolov5su.pt", 
        "YOLOv11": "yolo11s.pt",
        "YOLOv12": "yolo12s.pt",
    }
}

print(f"Running on Device: {CONFIG['device']} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

# ==========================================
# 2. METRIC CALCULATIONS
# ==========================================
def calculate_iou(box1, box2):
    """ Standard IoU for matching """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0

def get_geometry(box):
    """ Returns xc, yc, w, h """
    w = box[2] - box[0]
    h = box[3] - box[1]
    xc = box[0] + (w / 2)
    yc = box[1] + (h / 2)
    return xc, yc, w, h

def compute_drift_metrics(clean_box, deg_box):
    """ Calculates Drifts based on your PDF formulas """
    xc_c, yc_c, w_c, h_c = get_geometry(clean_box)
    xc_d, yc_d, w_d, h_d = get_geometry(deg_box)
    
    # 1. Shifting (Euclidean Distance)
    shifting = math.sqrt((xc_c - xc_d)**2 + (yc_c - yc_d)**2)
    
    # 2. Aspect Ratio Drift
    ar_c = h_c / w_c if w_c > 0 else 0
    ar_d = h_d / w_d if w_d > 0 else 0
    ratio_drift = (ar_c / ar_d) if ar_d > 0 else 0
        
    # 3. Area Drift (Clean - Degraded)
    # Positive = Clean bigger; Negative = Degraded bigger
    area_c = w_c * h_c
    area_d = w_d * h_d
    area_drift = area_c - area_d
    
    return shifting, ratio_drift, area_drift

# ==========================================
# 3. BATCH PROCESSING ENGINE
# ==========================================
def get_clean_baseline(model, clean_dir, batch_size):
    """
    Runs model on CLEAN images first to build Ground Truth.
    """
    print("\n  > Building Clean Baseline (Ground Truth)...")
    clean_paths = list(Path(clean_dir).rglob("*.jpg"))
    baseline_data = {}
    
    # TQDM Context Manager for Progress Bar
    # "unit='img'" makes the bar show "100img/s"
    with tqdm(total=len(clean_paths), desc="Baseline Inference", unit="img") as pbar:
        for i in range(0, len(clean_paths), batch_size):
            chunk = clean_paths[i:i + batch_size]
            str_chunk = [str(p) for p in chunk]
            
            # Run Inference on GPU
            results = model(str_chunk, 
                verbose=False, 
                stream=False, 
                device=CONFIG['device'], 
                conf=0.25,        #  Explicit threshold
                classes=[2, 5, 7] # Filter for vehicles only (Car, Bus, Truck)
            )
            
            for path_obj, res in zip(chunk, results):
                # Key = Relative path inside SUNNY (e.g. "2015-11-12/camera1/img.jpg")
                try:
                    rel_key = str(path_obj.relative_to(clean_dir))
                except ValueError:
                    rel_key = path_obj.name 
                
                boxes = res.boxes.xyxy.cpu().numpy()
                if len(boxes) > 0:
                    baseline_data[rel_key] = boxes
            
            pbar.update(len(chunk))
                
    print(f"  > Baseline established for {len(baseline_data)} images.")
    return baseline_data

def process_model(model_name, weight_file):
    print(f"\n====================================")
    print(f" STARTING MODEL: {model_name}")
    print(f"====================================")
    
    # 1. Load Model & Move to GPU
    try:
        model = YOLO(weight_file)
        model.to(CONFIG['device']) # Explicitly move to CUDA
    except Exception as e:
        print(f"Could not load {model_name}: {e}")
        return

    # 2. Get Baseline
    clean_root = Path(CONFIG["clean_images_path"])
    baseline_dict = get_clean_baseline(model, clean_root, CONFIG["batch_size"])
    
    # 3. Scan Degraded Images
    print("  > Scanning Degraded Dataset...")
    deg_root = Path(CONFIG["degraded_images_path"])
    all_deg_files = list(deg_root.rglob("*.jpg"))
    total_files = len(all_deg_files)
    
    row_data = [] 
    batch_size = CONFIG["batch_size"]
    
    print(f"  > Processing {total_files} degraded images...")
    
    # 4. Batch Inference with Progress Bar
    with tqdm(total=total_files, desc=f"Testing {model_name}", unit="img") as pbar:
        for i in range(0, total_files, batch_size):
            chunk = all_deg_files[i:i + batch_size]
            str_chunk = [str(p) for p in chunk]
            
            # INFERENCE ON GPU
            results = model(str_chunk, 
                verbose=False, 
                stream=False, 
                device=CONFIG['device'], 
                conf=0.25,        #  Explicit threshold
                classes=[2, 5, 7] # Filter for vehicles only (Car, Bus, Truck)
            )
            
            for deg_path_obj, res in zip(chunk, results):
                parts = deg_path_obj.parts
                
                try:
                    # Extract Metadata from Folder Structure
                    sunny_idx = parts.index("SUNNY")
                    deg_type = parts[sunny_idx - 2] # e.g. Gaussian_Noise
                    severity = parts[sunny_idx - 1] # e.g. Low
                    rel_key = str(Path(*parts[sunny_idx+1:]))
                    
                except (ValueError, IndexError):
                    continue 
                
                # Check if this image had cars in the Baseline
                if rel_key not in baseline_dict:
                    continue 
                    
                clean_boxes = baseline_dict[rel_key]
                deg_boxes = res.boxes.xyxy.cpu().numpy()
                
                # --- GREEDY MATCHING LOOP ---
                for c_box in clean_boxes:
                    best_iou = 0
                    best_match = None
                    
                    for d_box in deg_boxes:
                        iou = calculate_iou(c_box, d_box)
                        if iou > best_iou:
                            best_iou = iou
                            best_match = d_box
                    
                    # Logic
                    survived = False
                    shift_val, ratio_val, area_val = np.nan, np.nan, np.nan
                    iou_val = 0
                    
                    # Threshold Tau = 0.1
                    if best_match is not None and best_iou > 0.1:
                        survived = True
                        iou_val = best_iou
                        shift_val, ratio_val, area_val = compute_drift_metrics(c_box, best_match)
                    
                    # Add to Data
                    row_data.append({
                        "Image_ID": rel_key,
                        "Degradation": deg_type,
                        "Severity": severity,
                        "Survivor": 1 if survived else 0,
                        "IoU": iou_val,
                        "Shifting": shift_val,
                        "Ratio_Drift": ratio_val,
                        "Area_Drift": area_val,
                        "Clean_Area": (c_box[2]-c_box[0])*(c_box[3]-c_box[1])
                    })
            
            # Update Progress Bar
            pbar.update(len(chunk))

    # 5. Save to CSV
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    df = pd.DataFrame(row_data)
    csv_name = f"{CONFIG['output_dir']}/results_{model_name}_boxlevel.csv"
    df.to_csv(csv_name, index=False)
    print(f"  > DONE! Saved {len(df)} rows to {csv_name}")

# ==========================================
# 4. MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    for name, weights in CONFIG["models"].items():
        process_model(name, weights)