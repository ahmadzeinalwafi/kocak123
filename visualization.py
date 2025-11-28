import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. CONFIGURATION
# ==========================================
MODELS = ["YOLOv3", "YOLOv5", "YOLOv8", "YOLOv11", "YOLOv12"]
METRICS = ["IoU", "Shifting", "Ratio_Drift", "Area_Drift"]

INPUT_DIR = "RESULTS_CSVS"
OUTPUT_DIR = "VISUALIZATIONS_INDIVIDUAL"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Appearance Settings
sns.set_theme(style="whitegrid", font_scale=1.2)
X_ORDER = ["Low", "Medium", "High"]
HUE_ORDER = MODELS

# Academic Palette
MODEL_PALETTE = {
    "YOLOv3": "#8da0cb",   # Soft Purple
    "YOLOv5": "#66c2a5",   # Soft Teal
    "YOLOv8": "#a6d854",   # Soft Green
    "YOLOv11": "#fc8d62",  # Soft Orange
    "YOLOv12": "#e78ac3"   # Soft Pink
}

def load_data():
    all_data = []
    for model in MODELS:
        file_path = os.path.join(INPUT_DIR, f"results_{model}_boxlevel.csv")
        if os.path.exists(file_path):
            print(f"Loading {model}...")
            df = pd.read_csv(file_path)
            df['Model'] = model
            all_data.append(df)
    
    if not all_data:
        raise ValueError("No data loaded. Check your file paths.")
    return pd.concat(all_data, ignore_index=True)

def filter_two_sigma(df, metric):
    """
    Filters the DataFrame to keep only data within 2 Standard Deviations (95%)
    for each specific Model and Severity group.
    """
    def is_within_sigma(x):
        mean = x.mean()
        std = x.std()
        if pd.isna(std) or std == 0:
            return [True] * len(x)
        return (x >= mean - 2 * std) & (x <= mean + 2 * std)

    mask = df.groupby(['Model', 'Severity'])[metric].transform(is_within_sigma)
    return df[mask]

def plot_individual_charts(df):
    degradations = df['Degradation'].unique()
    print(f"\nGenerating 5 Separate Charts per Degradation for: {degradations}")

    for deg_type in degradations:
        df_deg = df[df['Degradation'] == deg_type]
        
        # Sanitize filename (replace slashes or spaces)
        safe_deg = deg_type.replace(" ", "_").replace("/", "-")
        
        # Clean Title for display (remove underscores)
        deg_title = deg_type.replace("_", " ")
        
        print(f"\n--- Processing: {deg_title} ---")

        # =======================================================
        # PART A: Generate 4 Separate Violin Plots (One per Metric)
        # =======================================================
        for metric in METRICS:
            # Filter Data
            df_clean = filter_two_sigma(df_deg, metric)
            df_survivors = df_clean[df_clean['Survivor'] == 1]

            if df_survivors.empty:
                print(f"Skipping {metric} (No survivors)")
                continue

            # Create clean label for Title and Axis
            clean_metric = metric.replace("_", " ")

            # Create standard figure
            plt.figure(figsize=(10, 6))
            
            ax = sns.violinplot(
                data=df_survivors,
                x="Severity",
                y=metric,
                order=X_ORDER,
                hue="Model",
                hue_order=HUE_ORDER,
                palette=MODEL_PALETTE,
                linewidth=1,
                density_norm="width",
                inner="quart",
                cut=0
            )

            # Labels and Titles (Cleaned)
            plt.title(f"{deg_title}: {clean_metric} Distribution", fontsize=16, fontweight='bold')
            plt.ylabel(clean_metric)  # <--- Now uses space instead of underscore
            plt.xlabel("Severity")
            
            # Place Legend outside
            plt.legend(title="Model", bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)

            # Save File (Filename still uses underscores for safety)
            filename = f"{safe_deg}_{metric}.png"
            output_path = os.path.join(OUTPUT_DIR, filename)
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  -> Saved: {filename}")

        # =======================================================
        # PART B: Generate 1 Separate Bar Chart (Recall)
        # =======================================================
        plt.figure(figsize=(10, 6))
        
        recall_data = df_deg.groupby(['Model', 'Severity'])['Survivor'].mean().reset_index()
        recall_data['Recall_Percent'] = recall_data['Survivor'] * 100

        ax_bar = sns.barplot(
            data=recall_data,
            x="Severity",
            y="Recall_Percent",
            order=X_ORDER,
            hue="Model",
            hue_order=HUE_ORDER,
            palette=MODEL_PALETTE,
            edgecolor="black"
        )

        plt.ylabel("Recall (%)")
        plt.xlabel("Severity")
        # Clean title here as well
        plt.title(f"{deg_title}: Recall Rate", fontsize=16, fontweight='bold')
        plt.ylim(0, 115)
        
        # Add labels on bars
        for container in ax_bar.containers:
            ax_bar.bar_label(container, fmt='%.0f', fontsize=12, padding=3)

        # Place Legend outside
        plt.legend(title="Model", bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)

        # Save File
        filename_bar = f"{safe_deg}_Recall.png"
        output_path_bar = os.path.join(OUTPUT_DIR, filename_bar)
        plt.savefig(output_path_bar, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  -> Saved: {filename_bar}")

if __name__ == "__main__":
    try:
        data = load_data()
        plot_individual_charts(data)
        print(f"\nDone! All images saved to folder: '{OUTPUT_DIR}'")
    except Exception as e:
        print(f"Error: {e}")