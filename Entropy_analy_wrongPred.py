import json
import math
import os
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np

# List of specific image IDs you want to analyze
target_image_ids = [
    "20221013_19_21_36_038_000_2s9Ef9rig0clHSdLO5EwsM2bFO13_F_3264_2448.jpg",
    "20250618_192218922_iOS.png",
    "20250618_192240417_iOS.png",
    "20250618_192502981_iOS.png",
    "20250618_193128368_iOS.png",
    "20250618_193149786_iOS.png",
    "20250619_193912221_iOS.png",
    "20250619_194036261_iOS.png",
    "20250619_194345563_iOS.png",
    "20250619_195401661_iOS.png",
    "20250619_201547230_iOS.png",
    "How-To-Build-A-Bench-From-An-Old-Door.jpg",
    "IMG-20240509-WA0122.jpg",
    "Metal%20door.jpg",
    "PXL_20240924_1622253411.jpg",
    "aged-wooden-windows-free-photo.jpg",
    "image_1661522681013_1_left.jpeg",
    "image_1661525621187_1_left.jpeg",
    "image_1661530224307_1_left.jpeg",
    "image_1661530429517_2_right.jpeg",
    "istockphoto-486672993-612x612.jpg",
    "photo-1509573563917-a778dc0a5477.jpg",
    "stone-wall-1932117_640.jpg",
    "window-3689218_1280.jpg",
    "window-7924525_640.jpg"
]

def load_json_with_auto_encoding(filename):
    """Load JSON file with automatic encoding detection"""
    encodings_to_try = ['utf-8', 'utf-8-sig', 'utf-16', 'utf-16-le', 'utf-16-be']
    
    for encoding in encodings_to_try:
        try:
            with open(filename, 'r', encoding=encoding) as f:
                content = f.read().strip()
                if content:
                    return json.loads(content)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        except Exception as e:
            print(f"Error loading {filename} with {encoding}: {e}")
            continue
    
    raise ValueError(f"Could not load {filename} with any encoding")

def calculate_entropy(probabilities):
    """Calculate entropy from a list of probabilities"""
    return -sum(p * math.log2(p) for p in probabilities if p > 0)

# Get all output files
output_files = [f for f in os.listdir('.') if f.startswith('output') and (f.endswith('.txt') or f.endswith('.json'))]
output_files.sort()

print(f"Found {len(output_files)} output files")
print("Output files:", output_files)

# Dictionary to store status predictions for each target image
image_status_predictions = {image_id: [] for image_id in target_image_ids}

# Process each output file
for file_path in output_files:
    print(f"\nProcessing {file_path}...")
    
    try:
        # Load the output file
        data = load_json_with_auto_encoding(file_path)
        
        # Create a lookup for images in this file
        file_images = {img["image_id"]: img for img in data["images"]}
        
        # Extract status predictions for target images
        for image_id in target_image_ids:
            if image_id in file_images:
                status = file_images[image_id]["opening"]["status"]
                image_status_predictions[image_id].append(status)
            else:
                print(f"  {image_id} not found in {file_path}")
                
    except Exception as e:
        print(f"Error processing {file_path}: {e}")

print("\n" + "="*60)

# Calculate entropy and prepare data for plotting
entropy_data = []
status_distributions = []
image_names_short = []  # Shortened names for plotting

for image_id in target_image_ids:
    status_list = image_status_predictions[image_id]
    
    if status_list:
        # Count frequency of each status
        status_counts = Counter(status_list)
        total_predictions = len(status_list)
        
        # Calculate probabilities
        probabilities = [count / total_predictions for count in status_counts.values()]
        
        # Calculate entropy
        entropy = calculate_entropy(probabilities)
        entropy_data.append(entropy)
        
        # Store distribution for plotting
        status_distributions.append(status_counts)
        
        # Create shortened image names for labels
        if len(image_id) > 20:
            short_name = image_id[:15] + "..."
        else:
            short_name = image_id
        image_names_short.append(short_name)
        
        print(f"{image_id}: Entropy = {entropy:.3f}")

# Create visualizations
plt.style.use('seaborn-v0_8')
fig, axes = plt.subplots(2, 2, figsize=(20, 15))
fig.suptitle('Entropy Analysis of Status Predictions for Problematic Images', fontsize=16, fontweight='bold')

# Plot 1: Bar chart of entropy values
axes[0, 0].bar(range(len(entropy_data)), entropy_data, color='skyblue', alpha=0.7)
axes[0, 0].set_title('Entropy Values for Each Image', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Image Index')
axes[0, 0].set_ylabel('Entropy')
axes[0, 0].grid(True, alpha=0.3)

# Add horizontal lines for interpretation
axes[0, 0].axhline(y=1.0, color='orange', linestyle='--', alpha=0.7, label='Moderate Disagreement')
axes[0, 0].axhline(y=1.5, color='red', linestyle='--', alpha=0.7, label='High Disagreement')
axes[0, 0].legend()

# Plot 2: Histogram of entropy distribution
axes[0, 1].hist(entropy_data, bins=10, color='lightgreen', alpha=0.7, edgecolor='black')
axes[0, 1].set_title('Distribution of Entropy Values', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Entropy')
axes[0, 1].set_ylabel('Number of Images')
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Pie chart of agreement levels
agreement_levels = {
    'Perfect Agreement (Entropy = 0)': sum(1 for e in entropy_data if e == 0),
    'High Agreement (Entropy < 1.0)': sum(1 for e in entropy_data if 0 < e < 1.0),
    'Moderate Disagreement (1.0 ≤ Entropy < 1.5)': sum(1 for e in entropy_data if 1.0 <= e < 1.5),
    'High Disagreement (Entropy ≥ 1.5)': sum(1 for e in entropy_data if e >= 1.5)
}

colors = ['#4CAF50', '#8BC34A', '#FFC107', '#F44336']
axes[1, 0].pie(agreement_levels.values(), labels=agreement_levels.keys(), autopct='%1.1f%%', 
               colors=colors, startangle=90)
axes[1, 0].set_title('Agreement Levels Among Models', fontsize=14, fontweight='bold')

# Plot 4: Status distribution for top 5 highest entropy images
if entropy_data:
    # Get indices of top 5 highest entropy images
    top_indices = np.argsort(entropy_data)[-5:][::-1]
    
    for i, idx in enumerate(top_indices):
        if i < 5:  # Ensure we don't exceed 5
            status_counts = status_distributions[idx]
            image_name = f"Img {idx+1}"  # Simplified name
            
            statuses = list(status_counts.keys())
            counts = list(status_counts.values())
            
            # Create horizontal bar plot
            y_pos = np.arange(len(statuses))
            axes[1, 1].barh(y_pos + i*0.2, counts, height=0.15, label=image_name, alpha=0.7)
            
    axes[1, 1].set_yticks(y_pos + 0.4)
    axes[1, 1].set_yticklabels(statuses)
    axes[1, 1].set_title('Status Distribution: Top 5 Highest Entropy Images', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Number of Predictions')
    axes[1, 1].legend()

plt.tight_layout()
plt.show()

# Additional detailed plot: Entropy vs Image (with full names)
plt.figure(figsize=(15, 8))
bars = plt.bar(range(len(entropy_data)), entropy_data, color='lightcoral', alpha=0.7)

# Color bars based on entropy level
for i, bar in enumerate(bars):
    if entropy_data[i] == 0:
        bar.set_color('green')
    elif entropy_data[i] < 1.0:
        bar.set_color('lightgreen')
    elif entropy_data[i] < 1.5:
        bar.set_color('orange')
    else:
        bar.set_color('red')

plt.title('Entropy Analysis for Each Problematic Image', fontsize=16, fontweight='bold')
plt.xlabel('Image Index')
plt.ylabel('Entropy')
plt.xticks(range(len(image_names_short)), image_names_short, rotation=45, ha='right')
plt.grid(True, alpha=0.3)

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='green', label='Perfect Agreement (0)'),
    Patch(facecolor='lightgreen', label='High Agreement (<1.0)'),
    Patch(facecolor='orange', label='Moderate Disagreement (1.0-1.5)'),
    Patch(facecolor='red', label='High Disagreement (≥1.5)')
]
plt.legend(handles=legend_elements)

plt.tight_layout()
plt.show()

# Print summary statistics
print("\n" + "="*60)
print("SUMMARY STATISTICS")
print("="*60)

if entropy_data:
    avg_entropy = sum(entropy_data) / len(entropy_data)
    max_entropy = max(entropy_data)
    min_entropy = min(entropy_data)
    
    print(f"Average entropy: {avg_entropy:.3f}")
    print(f"Maximum entropy: {max_entropy:.3f}")
    print(f"Minimum entropy: {min_entropy:.3f}")
    print(f"Images with perfect agreement (entropy = 0): {sum(1 for e in entropy_data if e == 0)}")
    print(f"Images with high agreement (entropy < 1.0): {sum(1 for e in entropy_data if 0 < e < 1.0)}")
    print(f"Images with moderate disagreement (1.0 ≤ entropy < 1.5): {sum(1 for e in entropy_data if 1.0 <= e < 1.5)}")
    print(f"Images with high disagreement (entropy ≥ 1.5): {sum(1 for e in entropy_data if e >= 1.5)}")

# Show images with highest entropy
print("\nIMAGES WITH HIGHEST ENTROPY (Most Disagreement):")
if entropy_data:
    sorted_indices = np.argsort(entropy_data)[::-1]  # Descending order
    for i, idx in enumerate(sorted_indices[:5]):  # Top 5
        image_id = target_image_ids[idx]
        status_list = image_status_predictions[image_id]
        status_counts = Counter(status_list)
        print(f"\n{i+1}. {image_id}")
        print(f"   Entropy: {entropy_data[idx]:.3f}")
        print(f"   Status distribution: {dict(status_counts)}")