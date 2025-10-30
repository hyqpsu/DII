import json
import math
import os
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np

# List of problematic image IDs to EXCLUDE
exclude_image_ids = [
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

# Dictionary to store status predictions for each image (EXCLUDING problematic ones)
image_status_predictions = {}

# First, get all unique image IDs from all files (excluding problematic ones)
all_image_ids = set()

for file_path in output_files:
    try:
        data = load_json_with_auto_encoding(file_path)
        for img in data["images"]:
            image_id = img["image_id"]
            if image_id not in exclude_image_ids:
                all_image_ids.add(image_id)
    except Exception as e:
        print(f"Error processing {file_path}: {e}")

print(f"\nFound {len(all_image_ids)} unique images (excluding problematic ones)")

# Initialize dictionary for all non-problematic images
image_status_predictions = {image_id: [] for image_id in all_image_ids}

# Process each output file and collect predictions
for file_path in output_files:
    print(f"\nProcessing {file_path}...")
    
    try:
        # Load the output file
        data = load_json_with_auto_encoding(file_path)
        
        # Create a lookup for images in this file
        file_images = {img["image_id"]: img for img in data["images"]}
        
        # Extract status predictions for non-problematic images
        for image_id in all_image_ids:
            if image_id in file_images:
                status = file_images[image_id]["opening"]["status"]
                image_status_predictions[image_id].append(status)
                
    except Exception as e:
        print(f"Error processing {file_path}: {e}")

print("\n" + "="*60)
print(f"ANALYZING {len(all_image_ids)} NON-PROBLEMATIC IMAGES")
print("="*60)

# Calculate entropy for each image
entropy_data = []
status_distributions = []
image_names = []
valid_images = []

for image_id, status_list in image_status_predictions.items():
    if len(status_list) == len(output_files):  # Only include images with predictions from all files
        # Count frequency of each status
        status_counts = Counter(status_list)
        total_predictions = len(status_list)
        
        # Calculate probabilities
        probabilities = [count / total_predictions for count in status_counts.values()]
        
        # Calculate entropy
        entropy = calculate_entropy(probabilities)
        entropy_data.append(entropy)
        status_distributions.append(status_counts)
        image_names.append(image_id)
        valid_images.append(image_id)

print(f"Analyzing {len(valid_images)} images with complete data from all {len(output_files)} files")

# Create visualizations
plt.style.use('seaborn-v0_8')
fig, axes = plt.subplots(2, 2, figsize=(20, 15))
fig.suptitle('Entropy Analysis of Status Predictions for NON-Problematic Images', fontsize=16, fontweight='bold')

# Plot 1: Bar chart of entropy values (first 50 images for clarity)
display_count = min(50, len(entropy_data))
axes[0, 0].bar(range(display_count), entropy_data[:display_count], color='lightblue', alpha=0.7)
axes[0, 0].set_title(f'Entropy Values (First {display_count} Images)', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Image Index')
axes[0, 0].set_ylabel('Entropy')
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].axhline(y=1.0, color='orange', linestyle='--', alpha=0.7, label='Moderate Disagreement')
axes[0, 0].axhline(y=1.5, color='red', linestyle='--', alpha=0.7, label='High Disagreement')
axes[0, 0].legend()

# Plot 2: Histogram of entropy distribution
axes[0, 1].hist(entropy_data, bins=15, color='lightgreen', alpha=0.7, edgecolor='black')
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

# Plot 4: Comparison with problematic images (if we have that data)
# For now, just show summary statistics
axes[1, 1].text(0.1, 0.9, f'Total Images Analyzed: {len(entropy_data)}', fontsize=12)
axes[1, 1].text(0.1, 0.7, f'Average Entropy: {np.mean(entropy_data):.3f}', fontsize=12)
axes[1, 1].text(0.1, 0.5, f'Max Entropy: {np.max(entropy_data):.3f}', fontsize=12)
axes[1, 1].text(0.1, 0.3, f'Min Entropy: {np.min(entropy_data):.3f}', fontsize=12)
axes[1, 1].text(0.1, 0.1, f'Images with Entropy = 0: {sum(1 for e in entropy_data if e == 0)}', fontsize=12)
axes[1, 1].set_title('Summary Statistics', fontsize=14, fontweight='bold')
axes[1, 1].axis('off')

plt.tight_layout()
plt.show()

# Additional detailed analysis
plt.figure(figsize=(15, 6))
plt.hist(entropy_data, bins=20, color='skyblue', alpha=0.7, edgecolor='black')
plt.title('Entropy Distribution for Non-Problematic Images', fontsize=16, fontweight='bold')
plt.xlabel('Entropy')
plt.ylabel('Number of Images')
plt.grid(True, alpha=0.3)
plt.axvline(x=np.mean(entropy_data), color='red', linestyle='--', label=f'Mean: {np.mean(entropy_data):.3f}')
plt.axvline(x=np.median(entropy_data), color='orange', linestyle='--', label=f'Median: {np.median(entropy_data):.3f}')
plt.legend()
plt.show()

# Print comprehensive summary statistics
print("\n" + "="*60)
print("COMPREHENSIVE SUMMARY STATISTICS")
print("="*60)

if entropy_data:
    entropy_array = np.array(entropy_data)
    
    print(f"Total non-problematic images analyzed: {len(entropy_data)}")
    print(f"Average entropy: {np.mean(entropy_array):.3f}")
    print(f"Median entropy: {np.median(entropy_array):.3f}")
    print(f"Standard deviation: {np.std(entropy_array):.3f}")
    print(f"Maximum entropy: {np.max(entropy_array):.3f}")
    print(f"Minimum entropy: {np.min(entropy_array):.3f}")
    print(f"25th percentile: {np.percentile(entropy_array, 25):.3f}")
    print(f"75th percentile: {np.percentile(entropy_array, 75):.3f}")
    
    print(f"\nAgreement Levels:")
    print(f"Perfect agreement (entropy = 0): {sum(1 for e in entropy_data if e == 0)} images ({sum(1 for e in entropy_data if e == 0)/len(entropy_data)*100:.1f}%)")
    print(f"High agreement (entropy < 1.0): {sum(1 for e in entropy_data if 0 < e < 1.0)} images ({sum(1 for e in entropy_data if 0 < e < 1.0)/len(entropy_data)*100:.1f}%)")
    print(f"Moderate disagreement (1.0 ≤ entropy < 1.5): {sum(1 for e in entropy_data if 1.0 <= e < 1.5)} images ({sum(1 for e in entropy_data if 1.0 <= e < 1.5)/len(entropy_data)*100:.1f}%)")
    print(f"High disagreement (entropy ≥ 1.5): {sum(1 for e in entropy_data if e >= 1.5)} images ({sum(1 for e in entropy_data if e >= 1.5)/len(entropy_data)*100:.1f}%)")

# Show images with highest entropy (potential new problematic images)
print("\n" + "="*60)
print("IMAGES WITH HIGHEST ENTROPY (Potential New Problematic Images)")
print("="*60)

if entropy_data:
    # Get indices of top 10 highest entropy images
    sorted_indices = np.argsort(entropy_data)[::-1]
    
    for i, idx in enumerate(sorted_indices[:10]):  # Top 10
        image_id = valid_images[idx]
        status_list = image_status_predictions[image_id]
        status_counts = Counter(status_list)
        
        print(f"\n{i+1}. {image_id}")
        print(f"   Entropy: {entropy_data[idx]:.3f}")
        print(f"   Status distribution: {dict(status_counts)}")
        print(f"   Most common status: {status_counts.most_common(1)[0][0]} ({status_counts.most_common(1)[0][1]}/{len(status_list)} predictions)")

# Compare with excluded problematic images (if we had that data)
print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)
print(f"Successfully analyzed entropy for {len(entropy_data)} non-problematic images")
print(f"Excluded {len(exclude_image_ids)} problematic images from analysis")