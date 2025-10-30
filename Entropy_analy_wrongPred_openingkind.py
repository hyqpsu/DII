import json
import math
import os
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np

# List of specific image IDs with opening_kind mismatches
target_image_ids = [
    "20250618_192308888_iOS.png",
    "20250618_192502981_iOS.png",
    "20250618_193128368_iOS.png",
    "Metal%20door.jpg",
    "image_1661522681013_1_left.jpeg",
    "image_1661530224307_1_left.jpeg",
    "image_1661530429517_2_right.jpeg"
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

# Dictionary to store opening_kind predictions for each target image
image_opening_kind_predictions = {image_id: [] for image_id in target_image_ids}

# Process each output file
for file_path in output_files:
    print(f"\nProcessing {file_path}...")
    
    try:
        # Load the output file
        data = load_json_with_auto_encoding(file_path)
        
        # Create a lookup for images in this file
        file_images = {img["image_id"]: img for img in data["images"]}
        
        # Extract opening_kind predictions for target images
        for image_id in target_image_ids:
            if image_id in file_images:
                opening_kind = file_images[image_id]["opening_kind"]
                image_opening_kind_predictions[image_id].append(opening_kind)
            else:
                print(f"  {image_id} not found in {file_path}")
                
    except Exception as e:
        print(f"Error processing {file_path}: {e}")

print("\n" + "="*60)
print("ENTROPY ANALYSIS FOR OPENING_KIND PREDICTIONS")
print("="*60)

# Calculate entropy and prepare data for plotting
entropy_data = []
opening_kind_distributions = []
image_names_short = []  # Shortened names for plotting
valid_images = []

for image_id in target_image_ids:
    opening_kind_list = image_opening_kind_predictions[image_id]
    
    if opening_kind_list:
        # Count frequency of each opening_kind
        opening_kind_counts = Counter(opening_kind_list)
        total_predictions = len(opening_kind_list)
        
        # Calculate probabilities
        probabilities = [count / total_predictions for count in opening_kind_counts.values()]
        
        # Calculate entropy
        entropy = calculate_entropy(probabilities)
        entropy_data.append(entropy)
        
        # Store distribution for plotting
        opening_kind_distributions.append(opening_kind_counts)
        
        # Create shortened image names for labels
        if len(image_id) > 20:
            short_name = image_id[:15] + "..."
        else:
            short_name = image_id
        image_names_short.append(short_name)
        valid_images.append(image_id)
        
        print(f"{image_id}: Entropy = {entropy:.3f}")
        print(f"  Distribution: {dict(opening_kind_counts)}")

# Create visualizations
plt.style.use('seaborn-v0_8')
fig, axes = plt.subplots(2, 2, figsize=(20, 15))
fig.suptitle('Entropy Analysis of Opening_Kind Predictions for Problematic Images', fontsize=16, fontweight='bold')

# Plot 1: Bar chart of entropy values
axes[0, 0].bar(range(len(entropy_data)), entropy_data, color='lightblue', alpha=0.7)
axes[0, 0].set_title('Entropy Values for Each Image', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Image Index')
axes[0, 0].set_ylabel('Entropy')
axes[0, 0].grid(True, alpha=0.3)

# Add horizontal lines for interpretation
axes[0, 0].axhline(y=0.5, color='orange', linestyle='--', alpha=0.7, label='Moderate Disagreement')
axes[0, 0].axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='High Disagreement')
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
    'High Agreement (Entropy < 0.5)': sum(1 for e in entropy_data if 0 < e < 0.5),
    'Moderate Disagreement (0.5 ≤ Entropy < 1.0)': sum(1 for e in entropy_data if 0.5 <= e < 1.0),
    'High Disagreement (Entropy ≥ 1.0)': sum(1 for e in entropy_data if e >= 1.0)
}

colors = ['#4CAF50', '#8BC34A', '#FFC107', '#F44336']
axes[1, 0].pie(agreement_levels.values(), labels=agreement_levels.keys(), autopct='%1.1f%%', 
               colors=colors, startangle=90)
axes[1, 0].set_title('Agreement Levels Among Models', fontsize=14, fontweight='bold')

# Plot 4: Opening_kind distribution for all images
if entropy_data:
    # Since opening_kind has only 2 possible values (door/window), we can show all images
    for i, (image_id, distribution) in enumerate(zip(valid_images, opening_kind_distributions)):
        kinds = list(distribution.keys())
        counts = list(distribution.values())
        
        # Create horizontal bar plot
        y_pos = np.arange(len(kinds))
        axes[1, 1].barh(y_pos + i*0.3, counts, height=0.2, label=image_names_short[i], alpha=0.7)
    
    # Get all unique opening_kind values for y-axis labels
    all_kinds = set()
    for dist in opening_kind_distributions:
        all_kinds.update(dist.keys())
    all_kinds = sorted(list(all_kinds))
    
    axes[1, 1].set_yticks(np.arange(len(all_kinds)) + (len(valid_images)-1)*0.15)
    axes[1, 1].set_yticklabels(all_kinds)
    axes[1, 1].set_title('Opening_Kind Distribution for All Images', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Number of Predictions')
    axes[1, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()

# Additional detailed plot: Entropy vs Image (with full names)
plt.figure(figsize=(12, 6))
bars = plt.bar(range(len(entropy_data)), entropy_data, color='lightcoral', alpha=0.7)

# Color bars based on entropy level
for i, bar in enumerate(bars):
    if entropy_data[i] == 0:
        bar.set_color('green')
    elif entropy_data[i] < 0.5:
        bar.set_color('lightgreen')
    elif entropy_data[i] < 1.0:
        bar.set_color('orange')
    else:
        bar.set_color('red')

plt.title('Entropy Analysis for Each Problematic Image (Opening_Kind)', fontsize=16, fontweight='bold')
plt.xlabel('Image Index')
plt.ylabel('Entropy')
plt.xticks(range(len(image_names_short)), image_names_short, rotation=45, ha='right')
plt.grid(True, alpha=0.3)

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='green', label='Perfect Agreement (0)'),
    Patch(facecolor='lightgreen', label='High Agreement (<0.5)'),
    Patch(facecolor='orange', label='Moderate Disagreement (0.5-1.0)'),
    Patch(facecolor='red', label='High Disagreement (≥1.0)')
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
    print(f"Images with high agreement (entropy < 0.5): {sum(1 for e in entropy_data if 0 < e < 0.5)}")
    print(f"Images with moderate disagreement (0.5 ≤ entropy < 1.0): {sum(1 for e in entropy_data if 0.5 <= e < 1.0)}")
    print(f"Images with high disagreement (entropy ≥ 1.0): {sum(1 for e in entropy_data if e >= 1.0)}")

# Show detailed analysis for each image
print("\nDETAILED ANALYSIS FOR EACH IMAGE:")
print("="*60)

for i, image_id in enumerate(valid_images):
    opening_kind_list = image_opening_kind_predictions[image_id]
    distribution = opening_kind_distributions[i]
    entropy = entropy_data[i]
    
    print(f"\n{i+1}. {image_id}")
    print(f"   Entropy: {entropy:.3f}")
    print(f"   Predictions: {dict(distribution)}")
    
    # Determine majority prediction
    majority_kind, majority_count = distribution.most_common(1)[0]
    total = len(opening_kind_list)
    percentage = (majority_count / total) * 100
    print(f"   Majority prediction: {majority_kind} ({majority_count}/{total}, {percentage:.1f}%)")
    
    # Interpretation
    if entropy == 0:
        print("   → All models agree on the same opening_kind")
    elif entropy < 0.5:
        print("   → High agreement among models")
    elif entropy < 1.0:
        print("   → Moderate disagreement among models")
    else:
        print("   → High disagreement among models")

# Show images with highest entropy
print("\nIMAGES WITH HIGHEST ENTROPY (Most Disagreement):")
if entropy_data:
    sorted_indices = np.argsort(entropy_data)[::-1]  # Descending order
    for i, idx in enumerate(sorted_indices):  # Show all
        image_id = valid_images[idx]
        distribution = opening_kind_distributions[idx]
        print(f"\n{i+1}. {image_id}")
        print(f"   Entropy: {entropy_data[idx]:.3f}")
        print(f"   Opening_kind distribution: {dict(distribution)}")