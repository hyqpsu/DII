import json
import math
import os
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import pandas as pd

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

# Load gold standard for accuracy classification
try:
    gold = load_json_with_auto_encoding('gold_stub_salvage.json')
    gold_lookup = {img["image_id"]: img for img in gold["images"]}
    print("Gold dataset loaded successfully!")
except:
    print("Warning: Could not load gold dataset. Using problematic image list instead.")
    gold_lookup = None

# Get all output files
output_files = [f for f in os.listdir('.') if f.startswith('output') and (f.endswith('.txt') or f.endswith('.json'))]
output_files.sort()

print(f"Found {len(output_files)} output files")

# Collect predictions and calculate accuracy
image_predictions = {}
image_entropy = {}

for file_path in output_files:
    try:
        data = load_json_with_auto_encoding(file_path)
        for img in data["images"]:
            image_id = img["image_id"]
            if image_id not in image_predictions:
                image_predictions[image_id] = []
            image_predictions[image_id].append({
                'opening_kind': img["opening_kind"],
                'status': img["opening"]["status"]
            })
    except Exception as e:
        print(f"Error processing {file_path}: {e}")

print(f"Collected predictions for {len(image_predictions)} images")

# Calculate entropy for each image
for image_id, predictions in image_predictions.items():
    if len(predictions) == len(output_files):  # Only use images with complete data
        # Calculate entropy for opening_kind
        opening_kind_list = [p['opening_kind'] for p in predictions]
        opening_kind_counts = Counter(opening_kind_list)
        probabilities = [count / len(opening_kind_list) for count in opening_kind_counts.values()]
        opening_kind_entropy = calculate_entropy(probabilities)
        
        # Calculate entropy for status
        status_list = [p['status'] for p in predictions]
        status_counts = Counter(status_list)
        probabilities = [count / len(status_list) for count in status_counts.values()]
        status_entropy = calculate_entropy(probabilities)
        
        image_entropy[image_id] = {
            'opening_kind_entropy': opening_kind_entropy,
            'status_entropy': status_entropy
        }

print(f"Calculated entropy for {len(image_entropy)} images")

# Classify images as accurate vs inaccurate
accurate_images = []
inaccurate_images = []

if gold_lookup:
    # Use gold standard for accuracy classification
    for image_id, entropy_data in image_entropy.items():
        if image_id in gold_lookup:
            gold_img = gold_lookup[image_id]
            # Check if majority prediction matches gold standard
            predictions = image_predictions[image_id]
            opening_kind_list = [p['opening_kind'] for p in predictions]
            status_list = [p['status'] for p in predictions]
            
            majority_opening_kind = Counter(opening_kind_list).most_common(1)[0][0]
            majority_status = Counter(status_list).most_common(1)[0][0]
            
            if (majority_opening_kind == gold_img["opening_kind"] and 
                majority_status == gold_img["opening"]["status"]):
                accurate_images.append(image_id)
            else:
                inaccurate_images.append(image_id)
else:
    # Fallback: Use your problematic image lists
    problematic_status_images = [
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
    
    problematic_opening_kind_images = [
        "20250618_192308888_iOS.png",
        "20250618_192502981_iOS.png",
        "20250618_193128368_iOS.png",
        "Metal%20door.jpg",
        "image_1661522681013_1_left.jpeg",
        "image_1661530224307_1_left.jpeg",
        "image_1661530429517_2_right.jpeg"
    ]
    
    for image_id in image_entropy.keys():
        if (image_id in problematic_status_images or 
            image_id in problematic_opening_kind_images):
            inaccurate_images.append(image_id)
        else:
            accurate_images.append(image_id)

print(f"Accurate group: {len(accurate_images)} images")
print(f"Inaccurate group: {len(inaccurate_images)} images")

# Prepare data for statistical testing
accurate_opening_kind_entropy = [image_entropy[img]['opening_kind_entropy'] for img in accurate_images]
inaccurate_opening_kind_entropy = [image_entropy[img]['opening_kind_entropy'] for img in inaccurate_images]

accurate_status_entropy = [image_entropy[img]['status_entropy'] for img in accurate_images]
inaccurate_status_entropy = [image_entropy[img]['status_entropy'] for img in inaccurate_images]

# Statistical Tests
print("\n" + "="*60)
print("STATISTICAL SIGNIFICANCE TESTING")
print("="*60)

# Test for normality (Shapiro-Wilk test)
print("\n1. NORMALITY TEST (Shapiro-Wilk):")
print("   H0: Data is normally distributed")
print("   Ha: Data is not normally distributed")
print("   Significance level: α = 0.05")

# Opening_kind entropy normality
_, p_accurate_kind = stats.shapiro(accurate_opening_kind_entropy)
_, p_inaccurate_kind = stats.shapiro(inaccurate_opening_kind_entropy)
print(f"\n   Opening_kind entropy:")
print(f"   Accurate group p-value: {p_accurate_kind:.4f} {'(Normal)' if p_accurate_kind > 0.05 else '(Not Normal)'}")
print(f"   Inaccurate group p-value: {p_inaccurate_kind:.4f} {'(Normal)' if p_inaccurate_kind > 0.05 else '(Not Normal)'}")

# Status entropy normality
_, p_accurate_status = stats.shapiro(accurate_status_entropy)
_, p_inaccurate_status = stats.shapiro(inaccurate_status_entropy)
print(f"\n   Status entropy:")
print(f"   Accurate group p-value: {p_accurate_status:.4f} {'(Normal)' if p_accurate_status > 0.05 else '(Not Normal)'}")
print(f"   Inaccurate group p-value: {p_inaccurate_status:.4f} {'(Normal)' if p_inaccurate_status > 0.05 else '(Not Normal)'}")

# Choose appropriate test based on normality
use_parametric = (p_accurate_kind > 0.05 and p_inaccurate_kind > 0.05 and 
                  p_accurate_status > 0.05 and p_inaccurate_status > 0.05)

if use_parametric:
    print("\n2. INDEPENDENT SAMPLES T-TEST (Parametric):")
    print("   H0: Mean entropy is equal between groups")
    print("   Ha: Mean entropy is different between groups")
    
    # Opening_kind t-test
    t_stat_kind, p_value_kind = stats.ttest_ind(accurate_opening_kind_entropy, 
                                               inaccurate_opening_kind_entropy)
    print(f"\n   Opening_kind entropy:")
    print(f"   t-statistic: {t_stat_kind:.4f}, p-value: {p_value_kind:.4f}")
    print(f"   {'SIGNIFICANT' if p_value_kind < 0.05 else 'NOT SIGNIFICANT'} difference")
    
    # Status t-test
    t_stat_status, p_value_status = stats.ttest_ind(accurate_status_entropy, 
                                                   inaccurate_status_entropy)
    print(f"\n   Status entropy:")
    print(f"   t-statistic: {t_stat_status:.4f}, p-value: {p_value_status:.4f}")
    print(f"   {'SIGNIFICANT' if p_value_status < 0.05 else 'NOT SIGNIFICANT'} difference")
    
else:
    print("\n2. MANN-WHITNEY U TEST (Non-parametric):")
    print("   H0: Distributions are equal between groups")
    print("   Ha: Distributions are different between groups")
    
    # Opening_kind Mann-Whitney U test
    u_stat_kind, p_value_kind = stats.mannwhitneyu(accurate_opening_kind_entropy, 
                                                  inaccurate_opening_kind_entropy,
                                                  alternative='two-sided')
    print(f"\n   Opening_kind entropy:")
    print(f"   U-statistic: {u_stat_kind:.4f}, p-value: {p_value_kind:.4f}")
    print(f"   {'SIGNIFICANT' if p_value_kind < 0.05 else 'NOT SIGNIFICANT'} difference")
    
    # Status Mann-Whitney U test
    u_stat_status, p_value_status = stats.mannwhitneyu(accurate_status_entropy, 
                                                      inaccurate_status_entropy,
                                                      alternative='two-sided')
    print(f"\n   Status entropy:")
    print(f"   U-statistic: {u_stat_status:.4f}, p-value: {p_value_status:.4f}")
    print(f"   {'SIGNIFICANT' if p_value_status < 0.05 else 'NOT SIGNIFICANT'} difference")

# Effect size calculation
print("\n3. EFFECT SIZE ANALYSIS:")
def cohens_d(group1, group2):
    """Calculate Cohen's d effect size"""
    n1, n2 = len(group1), len(group2)
    mean1, mean2 = np.mean(group1), np.mean(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1 + n2 - 2))
    return (mean1 - mean2) / pooled_std

# Opening_kind effect size
d_kind = cohens_d(inaccurate_opening_kind_entropy, accurate_opening_kind_entropy)
print(f"\n   Opening_kind entropy:")
print(f"   Cohen's d: {d_kind:.4f}")
print(f"   Interpretation: {'Small' if abs(d_kind) < 0.2 else 'Medium' if abs(d_kind) < 0.8 else 'Large'} effect")

# Status effect size
d_status = cohens_d(inaccurate_status_entropy, accurate_status_entropy)
print(f"\n   Status entropy:")
print(f"   Cohen's d: {d_status:.4f}")
print(f"   Interpretation: {'Small' if abs(d_status) < 0.2 else 'Medium' if abs(d_status) < 0.8 else 'Large'} effect")

# Descriptive statistics
print("\n4. DESCRIPTIVE STATISTICS:")
print(f"\n   Opening_kind entropy:")
print(f"   Accurate group: Mean = {np.mean(accurate_opening_kind_entropy):.4f}, SD = {np.std(accurate_opening_kind_entropy):.4f}")
print(f"   Inaccurate group: Mean = {np.mean(inaccurate_opening_kind_entropy):.4f}, SD = {np.std(inaccurate_opening_kind_entropy):.4f}")

print(f"\n   Status entropy:")
print(f"   Accurate group: Mean = {np.mean(accurate_status_entropy):.4f}, SD = {np.std(accurate_status_entropy):.4f}")
print(f"   Inaccurate group: Mean = {np.mean(inaccurate_status_entropy):.4f}, SD = {np.std(inaccurate_status_entropy):.4f}")

# Visualization
plt.figure(figsize=(15, 6))

# Box plot for opening_kind entropy
plt.subplot(1, 2, 1)
box_data = [accurate_opening_kind_entropy, inaccurate_opening_kind_entropy]
plt.boxplot(box_data, labels=['Accurate', 'Inaccurate'])
plt.title('Opening_Kind Entropy: Accurate vs Inaccurate Groups')
plt.ylabel('Entropy')

# Box plot for status entropy
plt.subplot(1, 2, 2)
box_data = [accurate_status_entropy, inaccurate_status_entropy]
plt.boxplot(box_data, labels=['Accurate', 'Inaccurate'])
plt.title('Status Entropy: Accurate vs Inaccurate Groups')
plt.ylabel('Entropy')

plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("INTERPRETATION GUIDE:")
print("="*60)
print("1. p-value < 0.05: Statistically significant difference")
print("2. Cohen's d > 0.8: Large practical significance")
print("3. Higher entropy in inaccurate group: Models disagree more on wrong predictions")
print("4. This suggests entropy can be used as an uncertainty indicator")