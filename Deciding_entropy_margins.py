import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# Your existing data (replace with your actual arrays)
accurate_opening_kind_entropy = [0,0,0,0,0,0,0,0,0,0,0,0,0.61938219,0,0,0,0,0,0,0,0,0,0,0,0,0.77934984,0,0,0,0,0,0,0,0.39124356,0,0,0,0,0,0,0,0,0]  # from accurate group
inaccurate_opening_kind_entropy = [0.619,0.619,0.391,0,0,0,0]  # from inaccurate group

# Combine all entropy values for analysis
all_entropies = accurate_opening_kind_entropy + inaccurate_opening_kind_entropy
# Create labels: 0 for accurate, 1 for inaccurate
all_labels = [0] * len(accurate_opening_kind_entropy) + [1] * len(inaccurate_opening_kind_entropy)

# Print all entropy values in an array
print("All entropy values (accurate + inaccurate):")
print(np.array(all_entropies))

print("Accurate group entropies:")
print(np.array(accurate_opening_kind_entropy))
print("Inaccurate group entropies:")
print(np.array(inaccurate_opening_kind_entropy))

print("PRACTICAL THRESHOLD ANALYSIS")
print("=" * 50)

# METHOD 1: Percentile-based threshold (Professor's suggestion 1)
print("\n1. PERCENTILE-BASED THRESHOLD (Accurate Group)")
print("-" * 40)

# Calculate percentiles from the ACCURATE group (this is key!)
percentiles = [90, 95, 97, 99]  # Top 10%, 5%, 3%, 1%

for p in percentiles:
    threshold = np.percentile(accurate_opening_kind_entropy, p)
    print(f"Top {100-p}% threshold: {threshold:.4f}")
    
    # How many inaccurate cases would this catch?
    caught_inaccurate = sum(1 for e in inaccurate_opening_kind_entropy if e > threshold)
    total_inaccurate = len(inaccurate_opening_kind_entropy)
    
    # How many accurate cases would be falsely flagged?
    false_flags = sum(1 for e in accurate_opening_kind_entropy if e > threshold)
    total_accurate = len(accurate_opening_kind_entropy)
    
    print(f"  → Would catch {caught_inaccurate}/{total_inaccurate} inaccurate cases ({caught_inaccurate/total_inaccurate*100:.1f}%)")
    print(f"  → Would falsely flag {false_flags}/{total_accurate} accurate cases ({false_flags/total_accurate*100:.1f}%)")

# METHOD 2: ROC-based cutoff (Professor's suggestion 2)
print("\n2. ROC-BASED CUTOFF (Even if AUC < 0.7)")
print("-" * 40)

# Calculate ROC curve
fpr, tpr, thresholds = roc_curve(all_labels, all_entropies)
roc_auc = auc(fpr, tpr)

print(f"ROC AUC: {roc_auc:.3f}")

# Find optimal threshold (Youden's J statistic)
youden_j = tpr - fpr
optimal_idx = np.argmax(youden_j)
optimal_threshold = thresholds[optimal_idx]

print(f"Optimal threshold (Youden's J): {optimal_threshold:.4f}")
print(f"At this threshold:")
print(f"  → True Positive Rate (catch inaccurate): {tpr[optimal_idx]:.1%}")
print(f"  → False Positive Rate (flag accurate): {fpr[optimal_idx]:.1%}")

# Also check some practical thresholds
print("\nPractical threshold options:")
test_thresholds = [0.1, 0.15, 0.2, 0.25]
for thresh in test_thresholds:
    tpr_val = sum(1 for e in inaccurate_opening_kind_entropy if e > thresh) / len(inaccurate_opening_kind_entropy)
    fpr_val = sum(1 for e in accurate_opening_kind_entropy if e > thresh) / len(accurate_opening_kind_entropy)
    print(f"Threshold {thresh:.2f}: TPR={tpr_val:.1%}, FPR={fpr_val:.1%}")

# METHOD 3: Risk management approach
print("\n3. RISK MANAGEMENT DECISION MATRIX")
print("-" * 40)

# Define cost-benefit tradeoffs
print("Choose threshold based on your risk tolerance:")
print("\nOption A: Conservative (catch most errors, accept more false flags)")
print("  → Use lower threshold (e.g., 90th percentile)")
print("  → Benefit: Catch more true errors")
print("  → Cost: More human review needed")

print("\nOption B: Balanced (good tradeoff)")
print("  → Use medium threshold (e.g., 95th percentile or ROC optimal)")
print("  → Benefit: Reasonable catch rate with manageable review load")

print("\nOption C: Strict (only flag very uncertain cases)")
print("  → Use high threshold (e.g., 99th percentile)")
print("  → Benefit: Minimal false flags")
print("  → Cost: Miss some errors")

# VISUALIZATION
plt.figure(figsize=(15, 5))

# Plot 1: Distribution with threshold lines
plt.subplot(1, 3, 1)
plt.hist(accurate_opening_kind_entropy, alpha=0.7, label='Accurate', bins=20)
plt.hist(inaccurate_opening_kind_entropy, alpha=0.7, label='Inaccurate', bins=20)

# Add threshold lines
percentile_95 = np.percentile(accurate_opening_kind_entropy, 95)
plt.axvline(percentile_95, color='red', linestyle='--', label=f'95th %ile: {percentile_95:.3f}')
plt.axvline(optimal_threshold, color='green', linestyle='--', label=f'ROC optimal: {optimal_threshold:.3f}')

plt.xlabel('Entropy')
plt.ylabel('Frequency')
plt.title('Entropy Distribution with Thresholds')
plt.legend()

# Plot 2: ROC curve
plt.subplot(1, 3, 2)
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.scatter(fpr[optimal_idx], tpr[optimal_idx], color='red', s=100, label='Optimal threshold')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()

# Plot 3: Tradeoff analysis
plt.subplot(1, 3, 3)
threshold_range = np.linspace(min(all_entropies), max(all_entropies), 100)
tpr_values = []
fpr_values = []

for thresh in threshold_range:
    tpr_val = sum(1 for e in inaccurate_opening_kind_entropy if e > thresh) / len(inaccurate_opening_kind_entropy)
    fpr_val = sum(1 for e in accurate_opening_kind_entropy if e > thresh) / len(accurate_opening_kind_entropy)
    tpr_values.append(tpr_val)
    fpr_values.append(fpr_val)

plt.plot(threshold_range, tpr_values, label='True Positive Rate', color='blue')
plt.plot(threshold_range, fpr_values, label='False Positive Rate', color='red')
plt.axvline(percentile_95, color='black', linestyle='--', alpha=0.5, label='95th %ile')
plt.axvline(optimal_threshold, color='green', linestyle='--', alpha=0.5, label='ROC optimal')
plt.xlabel('Threshold')
plt.ylabel('Rate')
plt.title('Threshold Tradeoff Analysis')
plt.legend()

plt.tight_layout()
plt.show()

# FINAL RECOMMENDATION
print("\n" + "="*50)
print("FINAL IMPLEMENTATION RECOMMENDATION")
print("="*50)

print("Based on your professor's guidance, I recommend:")
print(f"\n🔹 PRIMARY THRESHOLD: {percentile_95:.4f} (95th percentile of accurate group)")
print("   - Catches uncertain cases while managing false flags")
print("   - Easy to explain and implement")

print(f"\n🔹 ALTERNATIVE: {optimal_threshold:.4f} (ROC optimal)")
print("   - Mathematically optimal tradeoff")
print("   - Use if you want data-driven optimization")

print("\nIMPLEMENTATION:")
print("For each new prediction:")
print("1. Calculate entropy across all models")
print("2. If entropy > threshold → Flag for human review")
print("3. Otherwise → Accept automated prediction")

print(f"\nExpected results with threshold {percentile_95:.4f}:")
caught = sum(1 for e in inaccurate_opening_kind_entropy if e > percentile_95)
false_flags = sum(1 for e in accurate_opening_kind_entropy if e > percentile_95)
print(f"→ {caught}/{len(inaccurate_opening_kind_entropy)} inaccurate cases caught")
print(f"→ {false_flags}/{len(accurate_opening_kind_entropy)} accurate cases flagged for review")
print(f"→ Total human review needed: {caught + false_flags} out of {len(all_entropies)} images")