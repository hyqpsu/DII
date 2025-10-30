import json
import math
from collections import defaultdict, Counter
import matplotlib.pyplot as plt

def normalize_name(name):
    return name.lower().strip()

output_files = [f"output{i}.txt" for i in range(1, 12)]

# Step 1: Load all outputs
all_pred_images = []

for filename in output_files:
    with open(filename, "rb") as f:  # read as binary to help encoding issues
        raw_bytes = f.read()
    json_str = raw_bytes.decode('utf-16', errors='ignore')  # decode ignoring decode errors
    try:
        pred_images = json.loads(json_str)["images"]
        all_pred_images.append(pred_images)
    except json.JSONDecodeError as e:
        print(f"JSON decode error in {filename}: {e}")

# Step 2: Aggregate fields by image_id
image_data = defaultdict(lambda: {"status": [], "materials_sections": [], "grouping_confidence_level": []})

for run_preds in all_pred_images:
    for image in run_preds:
        image_id = image.get("image_id")
        image_data[image_id]["status"].append(image.get("opening", {}).get("status"))

        materials = image.get("materials_sections", {})
        # Extract normalized (key, name, confidence) tuples sorted by key for better comparison
        material_summary = tuple(
            (k, normalize_name(v.get("name", "")), v.get("materials_recognition_value", 0))
            for k, v in sorted(materials.items())
        )
        image_data[image_id]["materials_sections"].append(material_summary)

        image_data[image_id]["grouping_confidence_level"].append(image.get("grouping_confidence_level"))

# Step 3: Define entropy calculation helper
def calculate_entropy(values):
    counts = Counter(values)
    total = sum(counts.values())
    probabilities = [count / total for count in counts.values()]
    entropy = -sum(p * math.log2(p) for p in probabilities if p > 0)
    return entropy

# Step 4: Calculate entropy per image per field and print results
for image_id, fields in image_data.items():
    status_entropy = calculate_entropy(fields["status"])
    materials_entropy = calculate_entropy(fields["materials_sections"])
    grouping_entropy = calculate_entropy(fields["grouping_confidence_level"])

    print(f"Image ID: {image_id}")
    print(f"  Status Entropy: {status_entropy:.3f}")
    print(f"  Materials Sections Entropy: {materials_entropy:.3f}")
    print(f"  Grouping Confidence Level Entropy: {grouping_entropy:.3f}")
    print("-" * 50)




# Prepare lists to collect entropy values calculated previously
status_entropies = []
materials_entropies = []
grouping_entropies = []

for image_id, fields in image_data.items():
    status_entropies.append(calculate_entropy(fields["status"]))
    materials_entropies.append(calculate_entropy(fields["materials_sections"]))
    grouping_entropies.append(calculate_entropy(fields["grouping_confidence_level"]))

# Plot histograms side by side
fig, axs = plt.subplots(1, 3, figsize=(18, 5))

axs[0].hist(status_entropies, bins=20, color='skyblue', edgecolor='black')
axs[0].set_title('Status Entropy Distribution')
axs[0].set_xlabel('Entropy')
axs[0].set_ylabel('Frequency')

axs[1].hist(materials_entropies, bins=20, color='lightgreen', edgecolor='black')
axs[1].set_title('Materials Sections Entropy Distribution')
axs[1].set_xlabel('Entropy')
axs[1].set_ylabel('Frequency')

axs[2].hist(grouping_entropies, bins=20, color='salmon', edgecolor='black')
axs[2].set_title('Grouping Confidence Level Entropy Distribution')
axs[2].set_xlabel('Entropy')
axs[2].set_ylabel('Frequency')

plt.tight_layout()
plt.show()
