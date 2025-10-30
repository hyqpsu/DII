import json
import pandas as pd
import re

# Load gold and predicted data
with open("gold_stub_salvage.json", "r", encoding="utf-8") as f:
    gold = json.load(f)["images"]

with open("output.txt", "r", encoding="utf-16") as f:
    pred_json_str = f.read()
pred = json.loads(pred_json_str)["images"]

# Helper functions
def norm_str(x):
    return re.sub(r"\s+", " ", str(x or "").strip().lower())

def tokens_for_omniclass(code):
    code = norm_str(code).replace("\u00a0", " ")
    code = re.sub(r"[^0-9\- ]", "", code)
    return [t for t in code.split(" ") if t]

def hierarchical_hits(g_code, p_code, k):
    gt = tokens_for_omniclass(g_code)[:k]
    pr = tokens_for_omniclass(p_code)[:k]
    return int(gt == pr) if gt and pr else 0

# Index by image_id for quick access
g_by_id = {r["image_id"]: r for r in gold}
p_by_id = {r["image_id"]: r for r in pred}

# Common image IDs between gold and predictions
ids = sorted(set(g_by_id) & set(p_by_id))

# Build the list of results
rows = []
for i in ids:
    g = g_by_id[i]
    p = p_by_id[i]
    
    gcode = (((g.get("omniclass") or {}).get("primary") or {}).get("code") or "")
    pcode = (((p.get("omniclass") or {}).get("primary") or {}).get("code") or "")
    
    correct_H1 = hierarchical_hits(gcode, pcode, 1)
    correct_H2 = hierarchical_hits(gcode, pcode, 2)
    correct_H3 = hierarchical_hits(gcode, pcode, 3)
    correct_H4 = hierarchical_hits(gcode, pcode, 4)
    
    confidence = p.get("grouping_confidence_level", None)
    
    rows.append({
        "image_id": i,
        "correct_H1": correct_H1,
        "correct_H2": correct_H2,
        "correct_H3": correct_H3,
        "correct_H4": correct_H4,
        "confidence": confidence
    })

# Create DataFrame for further processing
df = pd.DataFrame(rows)

print(df.head())

# Save to CSV for offline analysis or visualization
df.to_csv("raw_accuracy_confidence_all_levels.csv", index=False)
