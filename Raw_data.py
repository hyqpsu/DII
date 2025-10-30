import pandas as pd

# Create an empty list for the raw data rows
rows = []

for i in ids:
    g, p = g_by_id[i], p_by_id[i]
    
    # Calculate correctness at desired level (change k=1, k=4 etc.)
    # Here we use OmniClass H@4 as an example, but you can change 'k'
    k = 4
    gcode = (((g.get("omniclass") or {}).get("primary") or {}).get("code") or "")
    pcode = (((p.get("omniclass") or {}).get("primary") or {}).get("code") or "")
    correct = hierarchical_hits(gcode, pcode, k)
    
    # Get the confidence score
    confidence = p.get("grouping_confidence_level", None)
    
    # Add both values (and image_id optionally) to table
    rows.append({"image_id": i, "correct": correct, "confidence": confidence})

# Convert to DataFrame for analysis or CSV saving
df = pd.DataFrame(rows)
print(df.head())
df.to_csv("raw_accuracy_confidence.csv", index=False)
