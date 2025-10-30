import json
import pandas as pd

output_files = [f"output{i}.txt" for i in range(1, 13)]

rows = []

for filename in output_files:
    with open(filename, "rb") as f:
        raw_bytes = f.read()
    json_str = raw_bytes.decode('utf-16', errors='ignore')
    try:
        data = json.loads(json_str)
        images = data.get("images", [])
        for image in images:
            image_id = image.get("image_id")
            if not image_id:
                continue

            status = image.get("opening", {}).get("status")
            materials = image.get("materials_sections")
            grouping = image.get("grouping_confidence_level")

            # Convert materials dict to JSON string for Excel cell readability
            materials_str = json.dumps(materials, sort_keys=True)

            rows.append({
                "filename": filename,
                "image_id": image_id,
                "status": status,
                "materials_sections": materials_str,
                "grouping_confidence_level": grouping
            })

    except json.JSONDecodeError as e:
        print(f"JSON decode error in {filename}: {e}")

# Create DataFrame and export
df = pd.DataFrame(rows)
excel_path = "combined_output_data.xlsx"
df.to_excel(excel_path, index=False)

print(f"Data saved to {excel_path}")
