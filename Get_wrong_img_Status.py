import json
import os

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

try:
    # Load both files with correct encoding
    predicted = load_json_with_auto_encoding('output.json')
    gold = load_json_with_auto_encoding('gold_stub_salvage.json')
    
    print("Files loaded successfully!")
    print(f"Predicted images: {len(predicted['images'])}")
    print(f"Gold images: {len(gold['images'])}")
    
    # Find mismatches - ONLY check status, not opening_kind
    wrong_image_ids = []
    gold_lookup = {img["image_id"]: img for img in gold["images"]}
    
    for pred_img in predicted["images"]:
        image_id = pred_img["image_id"]
        gold_img = gold_lookup.get(image_id)
        
        if gold_img:
            try:
                pred_status = pred_img["opening"]["status"]
                gold_status = gold_img["opening"]["status"]
                
                # Only check status difference
                if pred_status != gold_status:
                    wrong_image_ids.append(image_id)
                    print(f"\nMismatch for {image_id}:")
                    print(f"  Status: Predicted '{pred_status}' vs Gold '{gold_status}'")
                    
            except KeyError as e:
                print(f"Key error for image {image_id}: {e}")
        else:
            print(f"Warning: {image_id} not found in gold dataset")
    
    print("\n" + "="*50)
    print(f"Total images with wrong status predictions: {len(wrong_image_ids)}")
    print("Wrong image IDs (status mismatch only):")
    for img_id in wrong_image_ids:
        print(f"  - {img_id}")
        
except Exception as e:
    print(f"Error in comparison: {e}")