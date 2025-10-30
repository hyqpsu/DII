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
    
    # Find mismatches - ONLY check opening_kind, not status
    wrong_image_ids = []
    gold_lookup = {img["image_id"]: img for img in gold["images"]}
    
    for pred_img in predicted["images"]:
        image_id = pred_img["image_id"]
        gold_img = gold_lookup.get(image_id)
        
        if gold_img:
            try:
                pred_kind = pred_img["opening_kind"]
                gold_kind = gold_img["opening_kind"]
                
                # Only check opening_kind difference
                if pred_kind != gold_kind:
                    wrong_image_ids.append(image_id)
                    print(f"\nMismatch for {image_id}:")
                    print(f"  Opening Kind: Predicted '{pred_kind}' vs Gold '{gold_kind}'")
                    
            except KeyError as e:
                print(f"Key error for image {image_id}: {e}")
        else:
            print(f"Warning: {image_id} not found in gold dataset")
    
    print("\n" + "="*50)
    print(f"Total images with wrong opening_kind predictions: {len(wrong_image_ids)}")
    print("Wrong image IDs (opening_kind mismatch only):")
    for img_id in wrong_image_ids:
        print(f"  - {img_id}")
        
    # Additional analysis: Show distribution of errors
    if wrong_image_ids:
        print("\n" + "="*50)
        print("ERROR ANALYSIS BY TYPE:")
        print("="*50)
        
        error_types = {}
        for pred_img in predicted["images"]:
            image_id = pred_img["image_id"]
            if image_id in wrong_image_ids:
                gold_img = gold_lookup[image_id]
                pred_kind = pred_img["opening_kind"]
                gold_kind = gold_img["opening_kind"]
                
                error_type = f"{gold_kind} → {pred_kind}"
                if error_type not in error_types:
                    error_types[error_type] = []
                error_types[error_type].append(image_id)
        
        # Sort by frequency
        sorted_errors = sorted(error_types.items(), key=lambda x: len(x[1]), reverse=True)
        
        for error_type, images in sorted_errors:
            print(f"\n{error_type}: {len(images)} images")
            for img_id in images[:5]:  # Show first 5 examples
                print(f"  - {img_id}")
            if len(images) > 5:
                print(f"  ... and {len(images) - 5} more")
                
except Exception as e:
    print(f"Error in comparison: {e}")