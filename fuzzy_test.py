import json
from thefuzz import fuzz
import os

def load_and_fix_json(filepath):
    """
    Safely loads a JSON file. It tries to read as UTF-8, but falls back to
    UTF-16 if an encoding error is detected. It also attempts to fix incomplete JSON.
    """
    if not os.path.exists(filepath):
        print(f"Error: File not found at '{filepath}'")
        return None

    content = None
    try:
        # First, try to read the file with the standard UTF-8 encoding
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
    except UnicodeDecodeError:
        # If that fails, it's likely UTF-16. Let's try that.
        print(f"Warning: '{filepath}' is not UTF-8. Retrying with UTF-16 encoding.")
        try:
            with open(filepath, 'r', encoding='utf-16') as f:
                content = f.read()
        except Exception as e:
            print(f"An unexpected error occurred while reading '{filepath}' with UTF-16: {e}")
            return None
    except Exception as e:
        print(f"An unexpected error occurred while reading '{filepath}': {e}")
        return None

    if content is None:
        return None

    try:
        # First, try to load the content as-is
        return json.loads(content)
    except json.JSONDecodeError:
        # If it fails, we'll try to fix it
        print(f"Warning: Could not decode JSON from '{filepath}'. Attempting to auto-fix incomplete file.")
        try:
            # Append the closing bracket and brace and try again
            fixed_content = content.strip()
            fixed_content += ']}'
            return json.loads(fixed_content)
        except json.JSONDecodeError as e:
            # If it still fails, the error is something else
            print(f"Error: Auto-fix failed for '{filepath}'. The file likely has a different syntax error.")
            print(f"  Details: {e}")
            return None


def evaluate_revised_output(gold_file, output_file, threshold=60):
    """
    Compares the primary omniclass name from the gold standard against the most
    relevant material section from the output file.
    """
    print(f"Loading gold standard from: {gold_file}")
    gold_data = load_and_fix_json(gold_file)
    
    print(f"Loading output data from: {output_file}\n")
    output_data = load_and_fix_json(output_file)

    if not gold_data or not output_data:
        print("Evaluation stopped due to file loading errors.")
        return

    gold_map = {img['image_id']: img for img in gold_data.get('images', [])}
    output_map = {img['image_id']: img for img in output_data.get('images', [])}

    total_comparisons = 0
    correct_matches = 0
    mismatches = []

    for image_id, gold_record in gold_map.items():
        if image_id not in output_map:
            continue

        output_record = output_map[image_id]
        
        try:
            gold_name = gold_record['omniclass']['primary']['name'].lower()
        except (KeyError, TypeError):
            print(f"Warning: Could not find omniclass name for '{image_id}' in gold standard. Skipping.")
            continue
            
        opening_kind = gold_record.get('opening_kind', 'door')
        if opening_kind == 'door':
            target_section = 'Leaf material'
        elif opening_kind == 'window':
            target_section = 'Frame material'
        else:
            print(f"Warning: Unknown opening_kind '{opening_kind}' for '{image_id}'. Skipping.")
            continue

        try:
            output_materials = output_record.get('materials_sections', {})
            output_name = output_materials[target_section]['name'].lower()
        except KeyError:
            print(f"Warning: Could not find section '{target_section}' for '{image_id}' in output file. Skipping.")
            continue
            
        if "n/a" in output_name or "none" in output_name:
            continue

        total_comparisons += 1
        
        score = fuzz.token_set_ratio(gold_name, output_name)

        if score >= threshold:
            correct_matches += 1
        else:
            mismatches.append({
                "image_id": image_id,
                "gold_value": gold_name,
                "output_value": output_name,
                "score": score,
                "section_checked": target_section
            })

    # --- Reporting Results ---
    print("------ REVISED EVALUATION SUMMARY ------")
    if total_comparisons > 0:
        accuracy = (correct_matches / total_comparisons) * 100
        print(f"Total Items Compared: {total_comparisons}")
        print(f"Correct Matches (Score >= {threshold}): {correct_matches}")
        print(f"Accuracy: {accuracy:.2f}%")
    else:
        print("No items were compared. Check file contents and structures.")

    if mismatches:
        print("\n------ MISMATCH DETAILS ------")
        for mismatch in mismatches:
            print(f"  Image ID: {mismatch['image_id']}")
            print(f"    - Gold Standard (from omniclass): '{mismatch['gold_value']}'")
            print(f"    - Your Output (from '{mismatch['section_checked']}'): '{mismatch['output_value']}'")
            print(f"    - Fuzzy Score: {mismatch['score']}")
            print("-" * 20)

# --- Main Execution ---
if __name__ == "__main__":
    gold_standard_file = 'gold_stub_salvage.json'
    output_to_test_file = 'output1.txt'
    
    evaluate_revised_output(gold_standard_file, output_to_test_file, threshold=60)