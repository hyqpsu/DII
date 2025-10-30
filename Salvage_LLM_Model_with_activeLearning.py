import json
import os
from typing import List, Dict, Any
from urllib.parse import urlparse
import numpy as np
from openai import OpenAI
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score, cohen_kappa_score
from collections import Counter
import time

# --- 1. CONFIGURATION & INITIALIZATION ---

# TODO: IMPORTANT - Set your OpenAI API Key here
# client = OpenAI(api_key="YOUR_API_KEY_HERE")
# For security, it's better to set this as an environment variable
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))


MODEL_VISION = "gpt-4o-mini"  # Vision model for analysis
MODEL_EMBEDDING = "text-embedding-3-small" # Embedding model for diversity analysis
PROJECT = "Salvage Assessment for Openings (Doors + Windows)"

# All available image URLs
ALL_IMAGE_URLS = [
    "https://zhengluresearch.blob.core.windows.net/trainingdatasets/123240-T.jpg",
    "https://zhengluresearch.blob.core.windows.net/trainingdatasets/20221013_19_21_36_038_000_2s9Ef9rig0clHSdLO5EwsM2bFO13_F_3264_2448.jpg",
    "https://zhengluresearch.blob.core.windows.net/trainingdatasets/20221016_15_45_35_128_000_0xAuTsvwUKcqyaWS0XuKtc9sQN52_F_3264_2448.jpg",
    # ... (add all your other URLs here) ...
    "https://zhengluresearch.blob.core.windows.net/trainingdatasets/wood-louvre-door.jpg" ,
    "https://zhengluresearch.blob.core.windows.net/trainingdatasets/20240827_211643001_iOS.png"
]

# Active Learning Parameters
VALIDATION_SET_SIZE = 50
BATCH_SIZE = 15  # B: Number of images to label per cycle
NUM_INFERENCE_RUNS = 10 # T: Number of times to run inference for uncertainty
MAX_CYCLES = 5 # Max number of AL cycles to run

# Your existing prompts, schema, etc. (mostly unchanged)
# I've moved them into a helper function for clarity
def get_prompts_and_schema():
    # --- This block contains your original OMNICLASS setup, prompts, and schema ---
    OMNICLASS_DOOR_CODES = [("23-17 11 00", "Doors"), ("23-17 11 13", "Metal Doors"), ("23-17 11 13 11", "Hollow Metal Doors"), ("23-17 11 13 15", "Steel Doors"), ("23-17 11 13 19", "Sliding Metal Doors"), ("23-17 11 13 21", "Folding Metal Doors"), ("23-17 11 13 25", "Overhead Metal Doors"), ("23-17 11 15", "Wood Doors"), ("23-17 11 15 13", "Flush Wood Doors"), ("23-17 11 15 19", "Stile and Rail Wood Doors"), ("23-17 11 15 25", "Sliding Wood Doors"), ("23-17 11 15 27", "Folding Wood Doors"), ("23-17 11 17", "Plastic Doors"), ("23-17 11 19", "Composite Doors"), ("23-17 11 19 11", "Fiberglass Composite Doors"), ("23-17 11 21", "Glazed Doors"), ("23-17 11 23", "All Glass Doors"), ("23-17 11 23 11", "Swinging All Glass Doors"), ("23-17 11 23 13", "Sliding All Glass Doors"), ("23-17 11 23 17", "Revolving All Glass Doors"), ("23-17 11 31", "Fire Doors"), ("23-17 11 37", "Controlled Environment Doors"), ("23-17 11 37 11", "Cold Storage Doors"), ("23-17 11 45", "Traffic Doors"), ("23-17 11 47", "Pressure Resistant Doors"), ("23-17 11 49", "Security Rated Door"), ("23-17 11 49 11", "Blast Resistant Doors"), ("23-17 11 49 13", "Forced Entry Door")]
    OMNICLASS_WINDOW_CODES = [("23-17 13 00", "Windows"), ("23-17 13 13", "Metal Windows"), ("23-17 13 13 11", "Metal Fixed Windows"), ("23-17 13 13 13", "Metal Horizontal Sliding Windows"), ("23-17 13 13 15", "Metal Single Hung Windows"), ("23-17 13 13 17", "Metal Double Hung Windows"), ("23-17 13 13 21", "Metal Awning Windows"), ("23-17 13 13 23", "Metal Casement Windows"), ("23-17 13 13 25", "Metal Hopper Windows"), ("23-17 13 15", "Wood Windows"), ("23-17 13 15 11", "Wood Fixed Windows"), ("23-17 13 15 13", "Wood Horizontal Sliding Windows"), ("23-17 13 15 17", "Wood Double Hung Windows"), ("23-17 13 17", "Plastic Windows"), ("23-17 13 19", "Composite Windows"), ("23-17 13 21", "Projecting Windows"), ("23-17 13 21 11", "Bay Windows"), ("23-17 13 21 13", "Bow Windows"), ("23-17 13 23", "Roof Windows"), ("23-17 13 25", "Masonry Windows"), ("23-17 13 25 11", "Glass Masonry Unit Windows"), ("23-17 13 27", "Special Purpose Windows"), ("23-17 13 27 11", "Fire Rated Windows"), ("23-17 13 29", "Security Windows"), ("23-17 13 29 11", "Ballistic Resistant Windows"), ("23-17 13 29 13", "Blast Resistant Windows"), ("23-17 13 29 15", "Impact Resistant Windows")]
    OMNICLASS_DOOR_CODE_ENUM = [c for c, _ in OMNICLASS_DOOR_CODES]
    OMNICLASS_WINDOW_CODE_ENUM = [c for c, _ in OMNICLASS_WINDOW_CODES]
    OMNICLASS_CODE_ENUM = OMNICLASS_DOOR_CODE_ENUM + OMNICLASS_WINDOW_CODE_ENUM + ["other", "unknown"]
    door_text = "\n".join([f"- {code}: {name}" for code, name in OMNICLASS_DOOR_CODES])
    window_text = "\n".join([f"- {code}: {name}" for code, name in OMNICLASS_WINDOW_CODES])
    omniclass_reference_text = f"You must classify each image using the OmniClass Construction Classification System.\n\nOmniClass Door Codes:\n{door_text}\n\nOmniClass Window Codes:\n{window_text}\n\nIf no match applies, use `other` or `unknown`."
    SYSTEM_PROMPT = "You are a building-materials salvage assessor..." # Your full system prompt
    BASE_USER_PROMPT = f"Analyze the following opening image(s)... \nOmniClass Reference (for classification):\n{omniclass_reference_text}\n..." # Your full user prompt
    schema = { "type": "object", "properties": { "...": {} } } # Your full schema
    return SYSTEM_PROMPT, BASE_USER_PROMPT, schema

# --- 2. CORE API & HELPER FUNCTIONS ---

def analyze_image(image_url: str, system_prompt: str, user_prompt: str, schema: Dict) -> Dict:
    """Analyzes a single image and returns the structured JSON data."""
    try:
        resp = client.chat.completions.create(
            model=MODEL_VISION,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ]},
            ],
            response_format={"type": "json_schema", "json_schema": {"name": "OpeningSalvageAssessment", "schema": schema, "strict": True}},
        )
        json_text = resp.choices[0].message.content
        data = json.loads(json_text)
        # The model returns a list with one item for a single image prompt
        return data.get("images", [{}])[0]
    except Exception as e:
        print(f"Error analyzing image {image_url}: {e}")
        return {} # Return an empty dict on error

def get_image_embeddings(image_urls: List[str], prompt_text: str) -> np.ndarray:
    """Gets multimodal embeddings for a list of images for diversity analysis."""
    # TODO: This is a placeholder. You would use a multimodal embedding model.
    # For simplicity, we'll generate random embeddings.
    # In a real scenario, you might use a model like CLIP or an API that provides this.
    print(f"Generating placeholder embeddings for {len(image_urls)} images...")
    return np.random.rand(len(image_urls), 512) # 512 is a typical embedding size

# --- 3. ACTIVE LEARNING HELPER FUNCTIONS ---

def calculate_uncertainty(predictions: List[Dict]) -> float:
    """Calculates entropy as the uncertainty score based on multiple predictions."""
    if not predictions:
        return 0.0
    
    # We'll use the primary OmniClass code for uncertainty calculation
    class_predictions = [p.get('omniclass', {}).get('primary', {}).get('code') for p in predictions]
    class_counts = Counter(class_predictions)
    
    total_predictions = len(class_predictions)
    entropy = 0.0
    for code in class_counts:
        probability = class_counts[code] / total_predictions
        if probability > 0:
            entropy -= probability * np.log2(probability)
            
    return entropy

def calculate_active_learning_score(image_url: str, predictions: List[Dict]) -> float:
    """
    Calculates the score for an image based on your formula.
    Currently only implements Uncertainty (U).
    """
    # TODO: Implement your full scoring function here when D, K, C, Q are defined.
    # Score(x) = w1*U + w2*D + w3*K - w4*C + w5*Q
    
    w1 = 1.0 # Example weight for uncertainty
    
    uncertainty = calculate_uncertainty(predictions) # U
    
    # Placeholder for other metrics
    D, K, C, Q = 0.0, 0.0, 0.0, 0.0
    
    score = w1 * uncertainty # + w2*D + w3*K - w4*C + w5*Q
    return score

def select_batch_for_labeling(unlabeled_pool: Dict[str, Any], B: int) -> List[str]:
    """Selects a diverse batch of images using scoring and k-means clustering."""
    if len(unlabeled_pool) < B:
        return list(unlabeled_pool.keys())

    # 1. Shortlist the top 3*B candidates based on score
    scores = {url: data['score'] for url, data in unlabeled_pool.items()}
    sorted_urls = sorted(scores, key=scores.get, reverse=True)
    shortlist_urls = sorted_urls[:3 * B]
    
    # 2. Get embeddings for the shortlist to ensure diversity
    shortlist_embeddings = get_image_embeddings(shortlist_urls, "Embedding for salvage assessment")
    
    # 3. K-means clustering to find B diverse clusters
    kmeans = KMeans(n_clusters=B, random_state=42, n_init='auto').fit(shortlist_embeddings)
    
    # 4. For each cluster, find the point closest to the centroid
    selected_urls = []
    for i in range(B):
        cluster_indices = np.where(kmeans.labels_ == i)[0]
        if len(cluster_indices) == 0:
            continue
        
        centroid = kmeans.cluster_centers_[i]
        distances = [np.linalg.norm(shortlist_embeddings[idx] - centroid) for idx in cluster_indices]
        closest_point_index_in_cluster = np.argmin(distances)
        original_index = cluster_indices[closest_point_index_in_cluster]
        selected_urls.append(shortlist_urls[original_index])
        
    return selected_urls

def human_in_the_loop(image_urls: List[str]) -> List[Dict]:
    """
    Simulates the manual labeling process.
    TODO: Replace this with your actual labeling interface/process.
    """
    print(f"\n--- PLEASE LABEL THE FOLLOWING {len(image_urls)} IMAGES ---")
    labeled_data = []
    for url in image_urls:
        print(f"Labeling: {url}")
        # In a real system, you'd show the image and a form to a user.
        # Here, we'll just create placeholder "correct" data.
        labeled_data.append({
            "image_url": url,
            "label": { # This is the "ground truth" data structure
                "opening_kind": "door",
                "omniclass_code": "23-17 11 15 19" # Example correct code
                # ... add all other ground truth fields ...
            }
        })
    print("--- LABELING COMPLETE ---")
    return labeled_data
    
def update_prompt_with_examples(base_prompt: str, new_examples: List[Dict]) -> str:
    """Adds new labeled data as few-shot examples to the prompt."""
    if not new_examples:
        return base_prompt
        
    example_text = "\n\n--- EXAMPLES OF CORRECTLY LABELED DATA ---\n"
    for example in new_examples:
        # This formatting depends heavily on how you want to present examples to the model.
        # A simple format is to show the image URL and the key ground truth fields.
        example_text += f"\nExample for image: {example['image_url']}\n"
        example_text += f"Correct OmniClass Code: {example['label']['omniclass_code']}\n"
        # You could add more fields from the label here
        
    return base_prompt + example_text

def evaluate_performance(validation_set: List[Dict], system_prompt: str, user_prompt: str, schema: Dict):
    """Evaluates the model on the validation set and returns performance metrics."""
    true_labels = []
    predicted_labels = []
    
    print(f"\nEvaluating performance on {len(validation_set)} validation images...")
    for item in validation_set:
        url = item['image_url']
        true_label_code = item['label']['omniclass_code']
        
        prediction = analyze_image(url, system_prompt, user_prompt, schema)
        predicted_code = prediction.get('omniclass', {}).get('primary', {}).get('code')
        
        if predicted_code:
            true_labels.append(true_label_code)
            predicted_labels.append(predicted_code)
            
    if not true_labels:
        return {"macro_f1": 0.0, "qwk": 0.0}

    # Calculate metrics
    macro_f1 = f1_score(true_labels, predicted_labels, average='macro', zero_division=0)
    qwk = cohen_kappa_score(true_labels, predicted_labels, weights='quadratic')
    
    return {"macro_f1": macro_f1, "qwk": qwk}


# --- 4. MAIN ACTIVE LEARNING LOOP ---
def main():
    """Runs the full Active Learning pipeline."""
    # Initialize prompts and schema
    system_prompt, base_user_prompt, schema = get_prompts_and_schema()
    current_user_prompt = base_user_prompt

    # 1. Initialize Datasets
    np.random.shuffle(ALL_IMAGE_URLS)
    
    # For the validation set, you need to create this file with your manual labels
    validation_urls = ALL_IMAGE_URLS[:VALIDATION_SET_SIZE]
    pool_urls = ALL_IMAGE_URLS[VALIDATION_SET_SIZE:]
    
    # TODO: Create a 'validation_set.json' file with your 50 labeled images
    # This file should be a list of dicts, like the output of human_in_the_loop()
    try:
        with open('validation_set.json', 'r') as f:
            validation_set = json.load(f)
        print(f"Loaded {len(validation_set)} labeled images for validation.")
    except FileNotFoundError:
        print("Error: 'validation_set.json' not found. Please create it.")
        print("Running dummy labeling for validation set as a placeholder...")
        validation_set = human_in_the_loop(validation_urls)
        with open('validation_set.json', 'w') as f:
            json.dump(validation_set, f, indent=2)

    unlabeled_pool = {url: {"predictions": [], "score": 0.0} for url in pool_urls}
    labeled_pool = [] # This will store newly labeled data
    
    last_f1, last_qwk = 0.0, 0.0

    # Main AL Cycle
    for cycle in range(MAX_CYCLES):
        print(f"\n{'='*20} ACTIVE LEARNING CYCLE {cycle + 1}/{MAX_CYCLES} {'='*20}")
        
        # 2. Predict & Score on the unlabeled pool
        print(f"Running inference (T={NUM_INFERENCE_RUNS}) on {len(unlabeled_pool)} images to calculate uncertainty...")
        for i, url in enumerate(unlabeled_pool.keys()):
            print(f"  Processing image {i+1}/{len(unlabeled_pool)}: {os.path.basename(urlparse(url).path)}")
            predictions = [analyze_image(url, system_prompt, current_user_prompt, schema) for _ in range(NUM_INFERENCE_RUNS)]
            unlabeled_pool[url]['predictions'] = [p for p in predictions if p] # Filter out errors
            unlabeled_pool[url]['score'] = calculate_active_learning_score(url, unlabeled_pool[url]['predictions'])

        # 3. Select batch for labeling
        print("Selecting diverse batch for labeling...")
        batch_to_label_urls = select_batch_for_labeling(unlabeled_pool, BATCH_SIZE)
        
        # 4. Human labeling step
        newly_labeled_data = human_in_the_loop(batch_to_label_urls)
        
        # 5. Update pools and prompt ("Retrain")
        labeled_pool.extend(newly_labeled_data)
        for url in batch_to_label_urls:
            del unlabeled_pool[url] # Move from unlabeled to labeled
        
        print("Updating prompt with new few-shot examples...")
        current_user_prompt = update_prompt_with_examples(base_user_prompt, labeled_pool)
        
        # 6. Evaluate performance
        metrics = evaluate_performance(validation_set, system_prompt, current_user_prompt, schema)
        f1_gain = metrics['macro_f1'] - last_f1
        qwk_gain = metrics['qwk'] - last_qwk
        
        print(f"\n--- Cycle {cycle + 1} Performance ---")
        print(f"Macro-F1: {metrics['macro_f1']:.4f} (Gain: {f1_gain:+.4f})")
        print(f"QWK: {metrics['qwk']:.4f} (Gain: {qwk_gain:+.4f})")
        
        # 7. Check stopping conditions
        if cycle > 0 and f1_gain < 0.005 and qwk_gain < 0.02:
            print("\nPerformance has plateaued. Stopping Active Learning loop.")
            break
        
        last_f1, last_qwk = metrics['macro_f1'], metrics['qwk']
        
        if not unlabeled_pool:
            print("\nUnlabeled pool is empty. Stopping Active Learning loop.")
            break

if __name__ == "__main__":
    main()