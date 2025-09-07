from openai import OpenAI
from typing import List, Dict, Any
import json
import os
from urllib.parse import urlparse
import os as _os

MODEL = "gpt-5-mini"  # ensure this deployment supports vision; otherwise use "gpt-4o-mini"
PROJECT = "Salvage Assessment for Openings (Doors + Windows)"

IMAGE_URLS = [

"https://zhengluresearch.blob.core.windows.net/trainingdatasets/123240-T.jpg",
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20240827_211643001_iOS.png",
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20221013_19_21_36_038_000_2s9Ef9rig0clHSdLO5EwsM2bFO13_F_3264_2448.jpg",
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20221016_15_45_35_128_000_0xAuTsvwUKcqyaWS0XuKtc9sQN52_F_3264_2448.jpg",
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_192325792_iOS.png",
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_191729470_iOS.png",
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20221016_19_39_43_095_000_3DNHiWlbW3TNoTt7y1JTlkaLIOE2_T_4160_3120.jpg",
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_192240417_iOS.png",
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20221017_18_51_05_755_000_1CGxNnZpkvShdCa5ZDTe8b8nVjQ2_F_4320_5760.jpg",
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_191521739_iOS.png",
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_191951950_iOS.png",
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_192218922_iOS.png",
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_192259761_iOS.png",
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_192502981_iOS.png",

]

# --- OmniClass tables (unchanged) ---
OMNICLASS_DOOR_CODES = [

    ("23-17 11 00", "Doors"),
    ("23-17 11 13", "Metal Doors"),
    ("23-17 11 13 11", "Hollow Metal Doors"),
    ("23-17 11 13 15", "Steel Doors"),
    ("23-17 11 13 19", "Sliding Metal Doors"),
    ("23-17 11 13 21", "Folding Metal Doors"),
    ("23-17 11 13 25", "Overhead Metal Doors"),
    ("23-17 11 15", "Wood Doors"),
    ("23-17 11 15 13", "Flush Wood Doors"),
    ("23-17 11 15 19", "Stile and Rail Wood Doors"),
    ("23-17 11 15 25", "Sliding Wood Doors"),
    ("23-17 11 15 27", "Folding Wood Doors"),
    ("23-17 11 17", "Plastic Doors"),
    ("23-17 11 19", "Composite Doors"),
    ("23-17 11 19 11", "Fiberglass Composite Doors"),
    ("23-17 11 21", "Glazed Doors"),
    ("23-17 11 23", "All Glass Doors"),
    ("23-17 11 23 11", "Swinging All Glass Doors"),
    ("23-17 11 23 13", "Sliding All Glass Doors"),
    ("23-17 11 23 17", "Revolving All Glass Doors"),
    ("23-17 11 31", "Fire Doors"),
    ("23-17 11 37", "Controlled Environment Doors"),
    ("23-17 11 37 11", "Cold Storage Doors"),
    ("23-17 11 45", "Traffic Doors"),
    ("23-17 11 47", "Pressure Resistant Doors"),
    ("23-17 11 49", "Security Rated Door"),
    ("23-17 11 49 11", "Blast Resistant Doors"),
    ("23-17 11 49 13", "Forced Entry Door"),
]

OMNICLASS_WINDOW_CODES = [
    ("23-17 13 00", "Windows"),
    ("23-17 13 13", "Metal Windows"),
    ("23-17 13 13 11", "Metal Fixed Windows"),
    ("23-17 13 13 13", "Metal Horizontal Sliding Windows"),
    ("23-17 13 13 15", "Metal Single Hung Windows"),
    ("23-17 13 13 17", "Metal Double Hung Windows"),
    ("23-17 13 13 21", "Metal Awning Windows"),
    ("23-17 13 13 23", "Metal Casement Windows"),
    ("23-17 13 13 25", "Metal Hopper Windows"),
    ("23-17 13 15", "Wood Windows"),
    ("23-17 13 15 11", "Wood Fixed Windows"),
    ("23-17 13 15 13", "Wood Horizontal Sliding Windows"),
    ("23-17 13 15 17", "Wood Double Hung Windows"),
    ("23-17 13 17", "Plastic Windows"),
    ("23-17 13 19", "Composite Windows"),
    ("23-17 13 21", "Projecting Windows"),
    ("23-17 13 21 11", "Bay Windows"),
    ("23-17 13 21 13", "Bow Windows"),
    ("23-17 13 23", "Roof Windows"),
    ("23-17 13 25", "Masonry Windows"),
    ("23-17 13 25 11", "Glass Masonry Unit Windows"),
    ("23-17 13 27", "Special Purpose Windows"),
    ("23-17 13 27 11", "Fire Rated Windows"),
    ("23-17 13 29", "Security Windows"),
    ("23-17 13 29 11", "Ballistic Resistant Windows"),
    ("23-17 13 29 13", "Blast Resistant Windows"),
    ("23-17 13 29 15", "Impact Resistant Windows"),
]

OMNICLASS_DOOR_CODE_ENUM = [c for c, _ in OMNICLASS_DOOR_CODES]
OMNICLASS_WINDOW_CODE_ENUM = [c for c, _ in OMNICLASS_WINDOW_CODES]
OMNICLASS_CODE_ENUM = OMNICLASS_DOOR_CODE_ENUM + OMNICLASS_WINDOW_CODE_ENUM + ["other", "unknown"]
OMNICLASS_TITLE_BY_CODE = {c: n for c, n in (OMNICLASS_DOOR_CODES + OMNICLASS_WINDOW_CODES)}

# ---- Vision-only salvage weighting (Python computes totals; model supplies 0–5) ----
VISION_SALVAGE_WEIGHTS = {
    "S1_condition": 0.435687279,
    "S2_completeness": 0.209435721,
    "S3_refurb_effort": 0.088963696,
    "S4_surface_contamination": 0.265913304,
}

SYSTEM_PROMPT = (
    "You are a building-materials salvage assessor with expertise in doors and windows, "
    "construction taxonomy, and OmniClass classification (use Table 23 – Products). "
    "Be precise, avoid guessing, and quantify uncertainty."
)

USER_PROMPT = f"""
Analyze the following opening image(s) (doors and/or windows) for salvage assessment.

**Important:**  
- Assess each image in isolation from every other image.  
- Do not let the presence, absence, or classification of any other image affect your judgment.

Context
- Project: {PROJECT}

Instructions
0) Identify opening_kind as one of: door | window | unknown.
1) Identify opening type (e.g., for doors: single hinged, double, sliding, flush, panel, glazed, fire-rated, hollow metal, solid wood, etc.; for windows: fixed, sliding, single/double hung, awning, casement, hopper, bay/bow, etc.) and status/condition.
2) Classify by OmniClass (Table 23 – Products). Return both code (if known) and name. If uncertain, return top-3 candidates with probabilities.
3) Extract materials (e.g., wood species unknown/known, metal type, glass type, core type, finish, hardware). Give a materials_recognition_value (0–100%) for each detected material.
4) Estimate materials_salvage_value per opening by using a percentage (0–100%) and a materials_salvage_value_confidence (0–100%). State the basis used: resale / reuse / scrap / mixed.
5) Provide a grouping_confidence_level (0–100%) for the grouping.
6) Provide a concise explanation of how you inferred type, materials, and value (visible cues, damage, hardware presence, finish, dimensions if inferable).
7) Provide a short status_description (1–3 sentences) for a field report.
8) If key details are not visible, return "unknown" and explain what photo evidence would be needed.
9) For each image, set image_url to the full URL provided, and set image_id to the filename only (e.g., 20250618_191521739_iOS.png).

NEW: Vision-only Salvage Rating — provide 0–5 scores for these four factors in 'vision_salvage':
- S1_condition: Physical condition (warp/rot/rust, cracks, framing/glazing integrity).
  Anchors → 0: severe rot/warp/corrosion or cracked glass/frame; 3: cosmetic wear; 5: sound, square/plumb.
- S2_completeness: Parts present (hardware, glazing, beads).
  Anchors → 0: missing core hardware or panes; 3: some secondary parts missing; 5: all core+secondary present.
- S3_refurb_effort: Visible effort to get to merchantable condition.
  Anchors → 0: major rebuild/reglaze; 3: moderate repair; 5: clean/tune only.
- S4_surface_contamination: Visible dirt/grease/mold, heavy flaking/chalking paint, residues.
  Anchors → 0: heavy/ widespread; 3: localized/cleanable; 5: clean & sound finish.

Also include (required):
- evidence_photos: array of image filenames (e.g., ["20250618_191521739_iOS.png"]) that justify each score.
- notes: 1–2 sentences explaining the scoring rationale (visible cues).

Vision gates (required booleans):
- suspected_regulated_hazard: true|false (visual proxy only; e.g., flaking old paint or suspect sealants).
- safety_critical_issue_present: true|false (e.g., shattered glazing in a hazardous location, missing latch on a rated door).

Constraints
- Percent values are integers 0–100.
- Do not invent dimensions, ratings, or codes not supported by the image.
- If an image is unusable (blurry/occluded), return unknown fields with an explanation.

Output
Return JSON only matching the schema provided by the tool.
"""

# ---- JSON SCHEMA (strict=True compatible: every object defines full 'required') ----
schema = {
    "type": "object",
    "additionalProperties": False,
    "required": ["project", "images"],
    "properties": {
        "project": {"type": "string"},
        "images": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "image_id", "image_url", "opening_kind", "omniclass", "opening",
                    "materials", "salvage", "grouping_confidence_level", "explanation",
                    "vision_salvage", "vision_gates"
                ],
                "properties": {
                    "image_id": {"type": "string", "pattern": r"^[^/\\]+$"},
                    "image_url": {"type": "string", "pattern": r"^https?://.+"},
                    "opening_kind": {"type": "string", "enum": ["door", "window", "unknown"]},
                    "omniclass": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["primary", "candidates"],
                        "properties": {
                            "primary": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["code", "name"],
                                "properties": {
                                    "code": {"type": "string", "enum": OMNICLASS_CODE_ENUM},
                                    "name": {"type": "string"}
                                }
                            },
                            "candidates": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": ["code", "name", "probability"],
                                    "properties": {
                                        "code": {"type": "string", "enum": OMNICLASS_CODE_ENUM},
                                        "name": {"type": "string"},
                                        "probability": {"type": "number", "minimum": 0.0, "maximum": 1.0}
                                    }
                                }
                            }
                        }
                    },
                    "opening": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["type", "status", "status_description"],
                        "properties": {
                            "type": {"type": "string"},
                            "status": {
                                "type": "string",
                                "enum": [
                                    "intact","minor_wear","moderate_damage",
                                    "severe_damage","missing_hardware","unknown"
                                ]
                            },
                            "status_description": {"type": "string"}
                        }
                    },
                    "materials": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["name", "materials_recognition_value"],
                            "properties": {
                                "name": {"type": "string"},
                                "materials_recognition_value": {
                                    "type": "integer", "minimum": 0, "maximum": 100
                                }
                            }
                        }
                    },
                    "salvage": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["basis", "materials_salvage_value", "materials_salvage_value_confidence"],
                        "properties": {
                            "basis": {"type": "string", "enum": ["resale","reuse","scrap","mixed"]},
                            "materials_salvage_value": {"type": "number"},
                            "materials_salvage_value_confidence": {
                                "type": "integer", "minimum": 0, "maximum": 100
                            }
                        }
                    },
                    "vision_salvage": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "S1_condition",
                            "S2_completeness",
                            "S3_refurb_effort",
                            "S4_surface_contamination",
                            "evidence_photos",
                            "notes"
                        ],
                        "properties": {
                            "S1_condition": {"type": "integer", "minimum": 0, "maximum": 5},
                            "S2_completeness": {"type": "integer", "minimum": 0, "maximum": 5},
                            "S3_refurb_effort": {"type": "integer", "minimum": 0, "maximum": 5},
                            "S4_surface_contamination": {"type": "integer", "minimum": 0, "maximum": 5},
                            "evidence_photos": {
                                "type": "array",
                                "items": {"type": "string"}
                            },
                            "notes": {"type": "string"}
                        }
                    },
                    "vision_gates": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["suspected_regulated_hazard", "safety_critical_issue_present"],
                        "properties": {
                            "suspected_regulated_hazard": {"type": "boolean"},
                            "safety_critical_issue_present": {"type": "boolean"}
                        }
                    },
                    "grouping_confidence_level": {"type": "integer", "minimum": 0, "maximum": 100},
                    "explanation": {"type": "string"}
                }
            }
        }
    }
}

def build_image_url_list_text(urls: List[str]) -> str:
    return "Image URLs (echo into 'image_url'):\n" + "\n".join(f"- {u}" for u in urls)

def compute_salvage_score(vision_salvage: Dict[str, Any]) -> float:
    """Compute 0–100 score from 0–5 inputs and weights."""
    total = 0.0
    for key, w in VISION_SALVAGE_WEIGHTS.items():
        s = max(0, min(5, int(vision_salvage.get(key, 0))))
        total += (s / 5.0) * 100.0 * w
    return round(total, 1)

def map_recommendation(s_total: float) -> str:
    if s_total >= 85:
        return "A"
    if s_total >= 70:
        return "B"
    if s_total >= 50:
        return "C"
    if s_total >= 30:
        return "D"
    return "E"

client = OpenAI(api_key="xyz")

# resp = client.chat.completions.create(
#     model=MODEL,
#     messages=[
#         {"role": "system", "content": SYSTEM_PROMPT},
#         {
#             "role": "user",
#             "content": [
#                 {"type": "text", "text": USER_PROMPT},
#                 {"type": "text", "text": build_image_url_list_text(IMAGE_URLS)},
#                 *[{"type": "image_url", "image_url": {"url": u}} for u in IMAGE_URLS],
#             ],
#         },
#     ],
#     response_format={
#         "type": "json_schema",
#         "json_schema": {"name": "OpeningSalvageAssessment", "schema": schema, "strict": True},
#     },
# )

# json_text = resp.choices[0].message.content

# # ---- Parse and post-process ----
# data = json.loads(json_text)

# # Ensure image_id is filename only and compute salvage rating
# for item in data.get("images", []):
#     url = item.get("image_url")
#     if url:
#         filename = _os.path.basename(urlparse(url).path)
#         item["image_id"] = filename  # force filename
#         if item["image_url"] not in set(IMAGE_URLS):
#             print("Warning: unexpected image_url:", item["image_url"])

#     # Compute S_total and recommendation from model-provided 0–5 scores
#     vs = item.get("vision_salvage", {}) or {}
#     s_total = compute_salvage_score(vs)
#     rec = map_recommendation(s_total)

#     # Apply caps from required gates (cap A/B to C if gates are triggered)
#     gates = item.get("vision_gates", {}) or {}
#     if rec in ("A", "B") and (gates.get("suspected_regulated_hazard") or gates.get("safety_critical_issue_present")):
#         rec = "C"
#         capped = True
#     else:
#         capped = False

#     # Attach computed fields (not part of model schema)
#     item["vision_salvage_result"] = {
#         "S_total_0to100": s_total,
#         "recommendation": rec,
#         "capped_by_gates": capped
#     }

# # ---- Print exactly once (no duplicate) ----
# print(json.dumps(data, indent=2))

def chunk_list(lst, n):
    """Split list into chunks of size n"""
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

# def analyze_image(image_url: str):
#     resp = client.chat.completions.create(
#         model=MODEL,
#         messages=[
#             {"role": "system", "content": SYSTEM_PROMPT},
#             {
#                 "role": "user",
#                 "content": [
#                     {"type": "text", "text": USER_PROMPT},
#                     {"type": "image_url", "image_url": {"url": image_url}},
#                 ],
#             },
#         ],
#         response_format={
#             "type": "json_schema",
#             "json_schema": {"name": "OpeningSalvageAssessment", "schema": schema, "strict": True},
#         },
#     )

#     json_text = resp.choices[0].message.content
#     data = json.loads(json_text)

def analyze_images(image_urls: List[str]):
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": USER_PROMPT},
                    *[{"type": "image_url", "image_url": {"url": u}} for u in image_urls],
                ],
            },
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "OpeningSalvageAssessment", "schema": schema, "strict": True},
        },
    )

    json_text = resp.choices[0].message.content
    data = json.loads(json_text)

    # # Force image_id = filename
    # filename = os.path.basename(urlparse(image_url).path)
    # for item in data.get("images", []):
    #     item["image_id"] = filename
    # return data

     # Force image_id = filename
    # for item in data.get("images", []):
    #     url = item.get("image_url")
    #     if url:
    #         filename = os.path.basename(urlparse(url).path)
    #         item["image_id"] = filename
    #         item["image_url"] = url
    # return data

    fixed_images = []
    for url, item in zip(image_urls, data.get("images", [])):
        filename = os.path.basename(urlparse(url).path)
        item["image_id"] = filename      # enforce correct id
        item["image_url"] = url          # enforce correct url
        fixed_images.append(item)

    return {"images": fixed_images}

# # ---- Run for each image and aggregate ----
# all_results = {"project": PROJECT, "images": []}

# for url in IMAGE_URLS:
#     result = analyze_image(url)
#     all_results["images"].extend(result.get("images", []))

# # ---- Post-processing salvage scoring ----
# for item in all_results["images"]:
#     vs = item.get("vision_salvage", {}) or {}
#     s_total = compute_salvage_score(vs)
#     rec = map_recommendation(s_total)

#     gates = item.get("vision_gates", {}) or {}
#     if rec in ("A", "B") and (gates.get("suspected_regulated_hazard") or gates.get("safety_critical_issue_present")):
#         rec = "C"
#         capped = True
#     else:
#         capped = False

#     item["vision_salvage_result"] = {
#         "S_total_0to100": s_total,
#         "recommendation": rec,
#         "capped_by_gates": capped
#     }

# # ---- Final print ----
# print(json.dumps(all_results, indent=2))


# ---- Run in batches of 5 ----
all_results = {"project": PROJECT, "images": []}

for batch in chunk_list(IMAGE_URLS, 5):
    result = analyze_images(batch)
    all_results["images"].extend(result.get("images", []))

# ---- Post-processing salvage scoring ----
for item in all_results["images"]:
    vs = item.get("vision_salvage", {}) or {}
    s_total = compute_salvage_score(vs)
    rec = map_recommendation(s_total)

    gates = item.get("vision_gates", {}) or {}
    if rec in ("A", "B") and (gates.get("suspected_regulated_hazard") or gates.get("safety_critical_issue_present")):
        rec = "C"
        capped = True
    else:
        capped = False

    item["vision_salvage_result"] = {
        "S_total_0to100": s_total,
        "recommendation": rec,
        "capped_by_gates": capped
    }

# ---- Final print ----
print(json.dumps(all_results, indent=2))