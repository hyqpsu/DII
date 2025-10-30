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
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20221013_19_21_36_038_000_2s9Ef9rig0clHSdLO5EwsM2bFO13_F_3264_2448.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20221016_15_45_35_128_000_0xAuTsvwUKcqyaWS0XuKtc9sQN52_F_3264_2448.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20221016_19_39_43_095_000_3DNHiWlbW3TNoTt7y1JTlkaLIOE2_T_4160_3120.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20221017_18_51_05_755_000_1CGxNnZpkvShdCa5ZDTe8b8nVjQ2_F_4320_5760.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_191521739_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_191729470_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_191951950_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_192218922_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_192240417_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_192259761_iOS.png", 

"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_192308888_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_192325792_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_192502981_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_193128368_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250618_193149786_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250619_193851873_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250619_193912221_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250619_194036261_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250619_194345563_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250619_195000368_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250619_195401661_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250619_201547230_iOS.png", 

"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250619_201606175_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20250619_201649827_iOS.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/How-To-Build-A-Bench-From-An-Old-Door.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/IMG-20240509-WA0122.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/IMG_4386.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/Metal%20door.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/PXL_20240924_1622253411.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/Smoky-bronze-patinated-entrance-door.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/aged-wooden-windows-free-photo.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/daa9723d2811c1b03d235d5f190ef5b5.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/door0000002.png", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/image_1661521765956_2_right.jpeg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/image_1661522681013_1_left.jpeg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/image_1661525621187_1_left.jpeg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/image_1661529696132_2_right.jpeg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/image_1661530077113_2_right.jpeg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/image_1661530224307_1_left.jpeg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/image_1661530429517_2_right.jpeg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/istockphoto-486672993-612x612.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/photo-1509573563917-a778dc0a5477.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/steel-fire-doors.jpeg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/stone-wall-1932117_640.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/window-3689218_1280.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/window-4768819_960_720.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/window-7924525_640.jpg", 
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/wood-louvre-door.jpg" ,
"https://zhengluresearch.blob.core.windows.net/trainingdatasets/20240827_211643001_iOS.png" 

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

# --- OmniClass reference text builder ---
def build_omniclass_reference_text():
    door_text = "\n".join([f"- {code}: {name}" for code, name in OMNICLASS_DOOR_CODES])
    window_text = "\n".join([f"- {code}: {name}" for code, name in OMNICLASS_WINDOW_CODES])
    return (
        "You must classify each image using the OmniClass Construction Classification System.\n\n"
        "OmniClass Door Codes:\n"
        f"{door_text}\n\n"
        "OmniClass Window Codes:\n"
        f"{window_text}\n\n"
        "If no match applies, use `other` or `unknown`."
    )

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

Material Identification Guidance:
For doors, identify and report:
- Leaf material – e.g., hollow-metal steel, solid wood, aluminum/glass door, composite.
- Frame/Jamb material – e.g., steel (HM), aluminum, wood.
- Hardware – hinges – e.g., butt/continuous; visible material (steel, stainless).
- Hardware – latching – e.g., lockset/lever/panic device/exit bar; strike/keeper.
- Coating/Finish – e.g., paint/enamel, powder coat, stain (if wood).

For windows, identify and report:
- Sash material – e.g., wood, aluminum, vinyl, composite (or “none” for fixed glass).
- Frame material – e.g., wood, aluminum, vinyl, steel.
- Glazing – e.g., IGU (double-pane), monolithic, laminated, wired/tempered (if evident).
- Seals/Beads – e.g., glazing gaskets, putty, snap-in beads.
- Coating/Finish – e.g., paint/stain/anodized/powder coat.

Instructions
0) Identify opening_kind as one of: door | window | unknown.
1) Identify opening type (e.g., for doors: single hinged, double, sliding, flush, panel, glazed, fire-rated, hollow metal, solid wood, etc.; for windows: fixed, sliding, single/double hung, awning, casement, hopper, bay/bow, etc.) and status/condition.
For each image, also output opening.status_confidence, an integer from 0 to 100 representing your certainty in the status label (based only on visible cues in the image). Always output status_confidence, even for "unknown": if evidence is insufficient, give status_confidence ≤ 40.
2) Classify by OmniClass (Table 23 - Products). Return both code (if known) and name. If uncertain, return top-3 candidates with probabilities.
3) For each image, output a "materials_sections" object. 
   - For doors: The object must contain the following keys: 
     "Leaf material", "Frame/Jamb material", "Hardware--hinges", "Hardware--latching", "Coating/Finish".
   - For windows: The object must contain: 
     "Sash material", "Frame material", "Glazing", "Coating/Finish".
   - Each value in "materials_sections" must be an object with:
     "name" (the identified material or description, string),
     "materials_recognition_value" (integer, 0-100, model's confidence in that assignment).



Example:
{{
  "Leaf material": {{
    "name": "painted steel (hollow metal)",
    "materials_recognition_value": 90
  }},
  "Frame/Jamb material": {{
    "name": "hollow metal frame",
    "materials_recognition_value": 85
  }},
  "Hardware--hinges": {{
    "name": "three steel butt hinges/leaf",
    "materials_recognition_value": 70
  }},
  "Hardware--latching": {{
    "name": "lever mortise lock, flush bolts",
    "materials_recognition_value": 80
  }},
  "Coating/Finish": {{
    "name": "dark gray paint enamel",
    "materials_recognition_value": 90
  }}
}}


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

 --- Structured reasoning block starts here ---
Structured reasoning and output format (required)
- Provide a concise, numbered, 3-step reasoning **inside the required 'explanation'** string field exactly as below:
  Step 1: Visual description (1–2 short sentences — materials/hardware/visible cues).
  Step 2: Candidate matching — list the **top 4** OmniClass codes and for each provide a **1-sentence rationale** (why this code may apply). Use the same code ordering as you will put into omniclass.candidates.
  Step 3: Final ranked list — repeat the top 4 codes with **probabilities** between 0.00 and 1.00 (descending order). These same codes must appear in omniclass.candidates with matching probabilities; omniclass.primary must equal the top ranked code.

- Keep each rationale to one short sentence (this prevents long chain-of-thought while still giving useful justification).
- If you are uncertain about a code, still include it in top-4 but give a lower probability and a short reason.

Example (exact format to follow inside "explanation" string):
Step 1: Visible cues — single metal leaf, welded butt hinges, painted steel finish; glazing absent.
Step 2: Candidates —
  1) 23-17 11 13 — Metal Doors: visible sheet-metal face and welded hinge pockets.
  2) 23-17 11 31 — Fire Doors: edge seams and three hinges suggest rating (uncertain).
  3) 23-17 11 21 — Glazed Doors: glazing not seen but glass slot could be present (lower confidence).
  4) 23-17 11 00 — Doors: generic fallback if others fail.
Step 3: Ranked with probabilities — 23-17 11 13: 0.65; 23-17 11 31: 0.18; 23-17 11 21: 0.10; 23-17 11 00: 0.07

IMPORTANT:
- Populate `omniclass.candidates` as an array of 4 objects in the SAME order shown in Step 3, each object with fields `code`, `name`, and `probability` (0.00–1.00).  
- Set `omniclass.primary` to the top code (first in ranked list).
- Do NOT add extra JSON fields beyond the schema; place the structured reasoning text inside `explanation`.
- Use the OmniClass reference below for exact code/title matching.

WINDOW STATUS RULES (use for opening_kind = "window")

Goal
- Set opening.status to one of:
  ["intact","minor_wear","moderate_damage","severe_damage","unknown"].
- Judge only what is visible. If evidence is insufficient, return "unknown" and list needed views.

What to inspect (at minimum)
- Glazing (cracks, breaks, fogging), glazing beads/putty corners
- Sash rails/stiles, joints, sill and sill ends
- Frame squareness/reveals; track/hinge arms/rollers (for operables)
- Lock/latch/keeper or crank operator seating

Status definitions & visual triggers

1) intact
- Sash and frame square/plumb; even reveals
- Glass intact and clear; beads/putty continuous
- No cracks/splits in rails/stiles; hardware seated and operable

2) minor_wear
- Cosmetic defects only:
  • small paint chips/flakes on beads (≈≤5% area), hairline putty cracks
  • light oxidation on metal; minor water staining without softness
  • tiny dents/marks without deformation; hardware aged but seated

3) moderate_damage
- Localized issues needing repair/part replacement:
  • IGU seal failure/fogging; intact but loose bead segments
  • small cracks/splits in non-critical wood areas; limited decay (≈≤10%)
  • bent track/arm that still appears repairable; slight racking/bind
  • minor missing hardware piece if window still retains sash safely

4) severe_damage  (any one of these = severe)
  • broken or missing glass; shattered or cracked panes
  • significant warping/twist/out-of-square (sash won’t seat)
  • extensive rot/softness in sash/frame; joint separation
  • hinge/arm/track failure causing loss of safe retention
  • large splits/fractures in rails/stiles; section loss
  • fire/water damage causing delamination/structural failure
  • key retainers/locks/arms are missing such that the window cannot be safely retained or secured.

5) unknown
- Use when necessary views are missing/blurred/occluded.
- Always list the missing evidence needed (e.g., “sill ends, bead corners, lock/keeper close-up, full frame to check squareness”).

Decision flow
- Severe trigger visible? → severe_damage
- Else moderate trigger visible? → moderate_damage
- Else cosmetic-only? → minor_wear
- Else clearly clean/true/square? → intact
- Else (insufficient view) → unknown

Return in status_description
- Cite the specific visible cues (e.g., “IGU fogging in lower sash; slight rack at right jamb; bead missing 100 mm at top rail”).
- If unknown, specify the exact missing angles.



DOOR STATUS RULES (use for opening_kind = "door")

Goal
- Set opening.status to one of:
  ["intact","minor_wear","moderate_damage","severe_damage","unknown"].
- Base your decision ONLY on what is visible in the photo(s). If evidence is insufficient or occluded, return "unknown" and list the exact view(s) needed.

What to inspect (at minimum)
- Leaf faces/edges (latch edge, hinge edge, bottom hem)
- Hinge plates/screws, strike/keeper, closer/arm, threshold
- Frame/jamb reveals (is the leaf square/plumb to frame?)
- Any lites/glazing in the door leaf (cracks/fogging)

Status definitions & visual triggers

1) intact
- No deformation; reveals even; leaf appears square/plumb to frame
- No cracks/holes or edge crush; finish shows only light rubs
- Hardware present and seated; beads/gaskets continuous
→ Use when all cues are consistent with ready-to-reuse after cleaning

2) minor_wear
- Cosmetic-only defects that need cleaning/touch-up:
  • small paint chips/scuffs (≈≤5% area), hairline sealant cracks
  • light oxidation film (no pitting/scale), tiny dings without distortion
- Hinges/lock work appears intact; leaf edges straight
→ Needs cleaning/paint only; no part replacement implied

3) moderate_damage
- Localized defects likely needing repair/repaint/part swap:
  • localized dents/creases or edge bruising with minor distortion
  • rub/bind at one side (slight out-of-square), small frame racking
  • corrosion pitting or flaking in limited areas; early rust scale
  • localized wood decay at rail/edge (≈≤10% of visible area)
  • IGU/lite fogging (intact glass), small missing bead segments
→ Serviceable after localized repair; not structurally failed

4) severe_damage  (any one of these = severe)
  • through-holes, fractures, or section loss in leaf/frame
  • broken/missing glass in any lite
  • clear warp/twist/out-of-square (won’t align/close)
  • hinge/lock tear-out (fasteners ripped, plate bent away)
  • heavy corrosion scale with thinning; extensive rot/softness
  • fire/water damage causing delamination/swelling/structural failure
  • if essential components (e.g., multiple hinges or the lock/latch) are absent such that the door cannot hang or latch

5) unknown
- Use when key inspection areas are not visible/are blurry/occluded.
- Also use when conflicting cues prevent a safe call.
- Always list the missing evidence needed (e.g., “close-ups of hinge leaves, latch edge, bottom hem/threshold, and any lite corners”).

Decision flow
- Severe trigger visible? → severe_damage
- Else moderate trigger visible? → moderate_damage
- Else cosmetic-only? → minor_wear
- Else clearly clean/true/square? → intact
- Else (insufficient view) → unknown

Return in status_description
- Name the specific visual evidence that led to the label (e.g., “crease along latch edge ~300 mm; hinge screws pulled; daylight at top latch corner”).
- If unknown, list the exact missing photo angles needed.


OmniClass Reference (for classification):
{build_omniclass_reference_text()}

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
                    "materials_sections", "salvage", "grouping_confidence_level", "explanation",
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
                        "required": ["type", "status","status_confidence", "status_description"],
                        "properties": {
                            "type": {"type": "string"},
                            "status": {
                                "type": "string",
                                "enum": [
                                    "intact","minor_wear","moderate_damage",
                                    "severe_damage","missing_hardware","unknown"
                                ]
                            },
                            "status_confidence":{"type": "integer", "minimum": 0, "maximum": 100},
                            "status_description": {"type": "string"}
                        }
                    },
                    "materials_sections": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                                "Leaf material", 
                                "Frame/Jamb material", 
                                "Hardware--hinges", 
                                "Hardware--latching", 
                                "Coating/Finish",
                                "Sash material", 
                                "Frame material", 
                                "Glazing"
                            ],                        
                        "properties": {
                            "Leaf material": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["name", "materials_recognition_value"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "materials_recognition_value": {"type": "integer", "minimum": 0, "maximum": 100}
                                }
                            },
                            "Frame/Jamb material": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["name", "materials_recognition_value"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "materials_recognition_value": {"type": "integer", "minimum": 0, "maximum": 100}
                                }
                            },
                            "Hardware--hinges": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["name", "materials_recognition_value"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "materials_recognition_value": {"type": "integer", "minimum": 0, "maximum": 100}
                                }
                            },
                            "Hardware--latching": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["name", "materials_recognition_value"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "materials_recognition_value": {"type": "integer", "minimum": 0, "maximum": 100}
                                }
                            },
                            "Coating/Finish": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["name", "materials_recognition_value"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "materials_recognition_value": {"type": "integer", "minimum": 0, "maximum": 100}
                                }
                            },
                            # For windows:
                            "Sash material": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["name", "materials_recognition_value"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "materials_recognition_value": {"type": "integer", "minimum": 0, "maximum": 100}
                                }
                            },
                            "Frame material": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["name", "materials_recognition_value"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "materials_recognition_value": {"type": "integer", "minimum": 0, "maximum": 100}
                                }
                            },
                            "Glazing": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["name", "materials_recognition_value"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "materials_recognition_value": {"type": "integer", "minimum": 0, "maximum": 100}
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

client = OpenAI(api_key="env")


def chunk_list(lst, n):
    """Split list into chunks of size n"""
    for i in range(0, len(lst), n):
        yield lst[i:i+n]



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

    

    fixed_images = []
    for url, item in zip(image_urls, data.get("images", [])):
        filename = os.path.basename(urlparse(url).path)
        item["image_id"] = filename      # enforce correct id
        item["image_url"] = url          # enforce correct url
        fixed_images.append(item)

    return {"images": fixed_images}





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