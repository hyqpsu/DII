import json, re, numpy as np, pandas as pd
from collections import defaultdict, Counter
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, cohen_kappa_score
from scipy.stats import pearsonr
import matplotlib.pyplot as plt

# ---- Load
gold = json.load(open("gold_stub_salvage.json"))["images"]
filename = "output.txt"
with open(filename, "r", encoding="utf-16") as f:
    json_str = f.read()

pred = json.loads(json_str)["images"]


# Index by image_id
g_by_id = {r["image_id"]: r for r in gold}
p_by_id = {r["image_id"]: r for r in pred}
ids = sorted(set(g_by_id) & set(p_by_id))

# ---- Helpers (unchanged)
def norm_str(x):
    return re.sub(r"\s+", " ", str(x or "").strip().lower())

def norm_opening_kind(x):
    x = norm_str(x)
    if x in {"door","window"}: return x
    return "unknown"

STATUS_ORDER = ["intact","minor_wear","moderate_damage","severe_damage","unknown"]
status_to_idx = {s:i for i,s in enumerate(STATUS_ORDER)}

def norm_status(x):
    x = norm_str(x)
    fixes = {"moderate_damag":"moderate_damage"}  # add any typos here
    x = fixes.get(x, x)
    return x if x in status_to_idx else "unknown"

def tokens_for_omniclass(code):
    code = norm_str(code).replace("\u00a0"," ")
    code = re.sub(r"[^0-9\- ]","", code)
    return [t for t in code.split(" ") if t]

def hierarchical_hits(g_code, p_code, k):
    gt = tokens_for_omniclass(g_code)[:k]
    pr = tokens_for_omniclass(p_code)[:k]
    return int(gt==pr) if gt and pr else 0

# If you use AHP weights, set them here
W = {"S1_condition":0.435687279,"S2_completeness":0.209435721,"S3_refurb_effort":0.088963696,"S4_surface_contamination":0.265913304}
def to_int(s):
    try: return int(s)
    except: return None

def composite_S(d):
    s = 0.0; wsum = 0.0
    for k,w in W.items():
        v = to_int(d.get(k))
        if v is not None:
            s += w * (v/5.0)
            wsum += w
    return 100.0*(s/wsum) if wsum>0 else None

# ---- Build paired arrays
ok_gold, ok_pred = [], []
oc_gold, oc_pred = [], []
st_gold, st_pred = [], []
rec_gold, rec_pred = [], []
S1g,S1p,S2g,S2p,S3g,S3p,S4g,S4p,Scg,Scp = [],[],[],[],[],[],[],[],[],[]
H1,H2,H3,H4 = [],[],[],[]

# NEW: Lists for confidence and correctness per image
confidences = []
correctness_H = {1: [], 2: [], 3: [], 4: []}

for i in ids:
    g, p = g_by_id[i], p_by_id[i]

    # opening_kind
    ok_gold.append(norm_opening_kind(g.get("opening_kind")))
    ok_pred.append(norm_opening_kind(p.get("opening_kind")))

    # OmniClass primary code
    gcode = (((g.get("omniclass") or {}).get("primary") or {}).get("code") or "")
    pcode = (((p.get("omniclass") or {}).get("primary") or {}).get("code") or "")
    oc_gold.append(norm_str(gcode))
    oc_pred.append(norm_str(pcode))
    H1.append(hierarchical_hits(gcode, pcode, 1))
    H2.append(hierarchical_hits(gcode, pcode, 2))
    H3.append(hierarchical_hits(gcode, pcode, 3))
    H4.append(hierarchical_hits(gcode, pcode, 4))

    # status (ordinal)
    g_status = norm_status((g.get("opening") or {}).get("status"))
    p_status = norm_status((p.get("opening") or {}).get("status"))
    st_gold.append(g_status); st_pred.append(p_status)

    # recommendation (ordinal letters → indices)
    rec_map = {"a":4,"b":3,"c":2,"d":1,"e":0}
    rg = rec_map.get(norm_str(g.get("final_recommendation_gold")), None)
    rp = rec_map.get(norm_str((p.get("vision_salvage_result") or {}).get("recommendation")), None)
    if rg is not None and rp is not None:
        rec_gold.append(rg); rec_pred.append(rp)

    # S1..S4 & composite (if your preds have them)
    vg = (g.get("vision_salvage_gold") or {})
    vp = (p.get("vision_salvage") or {})
    for (arr_g, arr_p, key) in [(S1g,S1p,"S1_condition"),(S2g,S2p,"S2_completeness"),(S3g,S3p,"S3_refurb_effort"),(S4g,S4p,"S4_surface_contamination")]:
        if key in vg and key in vp:
            arr_g.append(int(vg[key])); arr_p.append(int(vp[key]))
    cg = composite_S(vg); cp = composite_S(vp)
    if cg is not None and cp is not None:
        Scg.append(cg); Scp.append(cp)

    # NEW: Extract grouping_confidence_level and store correctness per H-level
    grouping_confidence_level = p.get("grouping_confidence_level", None)
    if grouping_confidence_level is not None:
        confidences.append(grouping_confidence_level)
        correctness_H[1].append(hierarchical_hits(gcode, pcode, 1))
        correctness_H[2].append(hierarchical_hits(gcode, pcode, 2))
        correctness_H[3].append(hierarchical_hits(gcode, pcode, 3))
        correctness_H[4].append(hierarchical_hits(gcode, pcode, 4))

# ---- Metrics
def macro_f1(y_true,y_pred,labels=None):
    return f1_score(y_true,y_pred,average="macro",labels=labels)

print("Opening kind: acc=%.3f  macro-F1=%.3f" % (accuracy_score(ok_gold, ok_pred),
                                                macro_f1(ok_gold, ok_pred)))
print("OmniClass exact code acc=%.3f" % accuracy_score(oc_gold, oc_pred))
for k, H in enumerate([H1,H2,H3,H4], start=1):
    print(f"OmniClass H@{k} acc={np.mean(H):.3f}")

print("Status: acc=%.3f  macro-F1=%.3f  QWK=%.3f" % (
    accuracy_score(st_gold, st_pred),
    macro_f1(st_gold, st_pred, labels=list(status_to_idx)),
    cohen_kappa_score([status_to_idx[s] for s in st_gold],
                      [status_to_idx[s] for s in st_pred],
                      weights="quadratic")
))

labels_union = sorted(set(ok_gold) | set(ok_pred))  # opening_kind example
macro_f1 = f1_score(ok_gold, ok_pred, average="macro",
                    labels=labels_union, zero_division=0)

# Status example (ordered labels you defined)
macro_f1_status = f1_score(st_gold, st_pred, average="macro",
                          labels=list(status_to_idx), zero_division=0)

import math
def mae(a,b):
    a=np.array(a,float); b=np.array(b,float); return np.mean(np.abs(a-b))
def rmse(a,b):
    a=np.array(a,float); b=np.array(b,float); return math.sqrt(np.mean((a-b)**2))
def within1(a,b):
    a=np.array(a,float); b=np.array(b,float); return np.mean(np.abs(a-b)<=1.0)

if S1g:
    print("S1: MAE=%.2f RMSE=%.2f within±1=%.2f" % (mae(S1g,S1p), rmse(S1g,S1p), within1(S1g,S1p)))
if S2g:
    print("S2: MAE=%.2f RMSE=%.2f within±1=%.2f" % (mae(S2g,S2p), rmse(S2g,S2p), within1(S2g,S2p)))
if S3g:
    print("S3: MAE=%.2f RMSE=%.2f within±1=%.2f" % (mae(S3g,S3p), rmse(S3g,S3p), within1(S3g,S3p)))
if S4g:
    print("S4: MAE=%.2f RMSE=%.2f within±1=%.2f" % (mae(S4g,S4p), rmse(S4g,S4p), within1(S4g,S4p)))
if Scg:
    print("Composite S_total: MAE=%.2f RMSE=%.2f" % (mae(Scg,Scp), rmse(Scg,Scp)))

from sklearn.metrics import classification_report
print(classification_report(st_gold, st_pred, zero_division=0))


# NEW: Analyze correlation between confidence and correctness
# ... (previous code remains unchanged)

# Analyze correlation between confidence and correctness for H@2
confidences = np.array(confidences)
correct_arr_H2 = np.array(correctness_H[2])
if len(correct_arr_H2) > 0:
    corr, pval = pearsonr(confidences, correct_arr_H2)
    print(f"Pearson correlation confidence vs. accuracy for OmniClass H@2: correlation={corr:.3f}, p-value={pval:.3g}")

bins = np.linspace(0, 100, 6)
bin_indices = np.digitize(confidences, bins)
bin_means_H2 = []
for b in range(1, len(bins)+1):
    vals = correct_arr_H2[bin_indices == b]
    bin_acc = np.mean(vals) if len(vals) > 0 else np.nan
    bin_means_H2.append(bin_acc)

plt.figure()
plt.plot(bins, bin_means_H2, marker='o')
plt.xlabel("Grouping Confidence Level Bin")
plt.ylabel("Mean Accuracy (correctness) H@2")
plt.title("Accuracy by Grouping Confidence Level Bins for OmniClass H@2")
plt.show()


