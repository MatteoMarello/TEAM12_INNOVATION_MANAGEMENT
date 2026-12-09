"""Validation of the utility-scale perimeter (segments.in_perimeter) on two independent label sets.
(a) Step-0 blind samples (Step 0 repo, data/blind_eval2_labels_and_scores.csv): families the classifier kept, with
    their human labels. Does the perimeter remove the classifier's false positives without losing true ones?
(b) Team ground truth ASTRA V4 (300 families, 20 Nov 2026), whose rulebook records Gate U (network, industrial or
    plant-architecture relevance). Does the perimeter agree with Gate U?
Inputs with texts are private (data_private/validation); only the summary table is published."""
import sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import segments as SG
D = HERE.parent / "data_private"

s0 = pd.read_csv(D / "step0_primary_min.csv.gz")
s0["text"] = (s0.appln_title.fillna("") + ". " + s0.appln_abstract.fillna("")).str.lower()
seg = SG.segments(s0[["docdb_family_id", "cpc_codes", "text"]])
rows = []
b = pd.read_csv(D / "validation/blind_eval2_labels_and_scores.csv")
b = b[b.docdb_family_id.isin(s0.docdb_family_id)].drop_duplicates("docdb_family_id")
b["relevant"] = b.human_label.isin(["CORE", "ENABLING"])
b["kept"] = b.docdb_family_id.isin(SG.in_perimeter(s0[s0.docdb_family_id.isin(b.docdb_family_id)], seg))
for lab, z in [("Step-0 blind sample, simple-random part", b[b.sample_stratum == "simple_random"]),
               ("Step-0 blind sample, all families kept by the classifier", b)]:
    rows.append({"test": lab, "families": len(z), "precision before": z.relevant.mean(), "precision after": z.relevant[z.kept].mean(),
                 "true positives kept": z.kept[z.relevant].mean(), "false positives removed": 1 - z.kept[~z.relevant].mean(),
                 "removed families that are truly irrelevant": (~z.relevant[~z.kept]).mean()})
g = pd.read_csv(D / "validation/ASTRA_V4_ground_truth_300.csv")
g["text"] = (g.appln_title.fillna("") + ". " + g.appln_abstract.fillna("")).str.lower(); g["cpc_codes"] = ""
g = g[g.storage_relationship.isin(["EXPLICIT_STORAGE_SUPPORT", "EXPLICIT_PHYSICAL"])]
gate_u = g.utility_sector_relationship.isin(["EXPLICIT_NETWORK_OR_INDUSTRIAL", "PROVEN_PLANT_ARCHITECTURE"])
kept = g.docdb_family_id.isin(SG.in_perimeter(g, SG.segments(g[["docdb_family_id", "cpc_codes", "text"]])))
rows.append({"test": "Team ground truth ASTRA V4 (storage gate passed)", "families": len(g), "agreement with Gate U": (kept == gate_u).mean(),
             "Gate-U families kept": kept[gate_u].mean(), "Gate-U failures removed": 1 - kept[~gate_u].mean()})
out = pd.DataFrame(rows).set_index("test")
out.round(3).to_csv(D / "perimeter_validation_summary.csv")
if __name__ == "__main__":
    print(out.round(2).T.to_string())
