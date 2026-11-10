import dill
from pathlib import Path
from collections import Counter

root = Path("pickle_files")
pkl_files = list(root.glob("*.pkl"))
print(f"GRB count {len(pkl_files)}")

file_name = "00014055.pkl" # Chosen GRB to be inspected

with open(root / file_name, "rb") as f:
    light_curves = dill.load(f)

print(light_curves.keys())

pc_data = light_curves["PC_incbad"]
print(pc_data.columns.tolist())
print(pc_data.head())

dataset_counts = Counter()

for file_path in pkl_files:
    with open(file_path, "rb") as f:
        data = dill.load(f)
    dataset_counts.update(key for key in data.keys() if key != "Datasets" and key != "T0")

for key, count in sorted(dataset_counts.items()):
    print(f"{key}: {count}/{len(pkl_files)}")







pc_data = light_curves.get("PC_incbad")
wt_data = light_curves.get("WT_incbad")
wtslew_data = light_curves.get("WTSLEW_incbad")
pc_upper_limits = light_curves.get("PCUL_incbad")