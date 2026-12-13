"""1214 A0 comparison: within each (seed, shot) group, count identical test tasks (10000) and train tasks (first 1000) vs the group's first model;
plus a check that each model's reconstructed query-label order equals the 1213b npz labels (where an npz exists)."""
import gzip, json, os, numpy as np
G = {"5-shot s42": ["M1", "M2", "M3", "M4"], "1-shot s42": ["M5", "M6", "pure", "normv"]}
for g, ms in G.items():
    R = {m: json.load(gzip.open(f"reports/1214_A0_{m}.json.gz", "rt")) for m in ms}
    ref = R[ms[0]]
    for m in ms:
        r = R[m]
        te = sum(a == b for a, b in zip(r["test10000"], ref["test10000"])); tr = sum(a == b for a, b in zip(r["train_first1000"], ref["train_first1000"]))
        chk = ""
        if os.path.exists(f"reports/1213b_{m}.npz"):
            z = np.load(f"reports/1213b_{m}.npz")["labels"]; shot = 5 if "5-shot" in g else 1
            ok = sum([ep[:5].index(ep[5 + 10 * shot:][2 * j]) for j in range(5)] == z[n].tolist() for n, ep in enumerate(r["test10000"]))
            chk = f"; query-label order == 1213b npz: {ok}/10000"
        print(f"{g} {m} vs {ms[0]}: identical test tasks {te}/{len(r['test10000'])}, identical train tasks {tr}/{len(r['train_first1000'])}; "
              f"params {r['n_params']:,}; post-init RNG {r['post_init_rng_sha']}; torch RNG after train iterator {r['torch_rng_after_train_iter']}{chk}")
