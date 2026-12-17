import json, sys
A, B, C = [json.load(open(f)) for f in sys.argv[1:4]]
def cmp(x, y):
    sd = [k for k in x["state_dict"] if x["state_dict"][k] != y["state_dict"].get(k)]
    return dict(state_dict_diff=len(sd), first=sd[:3], rng=all(x[k] == y[k] for k in ("rng_torch", "rng_cuda", "rng_python", "rng_numpy")), ids=x["train_ids"] == y["train_ids"], n=(x["n_tasks"], y["n_tasks"]))
ac, ab = cmp(A, C), cmp(A, B)
print(f"control A(val off) vs C(val off): {ac}")
print(f"A(val off) vs B(val on):         {ab}")
ok = ab["state_dict_diff"] == 0 and ab["rng"] and ab["ids"]
print(("U2 PASS" if ok else ("U2 FAIL" if ac["state_dict_diff"] == 0 else "U2 INCONCLUSIVE (control not bitwise reproducible)")))
