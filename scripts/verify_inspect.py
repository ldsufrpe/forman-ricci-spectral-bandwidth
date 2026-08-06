import json

with open('experiments/2026-06-20_baseline_partial_control/results/mixB_n1000.json') as f:
    d = json.load(f)
    print("mixB data type:", type(d['data']))
    if isinstance(d['data'], dict):
        print("Keys in mixB data:", d['data'].keys())
        for k in d['data'].keys():
            if isinstance(d['data'][k], list) and len(d['data'][k]) > 0:
                print(f"  {k}: list of {type(d['data'][k][0])}")

with open('experiments/2026-06-21_localization_physics/results/c2_fss_strong.json') as f:
    d2 = json.load(f)
    print("c2 classes:", list(d2['classes'].keys()))
    k = list(d2['classes'].keys())[0]
    print(f"c2 class {k} keys:", d2['classes'][k].keys())

with open('experiments/2026-06-21_localization_physics/results/bandwidth_control_W20.json') as f:
    d3 = json.load(f)
    print("bw classes:", list(d3.keys()))
    k = list(d3.keys())[0]
    print(f"bw class {k} type:", type(d3[k]))
    if isinstance(d3[k], list):
        print(f"bw class {k} first element keys:", d3[k][0].keys())
    elif isinstance(d3[k], dict):
        print(f"bw class {k} keys:", d3[k].keys())
