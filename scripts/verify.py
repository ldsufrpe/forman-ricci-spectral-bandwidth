import json
import numpy as np
from scipy.stats import spearmanr

print("--- 1. Verification of Identity ---")
try:
    with open('experiments/2026-06-20_baseline_partial_control/results/mixB_n1000.json') as f:
        d = json.load(f)
        data = d['data']
        
    y = np.array(data['frc_mean'])
    X1 = np.array(data['deg2_over_E'])
    X2 = np.array(data['tri_density'])
    
    y_pred = 4 - X1 + 3 * X2
    
    ss_res = np.sum((y - y_pred)**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r2 = 1 - (ss_res / ss_tot)
    print(f"Identity R^2: {r2}")
    
    residuals = y - y_pred
    print(f"Max absolute residual from exact formula: {np.max(np.abs(residuals))}")
except Exception as e:
    print("Error in identity verification:", e)

print("\n--- 2. Experiment C - Cross-class FSS exponent correlation (W=20) ---")
try:
    with open('experiments/2026-06-21_localization_physics/results/c2_fss_strong.json') as f:
        d2 = json.load(f)
    
    taus = []
    frcs = []
    for cls, w_data in d2['classes'].items():
        if '20.0' in w_data:
            tau = w_data['20.0']['tau']
            frc = np.mean(w_data['20.0']['frc_mean'])
            taus.append(tau)
            frcs.append(frc)
            print(f"  {cls}: tau = {tau:.3f}, FRC = {frc:.3f}")
    
    rho, p = spearmanr(frcs, taus)
    print(f"Cross-class Spearman rho at W=20 (n={len(taus)}): {rho:.3f}")
except Exception as e:
    print("Error in Experiment C verification:", e)

print("\n--- 3. Bandwidth Collinearity (W=20) ---")
try:
    with open('experiments/2026-06-21_localization_physics/results/bandwidth_control_W20.json') as f:
        d3 = json.load(f)
        
    for cls, class_data in d3['classes'].items():
        corr = class_data.get('corr_F_B')
        print(f"Class {cls}: r(FRC, Bandwidth) = {corr}")
except Exception as e:
    print("Error in bandwidth verification:", e)
