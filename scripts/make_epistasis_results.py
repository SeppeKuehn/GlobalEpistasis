"""Generate data/epistasis_results.csv: 14 random 10-species competitive communities
with increasing spread in growth rates; for every species, the measured (regression)
and analytical slope/intercept of its global epistasis plot (Fig. 2e,f).

Usage (from the repository root):  python scripts/make_epistasis_results.py
"""
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.stats import linregress
import itertools
import os

# =============================================================================
#  PART 1: SIMULATION ENGINE
# =============================================================================

# ---------------- parameters ---------------------------------
n_species = 10
K_M       = 0.01          # Monod half-sat
C0        = 1.0           # initial carbon
X0_seed   = 1e-4          # seed biomass
t_max     = 100 
eps_C     = 1e-6

# 20% yield variation (lognormal sigma)
sigma_yield = np.sqrt(np.log(1 + 0.20**2))

def odes(t, y, mu_vec, beta_vec, Y_vec):
    # Unpack state
    C = y[0]
    B = y[1]
    X = y[2:] # array of length n_species
    
    # Monod kinetics
    monod = C / (K_M + C)
    growth = mu_vec * monod * X
    uptake = growth / Y_vec
    
    dCdt = -np.sum(uptake)
    dBdt = np.sum(beta_vec * uptake)
    dXdt = growth
    
    return np.concatenate(([dCdt, dBdt], dXdt))

def run_sim(include_mask, mu, beta, Y):
    """
    Runs a single simulation for a given binary mask of species presence.
    Returns: final_B, final_X_array
    """
    # Filter active species parameters
    active = np.array(include_mask, dtype=bool)
    n_total = len(mu)
    
    # Initial conditions
    y0 = np.zeros(2 + n_total)
    y0[0] = C0
    y0[2:][active] = X0_seed
    
    # Vectorize parameters (inactive species get 0 growth to remain at 0)
    mu_vec = mu * active
    beta_vec = beta * active
    # For yield, we just need the vector to be valid; inactive species won't grow anyway
    Y_vec = Y.copy() 
    
    # Stop event when C is depleted
    def stop_C(t, y, *args):
        return y[0] - eps_C
    stop_C.terminal = True
    stop_C.direction = -1

    sol = solve_ivp(
        odes, (0, t_max), y0,
        args=(mu_vec, beta_vec, Y_vec),
        events=stop_C,
        atol=1e-8, rtol=1e-6,
        method='RK45' 
    )
    
    final_B = sol.y[1, -1]
    final_X = sol.y[2:, -1]
    return final_B, final_X

def run_experiment_and_save(filename="epistasis_results.csv"):
    print(f"Starting simulations for 14 communities of {n_species} species...")
    
    # 1. Define 14 varying widths for mu ranges
    # Center around 0.65, vary width from 0.05 to 1.1
    widths = np.linspace(0.05, 1.1, 14)
    results = []

    rng = np.random.default_rng(42)

    for comm_id, width in enumerate(widths):
        print(f"  Simulating Community {comm_id+1}/14 (Mu Width: {width:.2f})")
        
        # --- Generate Species ---
        # Bounds clipped to [0.1, 1.2]
        mu_min = max(0.1, 0.65 - width/2)
        mu_max = min(1.2, 0.65 + width/2)
        
        mu_vals = rng.uniform(mu_min, mu_max, n_species)
        beta_vals = rng.uniform(0.1, 1.0, n_species)
        Y_vals = rng.lognormal(mean=0.0, sigma=sigma_yield, size=n_species)
        
        # --- Pre-compute Landscape (Efficiency Hack) ---
        # Instead of re-running sims for every species' GE calculation,
        # we run all 2^N combinations once.
        # map: tuple_mask -> final_B
        landscape_B = {}
        
        # We also need the full community simulation to get final X for alpha calculation
        full_mask = tuple([1]*n_species)
        _, final_X_full = run_sim(full_mask, mu_vals, beta_vals, Y_vals)
        
        # Run all combinatorial simulations
        # 10 species = 1024 sims. Fast enough.
        masks = list(itertools.product([0, 1], repeat=n_species))
        
        for mask in masks:
            b_val, _ = run_sim(mask, mu_vals, beta_vals, Y_vals)
            landscape_B[mask] = b_val

        # --- Analyze each species ---
        for j in range(n_species):
            # 1. Calculate Analytical Parameters (Alpha)
            # alpha_j = (X_final_j - X_seed) / (Y_j * C0)
            # This must come from the saturated (all-species) context or single? 
            # Note: In the paper context, alpha is usually defined by the species' 
            # ability to convert C to biomass in the competitive context.
            # Using the full community simulation for the "effective" alpha.
            
            x_fin = final_X_full[j]
            x_ini = X0_seed
            # If species went extinct, alpha is effectively 0
            if x_fin < 1e-6:
                alpha_theory = 0
            else:
                alpha_theory = (x_fin - x_ini) / (Y_vals[j] * C0)
            
            # Theoretical Slope and Intercept
            # Model: dF = alpha * beta * C0 - alpha * F
            # y = mx + c  => m = -alpha, c = alpha * beta * C0
            slope_theory = -alpha_theory
            int_theory   = alpha_theory * beta_vals[j] * C0
            
            # 2. Measure Slope/Intercept from Global Epistasis Data
            F_list = []
            dF_list = []
            
            # Iterate through all backgrounds NOT containing j
            # Construct mask with j=0, find corresponding mask with j=1
            for mask in masks:
                if mask[j] == 0:
                    mask_with = list(mask)
                    mask_with[j] = 1
                    mask_with = tuple(mask_with)
                    
                    F = landscape_B[mask]
                    F_prime = landscape_B[mask_with]
                    
                    # Filter: Only valid if F > 0 (background exists)
                    if F > 1e-6:
                        dF = F_prime - F
                        F_list.append(F)
                        dF_list.append(dF)
            
            F_list = np.array(F_list)
            dF_list = np.array(dF_list)
            
            if len(F_list) > 5 and alpha_theory > 1e-4:
                # Linear Regression
                res = linregress(F_list, dF_list)
                slope_meas = res.slope
                int_meas = res.intercept
                r_sq = res.rvalue**2
            else:
                slope_meas = np.nan
                int_meas = np.nan
                r_sq = 0

            # Store Result
            results.append({
                "community": comm_id,
                "species": j,
                "mu_width": width,
                "mu": mu_vals[j],
                "beta": beta_vals[j],
                "Y": Y_vals[j],
                "alpha_theory": alpha_theory,
                "slope_theory": slope_theory,
                "int_theory": int_theory,
                "slope_measured": slope_meas,
                "int_measured": int_meas,
                "r_squared": r_sq
            })

    df = pd.DataFrame(results)
    df.to_csv(filename, index=False)
    print(f"Done. Data saved to {filename}")



if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "epistasis_results.csv")
    run_experiment_and_save(os.path.normpath(out))
