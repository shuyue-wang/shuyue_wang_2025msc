# ParaDiag + k-space Acoustic Solver (MATLAB)

## Repository Layout
- `compareKwavewithCombinedMethod.m` — single entry point (all logic, parameters, plots).

## Requirements
- MATLAB (R2020b or later recommended).

## Quick Start
1. Open MATLAB and place this folder on the MATLAB path (or open the `.m` file from this folder).
2. Open `compareKwavewithCombinedMethod.m` in the MATLAB Editor.
3. Click the **Run** button (green triangle).
4. **Note:** On the **first run**, the script will pause **after the self-check**; click **Continue** to display the figures.

## What You’ll See
- Console logs for internal diagnostics (e.g., `scale ≈ 1`, `[RES-PROBE]`, `[STEP1]`, `[SELF-CHECK]`).
- Figures for field snapshots and centerline profiles (and, if enabled, simple difference views).

## Configuration
- Key parameters (grid size, spacing, time step/length, PML thickness/strength, EI/GMRES settings) are defined **at the top** of `compareKwavewithCombinedMethod.m` with sensible defaults.

