"""Standalone calibration: two free parameters against two moments.

Usage:  python calibration.py
Prints the fitted parameters and the fit against each target moment.
"""
from model import PAR, calib2

if __name__ == "__main__":
    _, cbar, dp, fit = calib2(dict(PAR))
    print("Two-moment calibration")
    print(f"  cbar (switching cost)      = {fit['cbar']}")
    print(f"  delta (adoption loading)   = {fit['dp']}")
    print(f"  moment 1  S0               "
          f"target {fit['S0_target']:.4f}  fit {fit['S0_fit']:.4f}  "
          f"err {fit['S0_abs_err']:.5f}")
    print(f"  moment 2  top-decile share "
          f"target {fit['conc_target']:.4f}  fit {fit['conc_fit']:.4f}  "
          f"err {fit['conc_abs_err']:.5f}")
    print("\nNote: the concentration moment is not attained; delta reaches its"
          "\nupper bound. Reported beta is therefore conservative.")
