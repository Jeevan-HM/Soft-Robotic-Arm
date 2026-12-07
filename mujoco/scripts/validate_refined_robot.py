"""Compatibility entry point for calibration residuals, not robot tests.

All supplied runs are calibration-only. Repeat splits/cross-validation have
been removed from this workflow at the user's request.
"""
from calibration_report import main

if __name__ == "__main__":
    main()
