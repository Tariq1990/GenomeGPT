# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

- Consolidated project tree to a single canonical `phd_novel_model`.
- Added root documentation and helper scripts.
- Unified UI/backend files from the newest copy.
- Improved fusion logic to use score-based calibration with configurable weights.
- Removed hard overrides in genomic scoring; diabetus sequence now boosts instead.
- Added CSV export for patient history and Streamlit download button.
- Added Pima dataset integration to training pipeline.
- Added fusion grid search baseline.
- Added bootstrap confidence intervals to evaluation report.
- Added evaluation auto-logging to docs/EXPERIMENTS.md.
- Added PDF report generator for metrics and plots.
