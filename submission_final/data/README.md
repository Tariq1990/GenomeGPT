# Data Directory

This folder holds datasets, documents, and supporting materials for the thesis.

## Suggested Layout

- `data/raw/` — raw inputs (original CSV/FASTA files)
- `data/processed/` — cleaned/derived datasets
- `data/external/` — large files, PDFs, and third-party assets

## Notes

- Do not commit sensitive data or patient-identifying information.
- Keep large binary assets out of git when possible.
- The runtime SQLite database `patients.db` is ignored by default.
