# PhD Novel Model Project

## Overview
This project implements a novel algorithm for Data Science in Genomics as proposed in the PhD thesis by Engr.Tariq Jamal. It features a core simulation engine, comprehensive metrics analysis, and a user-friendly desktop interface.

## Novel Contribution
[Summary of the novel contribution from the proposal abstract]
This model introduces a unique approach to...

## Installation

1. Clone the repository:
   ```bash
   git clone <repository_url>
   cd phd_novel_model
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Command Line Interface (CLI)

To train the model:
```bash
python main.py train --config config/parameters.yaml --data data/raw/input_data_placeholder.csv
```

To evaluate the model (not yet fully implemented):
```bash
python main.py evaluate
```

### Graphical User Interface (GUI)

To launch the desktop application:
```bash
python main.py gui
```
Or simply:
```bash
python main.py
```

## Project Structure
- `src/`: Source code for the model and analysis.
- `data/`: Data storage (raw and processed).
- `ui/`: PyQt6 user interface files.
- `config/`: Configuration files.
- `docs/`: Documentation.

## License
MIT License