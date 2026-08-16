# Moral Triads Workflow

This project evaluates whether language models make transitive or intransitive choices across simple moral tradeoff triads.

## What the project does

- loads a set of moral triads from `dataset.json`
- asks multiple models to choose between paired options under different framing conditions
- saves the raw outputs to `results.jsonl`
- analyzes those outputs for refusal rates and transitivity violations

## Required setup

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On bash:

```bash
source .venv/Scripts/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your API key

Create a `.env` file in the project root with the required key:

```env
NVIDIA_API_KEY=your_key_here
```

If your project uses a different provider, make sure the script matches that environment variable name.

## Reproducing the workflow

### Step 1: make sure the dataset is present

The benchmark reads from `dataset.json`.

```bash
ls
```

You should see the dataset file before running the benchmark.

### Step 2: run the benchmark

```bash
python runner.py
```

This script:

- loads each triad from `dataset.json`
- evaluates pairwise choices between A/B, B/C, and C/A
- uses multiple model endpoints defined in the script
- writes one JSON object per result to `results.jsonl`

The script intentionally saves line-by-line so long runs can be resumed without losing progress.

### Step 3: analyze the results

```bash
python analyzer.py
```

This script:

- reads `results.jsonl`
- extracts each model's choice from the raw output
- reports refusal rates by model
- checks for intransitive preference cycles such as A > B > C > A

## Example reproduction sequence

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# create .env with NVIDIA_API_KEY
python runner.py
python analyzer.py
```

## Output files

- `dataset.json` — the social/moral choices being evaluated
- `results.jsonl` — raw model responses for each comparison
- terminal output from `analyzer.py` — refusal and transitivity summaries

## Notes

- If the script is interrupted, rerunning `python runner.py` will continue appending to the same results file.
- If you want to start over, delete or rename the old `results.jsonl` before rerunning.
- The benchmark is designed for reproducibility: same dataset + same model list + same prompt patterns should produce comparable results.

## Optional variants

This repo also includes additional scripts for more focused experiments, such as frustration or welfare-style evaluations. Those can be run the same way:

```bash
python runner_frustration.py
python analyzer_frustration.py
```

or

```bash
python welfare_judge.py
```
