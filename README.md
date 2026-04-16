# Evaluating Cross-Lingual Consistency and Fatal Hallucinations in LLM Medical Dosage Queries

## Project Overview
This project aims to systematically analyze the competencies of pretrained LLMs by evaluating their cross-lingual consistency in generating specific medication dosages, focusing on Narrow Therapeutic Index (NTI) drugs.

## Methodology
1. **Ground Truth Dataset Construction**: Querying OpenFDA API for NTI drug dosages.
2. **Multilingual Testing**: Multilingual clinical prompts for GPT, Gemini, Qwen.
3. **NLP Information Extraction**: Extraction of values/units using MedSpaCy and Quantulum3.
4. **Risk-Sensitive Evaluation Framework**: Identifying critical safety failures.

## Directory Structure
- `data/`: Data storage (ignored by Git, use `.gitkeep`).
    - `raw/`: OpenFDA raw responses.
    - `processed/`: Ground truth and prompts.
    - `results/`: Model outputs and evaluation results.
- `src/`: Source code.
    - `data_collection/`: OpenFDA API scripts.
    - `extraction/`: NLP extraction module.
    - `evaluation/`: Risk-sensitive evaluation logic.
- `notebooks/`: EDA and prototyping.
- `report/`: LaTeX source for the paper.
- `requirements.txt`: Python dependencies.
- `.env`: (Local) API keys.

## Setup
1. Create a virtual environment: `python -m venv .venv`
2. Install dependencies: `pip install -r requirements.txt`
3. Add your API keys to a `.env` file (see `.gitignore` for exclusions).
