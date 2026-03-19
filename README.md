# Improved Neighborhood Attack

This repository contains the implementation of the Improved Neighborhood Attack for Dual-Model Membership Inference.

## Overview

The attack model leverages both finetuned models (135M, 360M) and their base models from HuggingFace to extract rich features and perform membership inference classification using Gradient Boosting. It utilizes token-drop perturbation for fast neighbor generation instead of mask-filling.

## Project Structure

```text
.
├── src/
│   └── neighborhood_attack.py
├── document/
│   └── milestone3_group_report.md
├── README.md
└── requirements.txt
```

## Installation

Install the required dependencies using pip:

```bash
pip install -r requirements.txt
```

## Usage

To run the pipeline and generate predictions, execute the main script:

```bash
cd src
python neighborhood_attack.py
```

The script performs the following tasks:
1. Load dataset (colx 531 group project dataset) and Hugging Face SmolLM models (135M, 360M).
2. Extract rich features for each sample such as base-loss vs. ft-loss.
3. Train a GradientBoosting classifier to predict `is_member`.
4. Run validation and print accuracy/AUC metrics.
5. Provide feature importance evaluation and produce a `milestone2/neighborhood_attack_submission.csv`.
