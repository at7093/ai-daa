# Density Over Diameter: Identifying the Critical Reasoning Threshold in Hierarchical Lead-Editor SLMs

## Overview
This repository contains the code and evaluation suite for our research into hierarchical Small Language Model (SLM) orchestration frameworks. The project addresses the **"Scale vs. Veracity"** trade-off inherent in edge computing deployments by introducing a two-stage **Lead-Editor pipeline**. 

Rather than relying on a single, monolithic large model, we utilize a collaborative network of smaller models designed to run efficiently on edge devices, enabling high reasoning capabilities without sacrificing accuracy or requiring massive computational resources.

## Architecture: The Lead-Editor Pipeline

The framework operates on a multi-turn feedback loop between two specialized SLM agents:

- **Lead Model (Generator):** (e.g., Gemma-2B) Responsible for processing the initial prompt and generating the foundational reasoning chain and solution.
- **Editor Model (Verifier):** (e.g., Qwen-0.5B) Acts as an independent auditor. It reviews the Lead's output to identify logical flaws, inconsistencies, or hallucinations.
- **The Self-Correction Loop:** If the Editor detects an error, it generates targeted feedback. This feedback is fed back to the Lead, which then attempts to self-correct and refine its answer.

## Codebase Structure

Our repository is organized to clearly separate the generation logic, evaluation pipelines, and visualization tools:

- **Model Generation Logic:** Contains the core implementation of the multi-turn feedback loop, managing prompt formulation, agent orchestration, and context passing between the Lead and Editor.
- **Evaluation Suite (`evaluations.ipynb`):** A robust, dual-pipeline scoring system designed to rigorously test the framework:
  - **HaluEval Pipeline:** Utilizes `SequenceMatcher` to measure semantic similarity. This is crucial for detecting **Semantic Drift**—instances where the Editor's intervention actually degrades the quality of the Lead's original answer.
  - **GSM8K Pipeline:** Employs precise Regex parsing to extract final numerical answers from complex reasoning chains, allowing us to calculate strict Pass@1 Accuracy on mathematical reasoning tasks.
- **Visualization & Plotting:** Scripts dedicated to data normalization (standardizing mixed formats of percentages and decimals) and generating insightful visualizations, including our signature **"Reliability Frontier" scatter plots** and performance comparison bar charts.

## Key Research Findings

Our experiments yielded significant insights into the dynamics of multi-agent SLM systems:

- **The Synergy Advantage:** We observed that pairing a 2B Lead model with a 0.5B Editor model achieved a **65% accuracy rate** on our benchmarks. This represents a substantial **5% absolute gain** over the 60% standalone baseline of the Lead model acting alone.
- **The Critical Reasoning Threshold:** We discovered that model size scaling for verifiers is not strictly linear in its benefit. Very small verifiers (e.g., 0.13B parameter models) exhibited a staggering **63% Semantic Drift rate**, actively harming the output. This proves our central thesis: a verifier model must surpass a specific **"Reasoning Density"** threshold to be an effective auditor. Below this threshold, the verifier acts as a destructive force rather than a constructive one.

## Installation & Setup

Follow these steps to deploy and test the framework locally.

### Prerequisites
- Python 3.8+
- [PyTorch](https://pytorch.org/get-started/locally/) installed with appropriate hardware acceleration (CUDA/MPS recommended for local inference).
- Access to Hugging Face models (ensure you have the necessary tokens if required).

### Quick Start

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/density-over-diameter.git
   cd density-over-diameter
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Evaluation Suite:**
   Launch Jupyter Notebook to interact with our primary evaluation pipeline:
   ```bash
   jupyter notebook evaluations.ipynb
   ```

## Contributing
We welcome contributions from the open-source community! Whether it's expanding the evaluation suite to include new benchmarks, optimizing the agent communication loop, or testing new SLM combinations, please feel free to submit a Pull Request or open an Issue.

## License
[MIT License](LICENSE)
