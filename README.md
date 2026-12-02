# MiniCPM Research and Engineering Workspace

This repository contains the MiniCPM model code and supporting research/deployment assets, together with a project-specific **TAJIK-CORE** workflow for preparing and continuing language-model pretraining on Tajik text.

It is an engineering and research workspace, not a claim that a new foundation model has already been trained or that every included backend has been validated on every device.

## Repository scope

The current tree includes several generations and supporting components of the MiniCPM ecosystem:

- Model and demo resources for MiniCPM, MiniCPM3, MiniCPM4, and MiniCPM5.
- MiniCPM-SALA-related material.
- Fine-tuning scripts and example configurations.
- Quantization utilities for AWQ, bitsandbytes, and GPTQ.
- A MiniCPM5 XML tool-call parser.
- Technical reports and research papers under `docs/`.
- A project-specific Tajik data preparation, language-profiling, and continued-pretraining workflow under `tajik_core/`.

The exact model, inference engine, and supported deployment path depend on the selected model generation. Consult the relevant model documentation and deployment instructions before installing dependencies or running inference.

## Repository layout

| Path | Purpose |
|---|---|
| `assets/` | Model-family assets and supporting images |
| `demo/` | Demonstration and example code grouped by model generation |
| `docs/` | Technical reports and research documents |
| `finetune/` | Fine-tuning scripts, notebooks, data/configuration examples |
| `minicpm_sala/` | MiniCPM-SALA-related fine-tuning material |
| `quantize/` | AWQ, bitsandbytes, GPTQ quantization and evaluation utilities |
| `tajik_core/` | Tajik corpus profiling, preparation, and continued pretraining |
| `tool_parsers/` | Tool-call parsing utilities, including MiniCPM5 XML format |
| `requirements.txt` | Legacy Python inference dependencies for older MiniCPM series |

## TAJIK-CORE

TAJIK-CORE is the repository's Tajik-language adaptation workflow. It provides utilities for:

1. Inspecting text scripts and estimating whether a document is a Tajik-language candidate.
2. Preparing a corpus for model training.
3. Continuing causal language-model pretraining from a selected compatible base model.
4. Optionally applying LoRA adapters.
5. Evaluating the resulting model and writing training metrics.

### Language profiling

`tajik_core/language_profile.py` provides a conservative heuristic profile. It examines script distribution, Tajik-specific Cyrillic letters, and common Tajik lexical markers. It is a triage aid, not a definitive language detector. Ambiguous or short samples should be reviewed by a person.

### Corpus preparation and training

The relevant scripts are:

- `tajik_core/prepare_corpus.py`
- `tajik_core/language_profile.py`
- `tajik_core/train.py`

The training entry point accepts a base model identifier/path, separate training and validation JSON files, and an output directory. The dataset files must contain a `text` field. It supports configurable sequence length, epochs, learning rate, batch size, gradient accumulation, mixed precision, gradient checkpointing, and optional LoRA.

Example command shape (replace placeholders with real local paths and a compatible model):

```bash
python tajik_core/train.py \
  --model /path/to/base-model \
  --train-file /path/to/train.jsonl \
  --validation-file /path/to/validation.jsonl \
  --output-dir ./outputs/tajik-model \
  --max-length 2048 \
  --epochs 1 \
  --batch-size 1 \
  --gradient-accumulation 16
```

Optional LoRA mode:

```bash
python tajik_core/train.py \
  --model /path/to/base-model \
  --train-file /path/to/train.jsonl \
  --validation-file /path/to/validation.jsonl \
  --output-dir ./outputs/tajik-model-lora \
  --use-lora
```

The base model must be compatible with the Transformers causal language-model interface used by the script. Install the additional `datasets` and, for LoRA, `peft` dependencies in the training environment. Hardware memory requirements depend on the base model, precision, sequence length, and training configuration; training is generally intended for a suitable workstation or accelerator environment, not assumed to run on an ordinary mobile phone.

**Data quality:** create and review train/validation splits carefully, remove private or licensed material that you do not have permission to use, and check for duplicates and leakage before training. Do not treat heuristic language labels as ground truth.

## Python environment

Use an isolated virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

The root `requirements.txt` documents a legacy dependency stack for older MiniCPM 1B/2B and MiniCPM-V Hugging Face examples. It is not a universal dependency lock for every model generation or backend. Newer deployment paths may require separate, version-specific dependencies; use the relevant model/backend documentation rather than installing every possible framework into one environment.

For the legacy stack:

```bash
pip install -r requirements.txt
```

## Quantization and inference

The `quantize/` directory contains scripts for several quantization approaches:

- AWQ
- bitsandbytes
- GPTQ
- Quantization evaluation

Quantization compatibility is model- and backend-specific. Review each script's arguments and dependency requirements before running it. Quantization can change output quality and runtime behavior; evaluate the resulting artifact on a representative test set.

The repository also contains demo material for different MiniCPM generations. Do not assume that a command for one generation works unchanged for another. Model weights may need to be downloaded separately from their official distribution source; large model files should not be committed to Git unless repository policy explicitly allows it.

## Research material

Research PDFs and technical reports are stored in `docs/`. They provide background for the model families and methods represented in this repository. A paper's presence does not imply that its full method is implemented or reproduced here.

## Reproducibility and responsible use

- Record the exact base-model identifier and revision used for each experiment.
- Record dataset provenance, preprocessing parameters, and train/validation split details.
- Keep API credentials and private datasets out of version control.
- Preserve training metrics and evaluation results with each experiment.
- Validate generated Tajik text with native-speaker review, especially for spelling, grammar, dialect, and factual accuracy.
- Respect the original model, dataset, and dependency licenses.
- Do not present an experimental checkpoint as a production-ready or independently benchmarked model without reproducible evidence.

## Licensing and attribution

This repository contains MiniCPM-related upstream material and project-specific additions. Licensing may differ between model code, model weights, documentation, datasets, and dependencies. Review the applicable upstream license and notices for the specific component before redistribution or commercial use. The presence of files in this repository does not grant rights to third-party model weights or datasets.
