# Running the original report experiments

[English overview](../README.md) · [中文简介](../README.zh-CN.md) · [Architecture](architecture.md) · [Deployment notes](deployment.md)

Only the format tests and split utilities work with the standard library alone. Full training uses Linux, Bash, CUDA, DeepSpeed and separately supplied data and models. The templates contain paths from the original workstation. Replace them with local paths and review each file before use. The shell wrappers source these files as code.

## 1. Inspect the sample and prepare the environment

From the project root with Python 3.11, run `python -m unittest discover -s tests -v`. The [fixture](../data/examples/palmistry_llava.sample.json) has one image placeholder, a question and a JSON answer encoded as a string. The [schema](../src/palmistry/schema.py) requires four named lines and permits a fifth. A field can explain that a visual detail is unknown.

For the historical training dependencies, choose a compatible environment. The repository includes an [environment export](../environment.yaml) and [requirements](../requirements.txt). One installation path used CUDA 12.8.

```bash
python -m pip install -r requirements.txt -f https://download.pytorch.org/whl/cu128
python -m pip install qwen-vl-utils
python -m pip install flash-attn --no-build-isolation
```

The last step builds a hardware-specific extension. Match it to PyTorch and your CUDA toolchain. Install Gradio separately for the optional web app. These commands describe the original stack. Check package compatibility before reserving a GPU.

## 2. Obtain reviewed annotations

If you already have reviewed records in the training format, skip teacher generation. Otherwise, examine the [manifest](../data/examples/palmistry_teacher_manifest.sample.jsonl) and [teacher template](../configs/palmistry/teacher_generation.env.example). Use only photos approved for processing by the chosen endpoint. A teacher call transmits the photo. A judge can send it again. Both may cost money.

Copy the example to `configs/palmistry/teacher_generation.env`. Set the provider, key, model, manifest, image directory and output paths. Review `JUDGE_MODEL` and the filtering thresholds. Keep settings and responses private. When ready, launch `bash scripts/palmistry/generate_teacher_data.sh configs/palmistry/teacher_generation.env`. The [teacher and judge code](../src/palmistry/teacher.py) handles filtering. Review the retained labels before training.

## 3. Reserve the holdout before training

The example below assumes a reviewed structured file at `artifacts/reviewed.json`. Use a fresh output directory. Check the filename grouping expression against your data and group known subjects and duplicate images before splitting.

```bash
python -m tools.split_palmistry_training_stages \
  --input-json artifacts/reviewed.json \
  --output-sft-json artifacts/stages/sft.json \
  --output-grpo-json artifacts/stages/grpo.json \
  --output-grpo-report-json artifacts/stages/report.json \
  --output-eval-json artifacts/stages/holdout.json \
  --output-summary artifacts/stages/summary.json \
  --eval-ratio 0.15 --grpo-ratio 0.25 --seed 42
```

Inspect `cluster_overlap` in the summary. If you need validation during SFT, split **only the SFT partition** with `python -m tools.split_sft_dataset --help`. Keep the holdout separate. See the [historical split](sft_strict_v2_training.md) and [report data builder](../tools/build_report_grpo_dataset.py).

## 4. Train one stage at a time

For each stage, copy the chosen [configuration template](../configs/palmistry/) to the same name without `.example`. Set `BASE_MODEL_PATH`, image roots, `DATA_PATH`, `OUTPUT_DIR` and batch sizes. Some templates assume four GPUs. Set `NUM_DEVICES` explicitly and check that the global batch divides evenly across devices and microbatches.

| Stage | Local settings | Launch from the repository root |
|---|---|---|
| SFT | Train and validation subsets of SFT only. Set `EVAL_PATH` and `EVAL_IMAGE_FOLDER` as well. | `bash scripts/palmistry/train_lora.sh configs/palmistry/train_lora.env` |
| Structured GRPO, optional | Structured GRPO rows and starting LoRA path | `bash scripts/palmistry/train_grpo.sh configs/palmistry/grpo.env` |
| Report GRPO | Converted report rows and `LORA_WEIGHT_PATH` for the chosen parent | `bash scripts/palmistry/train_grpo_report.sh configs/palmistry/grpo_report.env` |
| Image gate | Separate [training notes](gate_classifier_training.md) and reviewed gate labels. Match the architecture to your checkpoint. | `bash scripts/palmistry/train_gate_classifier.sh configs/palmistry/train_gate_classifier.env` |

[Distillation and GRPO](distillation_and_grpo.md) · [GRPO v2 analysis](report_grpo_v2_analysis.md) · [Uncertainty experiments](uncertainty_honesty_plan.md) · [GRPO v4 plan](strict_grpo_v4_plan.md) · [SAPO](strict_sapo_v1.md)

## 5. Inspect inference

Copy [the strict v2 profile](../configs/palmistry/inference.strict_grpo_v2.env.example) to `configs/palmistry/inference.strict_grpo_v2.env`. Set `BASE_MODEL_PATH`, `LORA_PATH` and `GATE_CLASSIFIER_PATH`. The original profile references a cleaned report adapter and a separate gate checkpoint. Neither is bundled. See [adapter export](../tools/export_clean_lora_adapter.py) and [gate behavior](gate_classifier_vs_generative_gate.md). Use `GRADIO_SERVER_NAME=127.0.0.1` to limit the demo to your computer.

```bash
bash scripts/palmistry/run_infer.sh /path/to/hand.png configs/palmistry/inference.strict_grpo_v2.env
bash scripts/palmistry/run_gradio.sh configs/palmistry/inference.strict_grpo_v2.env
```

The first command analyzes a photo. The second starts the Gradio UI. Inspect the selected gate and any fallback before interpreting the text. Keep patient, identity and health information out of examples. For the later application with synthetic replay, see [PalmGuide](https://github.com/zmdlmd/PalmGuide).
