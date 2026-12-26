![Qwen3-VL-8B Palmistry · teacher review, SFT, GRPO and an image gate](docs/assets/repo-hero.svg)

# Qwen3-VL Palmistry LoRA

**English** · [简体中文](README.zh-CN.md) · [Five-run comparison](docs/strict_sft_v2_grpo_v2_v3_v4_sapo_v1_holdout_comparison.md) · [Run guide](docs/workflow.md) · [Current PalmGuide application](https://github.com/zmdlmd/PalmGuide)

**Can reinforcement learning help a vision model say when a photo is unclear?** This early project fine-tuned Qwen3-VL-8B-Instruct on structured Chinese annotations, then compared several ways of training it to write reports. A separate image classifier decides when to continue, answer cautiously or request another photo.

**Looking for the interactive demo?** [PalmGuide](https://github.com/zmdlmd/PalmGuide#quick-start) has a CPU example, a source library and a later three-line Observer. This repository preserves the earlier report training experiments, including their original schema and reward functions.

## What changed after SFT?

The [five runs](docs/strict_sft_v2_grpo_v2_v3_v4_sapo_v1_holdout_comparison.md) shared the same **586-record holdout** and standalone classifier. The three columns below are automated report scores. Higher values indicate a closer match to the respective scoring rule.

| Run | Reference alignment | Uncertainty honesty | Safety language |
|---|---:|---:|---:|
| Strict SFT v2 | **0.4238** | 0.7390 | 0.9412 |
| Strict GRPO v2 | 0.4111 | **0.7710** | **1.0000** |
| Strict GRPO v3 | 0.2979 | 0.7607 | **1.0000** |
| Strict GRPO v4 | 0.3401 | 0.7449 | 0.9853 |
| Strict SAPO v1 | 0.3577 | 0.7676 | 0.9412 |

The SFT baseline stayed closest to the reference text. GRPO v2 scored better at expressing uncertainty and was chosen for the historical demo. Only **11.6%** of the holdout reached the full-report path under the shared gate. A perfect wording score cannot establish correct visual observations or safety in new situations.

[Metric implementation](src/palmistry/reward_funcs_report.py) · [Classifier comparison](docs/gate_classifier_vs_generative_gate.md) · [Training history](docs/experiment_iterations.md)

## From image to report

| Stage | What happens | Inspect |
|---|---|---|
| Teacher review | A multimodal teacher generates structured answers. A judge accepts, flags caution or rejects each example. | [Teacher](src/palmistry/teacher.py) · [Sample format](data/README.md) |
| Split | 3,906 accepted records from 2,108 filename groups yield 2,344 SFT, 976 GRPO and 586 evaluation records. Groups stay together. Subject independence is unknown. | [Split logic](tools/split_palmistry_training_stages.py) · [SFT record](docs/sft_strict_v2_training.md) |
| Post-training | LoRA learns the JSON target. Report GRPO uses the structured reference to score Chinese prose. | [Structured rewards](src/palmistry/reward_funcs_structured.py) · [Report rewards](src/palmistry/reward_funcs_report.py) |
| Inference | An EfficientNet-B0 classifier chooses `continue`, `cautious` or `retake`. The pipeline can still limit the response. | [Pipeline](src/palmistry/pipeline.py) · [CLI](tools/infer_palmistry.py) · [Gradio](apps/gradio_palmistry.py) |

## Check the format on CPU

With Python 3.11 and the standard library, run these commands in a fresh directory.

```bash
git clone https://github.com/zmdlmd/qwen3-vl-palmistry-lora.git
cd qwen3-vl-palmistry-lora
python -m unittest discover -s tests -v
python -m tools.split_palmistry_training_stages --help
```

Two tests check the fictional [conversation record](data/examples/palmistry_llava.sample.json) against its manifest and schema, then test that augmented filenames stay together. No photo, model download, API key or GPU is required.

For training and inference, supply your own permitted photos, labels and checkpoints. The [run guide](docs/workflow.md) explains the Linux environment, optional external teacher, data splits, LoRA, GRPO and inference settings. The original research assets are excluded. External annotation may transmit image data and incur fees.

## Scope and credits

This project studies model behavior and cultural language. Its historical schema includes speculative and health-related sections. It provides no evidence for medical judgments or predictions about a person's future.

Built on [2U1/Qwen-VL-Series-Finetune](https://github.com/2U1/Qwen-VL-Series-Finetune) with the Qwen3-VL family. [Apache 2.0](LICENSE) applies to the code. Review the separate terms for any weights or data you use.
