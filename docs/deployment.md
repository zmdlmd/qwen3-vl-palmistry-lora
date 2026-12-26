# Deployment Guide

This guide describes the historical strict v2 demo. See the [run guide](workflow.md) for prerequisites and [PalmGuide](https://github.com/zmdlmd/PalmGuide) for the current application.

## Default Deployment Stack

Use the following combination as the current default release:

- Base model: `Qwen3-VL-8B-Instruct`
- Report adapter: `output/palmistry_grpo_report_qwen3_vl_8b_strict_v2/checkpoint-200-clean-adapter`
- Gate classifier: `output/palmistry_gate_classifier_efficientnet_b0_v1/best.pt`
- Inference profile: `configs/palmistry/inference.strict_grpo_v2.env.example`

Why this stack:

- `strict SFT v2` is the most stable grounding-first baseline
- `strict GRPO v2` is the best current report branch for deployment
- the standalone gate classifier is a better default front-end gate than the older generative gate

Do not use `strict GRPO v3` as the default release branch yet. It is still an experimental line.

## Required Artifacts

Before deployment, confirm these files exist:

- base model directory
- `output/palmistry_grpo_report_qwen3_vl_8b_strict_v2/checkpoint-200-clean-adapter`
- `output/palmistry_gate_classifier_efficientnet_b0_v1/best.pt`

Important:

- use `checkpoint-200-clean-adapter`
- do not deploy directly from the raw `checkpoint-200`
- the clean adapter removes incompatible `.base_layer.weight` tensors from the exported adapter directory

## Recommended Runtime Behavior

The default inference path should be:

1. standalone gate classifier
2. structured palmistry analysis
3. final report generation

Expected gate behavior:

- `continue`: run the full report path
- `cautious`: keep the conservative path and allow manual continuation from the UI
- `retake`: stop and ask the user to reshoot

The standalone gate classifier also applies threshold fallback:

- low-confidence `continue` becomes `cautious`
- low-confidence `retake` becomes `cautious`

This is intentional and should remain enabled in production.

## Run locally

Use a trusted base, adapter and classifier that match the selected architecture. The repository contains example paths only. Copy the settings once, then edit the local file before running either launcher.

```bash
cp -n configs/palmistry/inference.strict_grpo_v2.env.example configs/palmistry/inference.strict_grpo_v2.env
```

Set `BASE_MODEL_PATH`, `LORA_PATH`, `GATE_CLASSIFIER_PATH`, `DEVICE` and `DEVICE_MAP`. The example profile binds Gradio to all interfaces. Set `GRADIO_SERVER_NAME=127.0.0.1` in the local file for a private demonstration. The default port is 7860.

```bash
bash scripts/palmistry/run_infer.sh /path/to/hand.png configs/palmistry/inference.strict_grpo_v2.env
bash scripts/palmistry/run_gradio.sh configs/palmistry/inference.strict_grpo_v2.env
```

Record any changes to the classifier confidence and margin thresholds before comparing runs. A fallback to the generative gate changes the comparison.

## Release Checklist

Before calling a version deployable, confirm:

- the base model path is correct
- the adapter path points to `strict_v2/checkpoint-200-clean-adapter`
- the gate classifier path is correct
- Gradio can load and answer at least one `continue` sample
- Gradio can reject at least one `retake` sample
- the JSON tabs in the UI still render correctly
- the follow-up chat appears only after a report is generated

## Known Limitations

- the model still depends on the current palmistry prompt design
- `strict GRPO v2` improves uncertainty honesty, but it is not perfect
- the current evaluation set is still derived from the same main dataset family
- a real external photo set is still needed for final generalization validation

## Later comparisons

The follow-up study included GRPO v3, GRPO v4 and SAPO v1. The [five-run holdout comparison](strict_sft_v2_grpo_v2_v3_v4_sapo_v1_holdout_comparison.md) explains why the earlier GRPO v2 configuration remained the demo choice.
