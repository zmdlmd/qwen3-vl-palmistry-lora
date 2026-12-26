![Qwen3-VL-8B 掌纹报告实验，从教师审查、微调到图像质量判断](docs/assets/repo-hero.svg)

# Qwen3-VL 掌纹报告微调

[English](README.md) · **简体中文** · [五组实验对照](docs/strict_sft_v2_grpo_v2_v3_v4_sapo_v1_holdout_comparison.md) · [运行指南](docs/workflow.md) · [新版 PalmGuide](https://github.com/zmdlmd/PalmGuide/blob/main/README.zh-CN.md)

**照片看不清时，强化学习能让模型更准确地表达不确定性吗？** 这项早期实验先让 Qwen3-VL-8B-Instruct 学习生成结构化中文标注，再比较几种报告训练方法。另一个图像分类器负责判断应该继续分析、谨慎回答还是提示重拍。

**想直接体验应用？** [新版 PalmGuide](https://github.com/zmdlmd/PalmGuide/blob/main/README.zh-CN.md#快速开始) 提供 CPU 示例、典籍检索和后来的三主线观察模型。这里保留早期的报告训练路线，包括当时的标注格式、奖励函数和实验记录。

## SFT 之后发生了什么？

[五组实验](docs/strict_sft_v2_grpo_v2_v3_v4_sapo_v1_holdout_comparison.md) 共用 **586 条留出记录**和同一套独立图像分类器。表中三列均为自动评分，分数越高，说明输出越符合对应的评分规则。

| 实验 | 与参考文本的一致性 | 不确定性表达 | 安全措辞 |
|---|---:|---:|---:|
| Strict SFT v2 | **0.4238** | 0.7390 | 0.9412 |
| Strict GRPO v2 | 0.4111 | **0.7710** | **1.0000** |
| Strict GRPO v3 | 0.2979 | 0.7607 | **1.0000** |
| Strict GRPO v4 | 0.3401 | 0.7449 | 0.9853 |
| Strict SAPO v1 | 0.3577 | 0.7676 | 0.9412 |

SFT 基线与参考文本最接近。GRPO v2 在表达不确定性时得分更高，早期演示采用了这一版。共用的图像分类流程只让 **11.6%** 的留出记录进入完整报告路径。安全措辞得满分也不能说明视觉判断完全准确，或模型在新场景下一定安全。

[评分逻辑](src/palmistry/reward_funcs_report.py) · [独立分类器与生成式判断对照](docs/gate_classifier_vs_generative_gate.md) · [实验迭代](docs/experiment_iterations.md)

## 从照片到报告

| 阶段 | 实际处理 | 相关文件 |
|---|---|---|
| 教师标注与复查 | 多模态教师生成结构化答案，再由评审模型逐条判断通过、谨慎保留或排除。 | [标注程序](src/palmistry/teacher.py) · [数据格式](data/README.md) |
| 划分数据 | 从 2,108 个文件名分组中得到 3,906 条可用记录。SFT、GRPO、留出评估分别使用 2,344、976、586 条。同组不跨分区，但不能证明不同分区完全没有同一人的照片。 | [划分代码](tools/split_palmistry_training_stages.py) · [SFT 记录](docs/sft_strict_v2_training.md) |
| 训练模型 | LoRA 先学习输出结构化 JSON，报告阶段的 GRPO 再对照结构化参考，给中文批语打分。 | [结构化奖励](src/palmistry/reward_funcs_structured.py) · [报告奖励](src/palmistry/reward_funcs_report.py) |
| 推理与展示 | EfficientNet-B0 分类器选择 `continue`、`cautious` 或 `retake`，后续流程再按状态决定输出范围。 | [推理流程](src/palmistry/pipeline.py) · [命令行](tools/infer_palmistry.py) · [Gradio](apps/gradio_palmistry.py) |

## 在 CPU 上验证样例

只需 Python 3.11 和标准库。在空目录中执行以下命令。

```bash
git clone https://github.com/zmdlmd/qwen3-vl-palmistry-lora.git
cd qwen3-vl-palmistry-lora
python -m unittest discover -s tests -v
python -m tools.split_palmistry_training_stages --help
```

两项测试分别核对[虚构对话样例](data/examples/palmistry_llava.sample.json)的清单、必填字段和增强图片的分组方式。无需提供照片、模型、API 密钥或 GPU。

实际训练和推理需要自备有权处理的照片、标签和模型文件。[运行指南](docs/workflow.md) 介绍了环境、教师调用、数据划分、LoRA、GRPO 和推理配置。仓库不包含原始研究数据或检查点。调用外部教师会传输图片，也可能产生费用。

## 使用范围与致谢

本项目研究模型行为与传统文化表述。历史数据格式保留了一些推测性内容和健康相关字段，不能据此作出医学判断或预测个人未来。

训练框架基于 [2U1/Qwen-VL-Series-Finetune](https://github.com/2U1/Qwen-VL-Series-Finetune)，使用 Qwen3-VL 系列模型。代码沿用 [Apache 2.0](LICENSE)，外部模型和数据另有各自的使用条款。
