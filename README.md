# Navigating the Alignment-Calibration Trade-off: A Pareto-Superior Frontier via Model Merging

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.17426"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.17426-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.17426](https://arxiv.org/abs/2510.17426) |
|:---|:---|
| **Domain** | Large Language Models / Alignment / Calibration / Model Merging |
| **TL;DR** | The paper shows that instruction tuning can badly damage calibration, and that simple post-hoc merging between base and instruction-tuned checkpoints can recover calibration while improving or preserving task accuracy. |

## Summary

The paper reframes the alignment tax as a joint capability and calibration problem. Across Gemma-3 and Qwen2.5 models, instruction tuning often leaves benchmark accuracy mixed but increases Expected Calibration Error by a large margin, making models overconfident. The authors create intermediate checkpoints between each base model and its instruction-tuned counterpart using model merging, primarily SLERP, and evaluate the resulting capability-calibration frontier. They find intermediate models that Pareto-dominate the instruction-tuned parent, especially at larger model scales.

## Problem

How can an open-weight language model be improved after alignment so that it is both capable and reliable? The benchmark asks whether a candidate system can improve task performance on challenging reasoning and instruction-following evaluations while avoiding the common failure mode where aligned models become overconfident and poorly calibrated.

The problem is not just to maximize accuracy. A successful system must preserve or recover probabilistic reliability: when the model assigns high confidence to an answer, that confidence should correspond to the observed chance of being correct. The evaluation therefore treats calibration as a first-class constraint alongside benchmark accuracy.

## The paper's method

The paper argues that the alignment tax is not only a drop in task accuracy; it is also a severe calibration cost. Instruction-tuned models often become much more confident without a matching increase in correctness. The paper's main contribution is showing that this capability-calibration trade-off can be navigated with post-hoc model merging between a pre-trained model and its instruction-tuned counterpart.

## Key results of the paper

- On MMLU-Pro, instruction tuning substantially worsens ECE across all reported models; for example, Gemma-3-12B changes from 0.02 ECE as a base model to 0.53 ECE as an instruction-tuned model.
- Intermediate merged checkpoints can exceed both parent models on accuracy while lowering ECE relative to the instruction-tuned checkpoint.
- The effect is reported across MMLU-Pro, GPQA, BBH, MATH Level 5, IFEval, NoveltyBench, and SimBench, with robustness checks using SLERP, linear interpolation, and DARE-TIES.

## Run it

```bash
pip install sciworld
sw research 2510.17426 --mode innovate --agent claude-code
sw evaluate 2510.17426
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

