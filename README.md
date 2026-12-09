<div align="center">

# SkillMigrator

**Beyond Domains: Reusing Web Skills via Transferable Interaction Patterns** (NeurIPS 2026)

[![Paper](https://img.shields.io/badge/Paper-2606.17645-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2606.17645v1)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![AgentScope 1.0.1](https://img.shields.io/badge/AgentScope-1.0.1-orange)](https://github.com/agentscope-ai/agentscope)
[![Playwright MCP 0.0.77](https://img.shields.io/badge/Playwright%20MCP-0.0.77-green)](https://github.com/microsoft/playwright-mcp)
[![Benchmark: WebArena](https://img.shields.io/badge/Benchmark-WebArena-4d8cd8)](https://webarena.dev/)
[![Benchmark: Mind2Web](https://img.shields.io/badge/Benchmark-Mind2Web-4d8cd8)](https://osu-nlp-group.github.io/Mind2Web/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-yellow)](LICENSE)

Shiqi He<sup>1</sup>, Yue Cui<sup>2</sup>, Feijie Wu<sup>3</sup>, Xinyu Ma<sup>4</sup>,
Jiaheng Lu<sup>5</sup>, Yaliang Li<sup>2</sup>, Bolin Ding<sup>2</sup>, Mosharaf Chowdhury<sup>1</sup>

<sup>1</sup>University of Michigan &nbsp; <sup>2</sup>Alibaba Token Hub, Alibaba Group &nbsp;
<sup>3</sup>Purdue University &nbsp; <sup>4</sup>McMaster University &nbsp;
<sup>5</sup>University of Pennsylvania

</div>

## News

- **[2026/12]** The code will be released soon. Stay tuned!
- **[2026/09]** SkillMigrator is accepted to NeurIPS 2026.
- **[2026/07]** Check out our previous work,
  [Branch-and-Browse](https://github.com/SymbioticLab/Branch-and-Browse), an
  efficient web agent with tree-structured exploration, published at ACL 2026.
- **[2026/06]** The paper is available on [arXiv](https://arxiv.org/abs/2606.17645v1).

## Overview

<p align="center">
  <img src="assets/teaser.png" alt="One TIP reused on Shopify, GitLab and Postmill" width="90%">
</p>

SkillMigrator is a web agent that learns reusable web skills and transfers
them across websites by matching layout structure rather than specific
element references, so one skill call can replace several LLM-driven
primitive actions. It:

1. stores each induced skill as a **transferable interaction pattern
   (TIP)**: the skill paired with a structural sketch of the page where it
   was induced;
2. **retrieves** TIPs from one global library by layout and text
   similarity;
3. **grounds** a retrieved TIP on the live page and executes it without LLM
   calls, falling back to a ReAct policy when no TIP fits.

Compared with state-of-the-art approaches, SkillMigrator reduces the
average LLM-action count on successful trajectories by 8–10% across both
WebArena and Mind2Web.

> [!TIP]
> Also check out our previous work on efficient web agents,
> **[Branch-and-Browse](https://github.com/SymbioticLab/Branch-and-Browse)**
> (ACL 2026). It explores websites with tree-structured reasoning, web state
> replay and a page action memory, reaching a 35.8% success rate on WebArena
> and cutting execution time by up to 40.4% relative to state-of-the-art
> methods.

## Installation

> [!NOTE]
> The code will be released soon. The installation and usage instructions
> below preview the release.

SkillMigrator requires Python 3.10+, Node.js 18+ with `npx` (for the
[Playwright MCP](https://github.com/microsoft/playwright-mcp) server that
drives Google Chrome), and an API key for
[DashScope](https://dashscope.console.aliyun.com/) or any OpenAI-compatible
endpoint (the paper uses GPT-4.1).

```bash
git clone https://github.com/SymbioticLab/SkillMigrator.git
cd SkillMigrator
conda create -n skillmigrator python=3.10 -y
conda activate skillmigrator
pip install -r requirements.txt
npx @playwright/mcp@0.0.77 --help   # fetches the Playwright MCP server once
```

## Usage

SkillMigrator induces skills from offline trajectories once, then reuses
them on new websites.

### 1. Prepare Mind2Web

```bash
python scripts/prepare_mind2web.py --out data/mind2web
```

This writes the training split and the three test splits (cross-task,
cross-website and cross-domain) to `data/mind2web/`. Each step keeps the
page observed before the action and the annotated action.

### 2. Induce skills

```bash
export OPENAI_API_KEY="your_api_key_here"
python scripts/induce.py --split train --out skills/mind2web.json \
    --llm openai --model gpt-4.1
```

Induction cuts every training trajectory into *search*, *fill-and-submit*
and *click-by-text* interactions, clusters them by operation template and
slot schema, and keeps the best-supported clusters as TIPs. An LLM then
writes each TIP: its intent, a descriptor for every slot, and the names the
slot goes by on different websites. Induction runs once, and its LLM calls
are not counted in the per-task cost.

### 3. Run on a website

```bash
export DASHSCOPE_API_KEY="your_api_key_here"
python main.py --library skills/mind2web.json \
    --start-url https://www.example.com --task "Find ..."

# The paper's backbone, through an OpenAI-compatible endpoint
export OPENAI_API_KEY="your_api_key_here"
python main.py --llm openai --model gpt-4.1 \
    --library skills/mind2web.json --start-url ... --task "..."

# Baseline: the same ReAct policy without skills
python main.py --react-only --start-url ... --task "..."
```

The first LLM call splits the task into subtasks and proposes the first
action. For each subtask the agent retrieves a TIP and, when it fits the
page, executes it without any LLM call. Otherwise the ReAct policy acts; on
the first subtask it starts from the proposed action. The agent prints each
subtask's outcome and the task's LLM-call count `N`: the first call plus
one call per action of the policy.

### 4. Evaluate on Mind2Web

```bash
python scripts/plan.py --split test_domain \
    --out results/plans/test_domain.json
python scripts/evaluate_mind2web.py --library skills/mind2web.json \
    --split test_domain --plans results/plans/test_domain.json
```

`plan.py` makes the first LLM call for each test task.
`evaluate_mind2web.py` replays the tasks offline. A skill counts only if
every action it executes matches the annotated action, and each annotated
action left to the policy costs one LLM call. The script reports the
success rate and the average LLM-call count of SkillMigrator and of the
ReAct baseline. This offline replay is a strict, browser-free proxy: the
paper evaluates Mind2Web online with an LLM judge, so absolute numbers
differ.

## Citation

If you find SkillMigrator useful in your research, please cite our paper:

```bibtex
@inproceedings{he2026skillmigrator,
  title     = {Beyond Domains: Reusing Web Skills via Transferable Interaction Patterns},
  author    = {He, Shiqi and Cui, Yue and Wu, Feijie and Ma, Xinyu and Lu, Jiaheng and Li, Yaliang and Ding, Bolin and Chowdhury, Mosharaf},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

Please also consider citing our previous work on efficient web agents,
[Branch-and-Browse](https://github.com/SymbioticLab/Branch-and-Browse):

```bibtex
@inproceedings{he2026branchandbrowse,
  title     = {Branch-and-Browse: Efficient and Controllable Web Exploration with Tree-Structured Reasoning and Action Memory},
  author    = {He, Shiqi and Cui, Yue and Ma, Xinyu and Li, Yaliang and Ding, Bolin and Chowdhury, Mosharaf},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL)},
  year      = {2026}
}
```

## Acknowledgments

We thank the authors of **[PolySkill](https://github.com/simonucl/PolySkill)**,
**[SkillWeaver](https://github.com/OSU-NLP-Group/SkillWeaver)** and
**[ASI (Agent Skill Induction)](https://github.com/zorazrw/agent-skill-induction)**
for open-sourcing their code. Their work on skill learning for web agents
inspired this research, and we compare against all three in our
experiments. SkillMigrator is built on
**[AgentScope](https://github.com/agentscope-ai/agentscope)** and the
**[Playwright MCP](https://github.com/microsoft/playwright-mcp)** server,
and is evaluated on the **[WebArena](https://webarena.dev/)** and
**[Mind2Web](https://osu-nlp-group.github.io/Mind2Web/)** benchmarks.

## License

This project is licensed under the Apache License 2.0. See the
[LICENSE](LICENSE) file for details.
