# HVAC Construction Scheduling Agent (IPR Framework)

This folder applies **Iterative Step-Level Process Refinement (IPR)** from *"Watch Every Step! LLM Agent Learning via Iterative Step-Level Process Refinement"* (Xiong et al., 2024, `arXiv:2406.11176v2`) to **HVAC construction scheduling under uncertainty**.

All new code, configs, notebooks, and outputs live strictly inside `hvac_agent/`. No files in the parent `IPR` repository are modified.

---

## 1. Problem Formulation (Input & Output)

Following Section 2 of the paper, we formulate construction scheduling as a POMDP $(\mathcal{U}, \mathcal{S}, \mathcal{A}, \mathcal{O}, \mathcal{T}, \mathcal{R})$:

* **Input to the model** ($e_{t-1}$):
  * System prompt defining the 12 HVAC scheduling actions (`instruct_crew`, `check`, `inspect`, `call`, `talk_to`, `update_program`, `request`, `measure`, `wait`, `adjust`, `test`, `order`).
  * Task instruction $u$ (activity, calendar, planned finish day, float days, previous/next activities, supplier calendar) + site observation $o_0$.
  * Historical trajectory $(a_1, o_1, \dots, a_{t-1}, o_{t-1})$ including unexpected site disruptions (e.g., delayed deliveries, safety holds, trade clashes).
* **Output of the model** ($a_t$, repeated for the next $k$ actions, default $k=4$, user-configurable):
  ```text
  Thought: <step-by-step reasoning under current site uncertainty>
  Action: <action_type>[<specific scheduling/crew/procurement details>]
  ```

---

## 2. How Accuracy & Rewards Are Measured (Matching the Paper)

Every model (local ICL, GPT-5.4 / GPT-5.5, SFT, and IPR iterations) is evaluated under **identical testing settings** (`configs/config.yaml`: one-shot ReAct prompt, `temperature=0.0`, same `hvac_test.jsonl` split, same next-$k$ window starting at the first disruption step):

1. **Average Outcome Reward** *(Paper §4.1, Table 2)*: Mean trajectory reward $r_o(u, e_n) \in [0, 1]$ over the $k$-step horizon, combining mean step reward with format/sequence consistency.
2. **Average Step Reward** *(Paper §5.4, Fig. 4)*: Mean dense step reward $r_s(s_t, a_t) \in [0, 1]$ across all predicted steps:
   $$r_s(s_t, a_t) = 0.50 \cdot \mathbb{1}[\text{action\_type match}] + 0.35 \cdot \text{CosSim}(\text{args}_{\text{pred}}, \text{args}_{\text{gold}}) + 0.15 \cdot \mathbb{1}[\text{ReAct format valid}]$$
   *(On known error steps where `gold_step_reward == 0.0`, copying the erroneous action is penalized.)*
3. **Step Reward Estimation Accuracy** *(Paper §5.3, Fig. 3)*: Ratio of contrastive pairs whose Monte Carlo step-reward ordering matches the ground-truth `step_rewards` ordering.
4. **Action-Type Accuracy & Semantic Similarity**: Exact match on the 12 action types and cosine similarity on action arguments.

---

## 3. Setting Up API Keys Safely

1. Copy the template:
   ```bash
   cp hvac_agent/.env.example hvac_agent/.env
   ```
2. Edit `hvac_agent/.env` and paste your OpenAI key:
   ```env
   OPENAI_API_KEY=sk-...
   ```
3. `.env` is listed in `hvac_agent/.gitignore` so your key is **never** committed to git. `src/models/backends.py` loads it automatically via `python-dotenv`. Only `gpt-5.4` and `gpt-5.5` are enabled (GPT-4 models are explicitly blocked).

---

## 4. Step-by-Step Pipeline

You can run each stage either via **CLI scripts** (`scripts/`) or interactively via **Jupyter notebooks** (`notebooks/`):

### Stage 0 — ICL Base Model Selection
Evaluate all 4 local models (`qwen2.5-3b-instruct`, `qwen2.5-7b-instruct`, `llama-3.2-3b-instruct`, `mistral-7b-instruct`) plus `gpt-5.4` / `gpt-5.5`:
```bash
python hvac_agent/scripts/01_eval_icl.py --k-actions 4 --split test
```
Pick the highest-accuracy open-source model and set `models.selected_base_model` in `configs/config.yaml`.

### Stage 1 — Supervised Fine-Tuning (SFT)
Train on positive expert trajectories (`reward == 1.0`, `reward_type == "positive"`):
```bash
python hvac_agent/scripts/02_train_sft.py
```

### Stage 2 — Monte Carlo Step-Reward & Contrastive Pair Construction
Sample $N=5$ continuations with the fixed SFT scorer (`temperature=1.0`) and filter step errors by margin $\tau$:
```bash
python hvac_agent/scripts/03_build_ipr_data.py \
  --policy-adapter hvac_agent/outputs/sft/qwen2.5-7b-instruct/final \
  --scorer-adapter hvac_agent/outputs/sft/qwen2.5-7b-instruct/final \
  --iteration 1
```

### Stage 3 — IPR Mixture Trajectory Optimization
Optimize $\mathcal{L} = \mathcal{L}_{\text{o-DPO}} + \mathcal{L}_{\text{s-DPO}} + \mathcal{L}_{\text{SFT}}$ (Eq. 10) for up to 4 iterations:
```bash
python hvac_agent/scripts/04_train_ipr.py \
  --prev-adapter hvac_agent/outputs/sft/qwen2.5-7b-instruct/final \
  --pairs-path hvac_agent/outputs/ipr_data/iter_1_pairs.jsonl \
  --iteration 1
```

### Stage 4 — Loss Curves, Comparison Charts & Compute/Cost Reports
```bash
python hvac_agent/scripts/05_plot_results.py
```
Every run automatically logs wall-clock time, **GPU hours**, peak VRAM, API tokens, and **estimated USD cost** to `outputs/*/*_compute.json` and per-step loss to `*_loss.jsonl`.

---

## 5. Future Integrations

* **Oracle Primavera P6**: `src/integrations/p6_adapter.py` maps HVAC trajectories and predicted next-$k$ recovery actions to a P6-ready JSON/XER activity schema (`task_code`, `calendar_name`, `planned_duration_days`, `total_float_days`, `predicted_next_k_actions`).
* **Schedule Gantt Visualization**: `src/visualization/gantt.py` renders planned vs. float vs. recovered schedule bars.
