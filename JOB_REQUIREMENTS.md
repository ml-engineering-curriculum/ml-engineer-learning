# Job Requirements — Machine Learning Engineer

**Role level:** 20 (build altitude, mid-career)
**Track:** `ml-engineer-learning`
**Research window:** 2026-09-02 → 2026-12-01 (last 90 days)
**Today:** 2026-12-01

This file documents the requirements catalog for the Machine Learning Engineer curriculum. Raw normalized data lives in [`.aicg/job-requirements.json`](.aicg/job-requirements.json); the current curriculum plan lives in [`.aicg/curriculum-plan.json`](.aicg/curriculum-plan.json); the proposed additive delta for this cycle lives in [`.aicg/curriculum-plan-delta.json`](.aicg/curriculum-plan-delta.json).

## Status — 30-posting refresh, zero curriculum additions (fourth consecutive cycle)

The 2026-12 cycle sampled **30 URL-verified live postings** (window 2026-09-02 → 2026-12-01). All 38 postings from the 2026-11 cycle were re-verified via WebFetch on 2026-12-01 — **27 are still live, 11 are no longer in-window** (8 Greenhouse-redirect-to-parent with requisition removed, 2 SmartRecruiters "job has expired" banners, 1 HTTP 404). **3 new postings** were added from Greenhouse / SmartRecruiters searches targeting new 2026-11 requisitions (post-050 Twilio, post-052 Together AI, post-053 Eve), bringing the total to 30 — above the ≥25 minimum.

Applying the continuity-bias rule strictly:

- Every existing module carries ≥0.20 posting-frequency support; the top five sit at 0.50–0.97.
- No emerging theme clears BOTH the ≥3-postings AND ≥0.30-frequency gates under the strict methodology consistent with prior cycles.
- **Curriculum delta this cycle: zero additions.** See [`.aicg/curriculum-plan-delta.json`](.aicg/curriculum-plan-delta.json) — `modules`, `exercises`, and `projects` are all empty arrays.

The signal that materially moved **UP again** is **"agentic AI" as a generic qualification** — counted loosely (any mention of "agent systems", "tool use", "agentic AI", "agent architectures", "deconstruct complex tasks" beyond specific named frameworks), it reaches **0.47** across 14 postings (UP from 0.37 in 2026-11). Under the strict methodology that counted only specific named frameworks (LangChain / LangGraph / AutoGen / MCP by name), the count is **0.13** — essentially stable (0.11 prior cycle, within noise). The loose definition has now cleared the 0.30 threshold for **two consecutive cycles**. The right incremental action under the WIDEN-not-add rule is to **edit the existing [`mod-105` lesson 10 `llm-vocab-and-delegation-map`](lessons/mod-105-deep-learning-fundamentals/10-transformer-llms-and-when-to-delegate.md) and [`mod-110` lesson 06 `build-vs-buy-and-delegation`](lessons/mod-110-ml-systems-design/06-build-vs-buy-and-delegation.md)** to reference contemporary agent systems (MCP, tool use, agent harnesses, LangChain / LangGraph) by name in a next-cycle lesson-content edit. **That is NOT a new module/exercise/project — it is an edit to existing content — so this cycle's curriculum-plan-delta remains empty.**

## Methodology

1. Two parallel research passes on 2026-12-01: one re-verified every URL from the 2026-11 cycle, the other searched Greenhouse (`job-boards.greenhouse.io`) and SmartRecruiters (`jobs.smartrecruiters.com`) for new 2026-11 requisitions matching the strict title filter (`Machine Learning Engineer`, `ML Engineer`, `Deep Learning Engineer`, `Model Training Engineer`, plus clear-match variants like `AI/ML Engineer`). Senior / Staff / Principal / Lead / Director / Head titles and specialist-track variants (ML Platform, MLOps, Applied Scientist, Research Scientist, pure Data Scientist, LLM Application Engineer, NLP Engineer, Fine-Tuning Engineer, RAG Engineer, Agent Engineer) were excluded. Five fresh-find candidates were dropped under the filters: Goodfire "Member of Technical Staff (Engineer)" (frontier-lab senior-equivalent nomenclature — excluded for consistency with post-022 Exadel's 2026-11 drop), RoboForce "Machine Learning Engineer Intern, AI & Robotics" (intern exclusion), CERN "Machine Learning Engineer" (SmartRecruiters expired banner), Syngenta Group "Machine Learning Engineer" (SmartRecruiters expired banner), Quidient "Staff Deep Learning Engineer" (Staff exclusion).
2. Each posting was verified live via WebFetch (HTTP 200 + posting body present) before inclusion. Candidates that returned 404/410, filled-position redirects, "job has expired" banners, or bot-blocked bodies were dropped — not fabricated.
3. Frequencies were computed against the 30-posting evidence base using explicit textual mentions in the required or preferred sections. The 'agentic AI generics' bucket was tracked separately from the strict 'named agentic framework' count to make the methodology transparent.
4. Each requirement was re-checked against the frequency table and the continuity-bias gate. Only requirements below the level-20 threshold were left in `covered-at-higher-level` or `covered-at-peer`.
5. Authoritative references from prior cycles (AWS/GCP/Azure ML certifications, *Designing ML Systems*, *ML Engineering* by Burkov, Google *Rules of ML*, MLOps community references, PyTorch/scikit-learn/MLflow docs) are preserved as depth citations.

Lever (`jobs.lever.co`) and Ashby (`jobs.ashbyhq.com`) remain unavailable to WebFetch for the **fourth consecutive cycle** — Lever returns HTTP 404 on tested org slugs, Ashby returns header-only stubs with no qualifications body. The 30-posting evidence base cleared the posting minimum without them. See `research_status.needs_research_note` in [`.aicg/job-requirements.json`](.aicg/job-requirements.json) for the retry plan (next cycle should attempt a browser-capable fetcher).

## Requirement themes → curriculum ownership

`Freq` is the fraction of the 30 in-window postings that cite the requirement in required or preferred sections. Continuity-bias threshold is 0.30.

| # | Theme | Freq | Owner role | Coverage |
|---|---|---|---|---|
| 1 | Math, statistics, optimization foundations | 0.20 | `ml-engineer` (this) | [`mod-101-ml-foundations`](lessons/mod-101-ml-foundations) |
| 2 | Python + ML toolchain (NumPy, Pandas, scikit-learn, Jupyter) | 0.97 | `ml-engineer` | [`mod-102-python-ml-toolchain`](lessons/mod-102-python-ml-toolchain) |
| 3 | Data engineering for ML (cleaning, feature engineering, SQL, validation) | 0.50 | `ml-engineer` | [`mod-103-data-engineering-for-ml`](lessons/mod-103-data-engineering-for-ml) |
| 4 | Classical ML modeling (regression, trees, ensembles, model selection) | 0.27 | `ml-engineer` | [`mod-104-classical-ml-modeling`](lessons/mod-104-classical-ml-modeling) |
| 5 | Deep learning fundamentals (PyTorch, CNN, RNN, Transformer encoder) | 0.80 | `ml-engineer` | [`mod-105-deep-learning-fundamentals`](lessons/mod-105-deep-learning-fundamentals) |
| 6 | Experiment tracking + reproducibility (MLflow / W&B) | 0.30 | `ml-engineer` | [`mod-106-experiment-tracking-reproducibility`](lessons/mod-106-experiment-tracking-reproducibility) |
| 7 | Model evaluation & validation (metrics, k-fold, baselines, error analysis) | 0.33 | `ml-engineer` | [`mod-107-model-evaluation-validation`](lessons/mod-107-model-evaluation-validation) |
| 8 | Model packaging + deployment (FastAPI, Docker, batch/online inference) | 0.70 | `ml-engineer` | [`mod-108-model-deployment-serving`](lessons/mod-108-model-deployment-serving) |
| 9 | ML-specific monitoring (data/concept drift, retraining triggers) | 0.23 | `ml-engineer` | [`mod-109-ml-monitoring-drift`](lessons/mod-109-ml-monitoring-drift) |
| 10 | ML systems design (training/serving skew, A/B testing, retraining cadence) | 0.53 | `ml-engineer` | [`mod-110-ml-systems-design`](lessons/mod-110-ml-systems-design) |
| 11 | LLM / transformer awareness (light touch — vocabulary, when to delegate) | 0.60 | `ml-engineer` (delegation only) → peer specialists for depth | [`mod-105` lesson 10](lessons/mod-105-deep-learning-fundamentals/10-transformer-llms-and-when-to-delegate.md) + [`mod-110` lesson 06](lessons/mod-110-ml-systems-design/06-build-vs-buy-and-delegation.md); depth at `llm-application-developer`, `rag-engineer`, `nlp-engineer`, `fine-tuning-engineer` |
| 12 | Git / Linux / project hygiene | 0.30 | `ai-infra-junior-engineer-learning` (level 10) | Prerequisite; listed in [`PREREQUISITES.md`](PREREQUISITES.md); not re-taught |
| 13 | Cloud fundamentals + Kubernetes deployment | 0.43 | `ai-infra-engineer-learning` (level 20, peer) | Link-out to that curriculum; this track touches cloud only where required to deploy a model |
| 14 | Distributed training (DDP/FSDP/DeepSpeed/Ray, multi-node GPU clusters) | 0.17 | `training-pipeline-engineer-learning` (level 35) | Out of scope at level 20. Below threshold. Linked out. Named-framework signal (DDP/FSDP/DeepSpeed/Ray by name) remains at 3 postings (post-014, 034, 036); same three posts as 2026-11. |
| 15 | Self-service ML platform engineering (feature stores, multi-tenant compute) | 0.03 | `ai-infra-ml-platform-learning` (level 30) | Below threshold. ML Engineer is a customer of these platforms, not their builder. Linked out. |
| 16 | ML/AI security depth (data poisoning, model extraction, adversarial inputs, agent security) | 0.20 | `ai-infra-security-learning` (level 35) | Below threshold. Surfaced as awareness in [`mod-110`](lessons/mod-110-ml-systems-design). |

### Emerging themes (below the continuity-bias gate — no action this cycle)

| # | Theme | Freq | Prior cycle | Disposition |
|---|---|---|---|---|
| E1 | Agentic AI / agent systems / tool-use generics (loose — any mention beyond specific named frameworks) | 0.47 | 0.37 | **Primary watchlist item — strongest-climbing signal, now two consecutive cycles above the loose-definition gate.** Fourteen postings reference agents at some level; six of those are REQUIRED mentions (post-014 10a Labs 'agentic AI fundamentals, Model Context Protocol, agent benchmarks', post-039 Glean 'agent systems', post-040 Scale AI 'Agentic AI', post-045 Rackner 'agentic-AI capabilities and multi-step AI workflows', post-050 Twilio 'AI-assisted dev tools (agents for code generation, review, debugging)', post-053 Eve 'deconstruct complex tasks into manageable steps'). Level-20 obligation remains conversant-level vocabulary and knowing when to delegate — depth belongs to [`llm-application-developer-learning`](https://github.com/ai-infra-curriculum/llm-application-developer-learning) (level 25). **Action now triggered**: next-cycle ops job should UPDATE the existing [`mod-105` lesson 10 `llm-vocab-and-delegation-map`](lessons/mod-105-deep-learning-fundamentals/10-transformer-llms-and-when-to-delegate.md) and [`mod-110` lesson 06 `build-vs-buy-and-delegation`](lessons/mod-110-ml-systems-design/06-build-vs-buy-and-delegation.md) to reference contemporary agent systems (MCP, tool use, agent harnesses, LangChain/LangGraph) by name — this is a content EDIT, NOT a new module. |
| E2 | Agentic / orchestration frameworks (LangChain, LangGraph, AutoGen, MCP — strict named count) | 0.13 | 0.11 | Watchlist (slight uptick, within sample noise). Strict count is below gate across four observed cycles (2026-08: 0.13, 2026-10: 0.13, 2026-11: 0.11, 2026-12: 0.13). All four mentions are either in REQUIRED listings as part of a broader 'LLM frameworks' bullet (post-014 10a Labs MCP, post-043 Loka LangChain/LangGraph) or preferred (post-028 CapTech, post-029 Vosker). Peer-owned by `llm-application-developer-learning`. |
| E3 | AI-assisted developer tools (Claude Code, Cursor, Codex, Copilot) | 0.03 | 0.05 | Watchlist (down further). Affirm's prior REQUIRED mention expired this cycle, and Pinterest's prior preferred mention also expired. Only one in-sample mention survives: Twilio's REQUIRED bullet "Fluency with AI-assisted dev tools (e.g. agents for code generation, review, debugging)". Qualitatively notable that the surviving instance is REQUIRED (not preferred), but with only one distinct employer the quantitative gate is unmet. If REQUIRED mentions reach ≥3 distinct employers next cycle, add as a single exercise in [`mod-102-python-ml-toolchain`](lessons/mod-102-python-ml-toolchain), not a new module. |
| E4 | Sub-second / hardware-aware inference (TensorRT / Triton / vLLM / ONNX / edge GPU) | 0.13 | 0.16 | Watchlist (down slightly). Composition shifted: post-002 Torc CUDA/Jetson and post-037 Intuitive TensorRT mentions expired; replaced by post-052 Together AI's inference-specialist preferred stack (vLLM / TensorRT-LLM / speculative decoding / CUDA-Triton). Already incrementally covered by [`mod-108` lesson 10 `load-testing-and-tuning`](lessons/mod-108-model-deployment-serving/10-load-testing-and-tuning.md). If this crosses 0.30 in a future cycle, the right increment is an exercise added to [`mod-108`](lessons/mod-108-model-deployment-serving) — NOT a new module. |
| E5 | Robotics ML — reinforcement / imitation learning + sim-to-real (Isaac Sim, MuJoCo, Gazebo) | 0.10 | 0.11 | Specialist vertical (stable at ~0.10–0.13 across three consecutive cycles). Three postings this cycle: Path Robotics RL (carryover), Scale AI Public Sector (carryover — deep RL REQUIRED), Skild AI (carryover — Isaac Sim/Gazebo). Third consecutive cycle at this level — flag for curriculum ops to decide whether a `robotics-ml-engineer` track should be scoped (the signal is stable and genuinely cross-industry). |
| E6 | LLM pretraining / SFT / RLHF / RLAIF / LoRA / reward modeling | 0.10 | 0.08 | [`fine-tuning-engineer-learning`](https://github.com/ai-infra-curriculum/fine-tuning-engineer-learning) territory (stable across four observed cycles). Not level-20. No change. |

## Posting evidence

The 30 postings sampled this cycle. Full quotes and per-requirement `evidence_post_ids` live in [`.aicg/job-requirements.json`](.aicg/job-requirements.json).

| ID | Source | Employer | Title | Location | URL |
|---|---|---|---|---|---|
| post-006 | carryover | TeleTracking Technologies | Machine Learning Engineer III | Pittsburgh, PA | [job-boards.greenhouse.io/teletrackingtechnologiesinc/jobs/5207632008](https://job-boards.greenhouse.io/teletrackingtechnologiesinc/jobs/5207632008) |
| post-007 | carryover | RZR Global | Machine Learning Engineer - L3 | Bengaluru | [job-boards.greenhouse.io/rzr/jobs/4241380009](https://job-boards.greenhouse.io/rzr/jobs/4241380009) |
| post-009 | carryover | Path Robotics | Machine Learning Engineer, Robot Learning | Columbus, OH | [job-boards.greenhouse.io/pathrobotics/jobs/8116143002](https://job-boards.greenhouse.io/pathrobotics/jobs/8116143002) |
| post-014 | carryover | 10a Labs | Machine Learning Engineer | Remote | [job-boards.greenhouse.io/10alabs/jobs/4273194009](https://job-boards.greenhouse.io/10alabs/jobs/4273194009) |
| post-015 | carryover | CaseGuard | Machine Learning Engineer - Computer Vision | Arlington, VA | [job-boards.greenhouse.io/caseguard/jobs/5120675008](https://job-boards.greenhouse.io/caseguard/jobs/5120675008) |
| post-016 | carryover | Interwell Health | Machine Learning Engineer | Remote US | [job-boards.greenhouse.io/interwellhealth/jobs/5136653008](https://job-boards.greenhouse.io/interwellhealth/jobs/5136653008) |
| post-019 | carryover | Point72 | Machine Learning Engineer, GenAI Technology | New York, NY | [job-boards.greenhouse.io/point72/jobs/8651402002](https://job-boards.greenhouse.io/point72/jobs/8651402002) |
| post-020 | carryover | Avride | Machine Learning Engineer | Austin, TX | [job-boards.greenhouse.io/avride/jobs/4013230009](https://job-boards.greenhouse.io/avride/jobs/4013230009) |
| post-023 | carryover | NCS | Machine Learning Engineer | Singapore | [jobs.smartrecruiters.com/NCS3/6000000001170210](https://jobs.smartrecruiters.com/NCS3/6000000001170210--eg-machine-learning-engineer) |
| post-024 | carryover | ProSidian Consulting | Machine Learning Engineer | Alexandria, VA | [jobs.smartrecruiters.com/prosidianconsulting/744000119029477](https://jobs.smartrecruiters.com/prosidianconsulting/744000119029477-machine-learning-engineer) |
| post-027 | carryover | HeartVista | Machine Learning Engineer | Palo Alto, CA | [jobs.smartrecruiters.com/HeartVista/743999717950865](https://jobs.smartrecruiters.com/HeartVista/743999717950865-machine-learning-engineer) |
| post-028 | carryover | CapTech Consulting | Machine Learning / Data Science Engineer | Philadelphia, PA | [jobs.smartrecruiters.com/CapTechConsulting/744000115233237](https://jobs.smartrecruiters.com/CapTechConsulting/744000115233237-machine-learning-data-science-engineer-) |
| post-029 | carryover | Vosker (Defendec / Reconeyez) | Machine Learning Engineer | Tallinn, Estonia | [jobs.smartrecruiters.com/Vosker/744000132358110](https://jobs.smartrecruiters.com/Vosker/744000132358110-machine-learning-engineer-defendec-reconeyez) |
| post-031 | carryover | Bosch Group | AI/ML Engineer | Cluj, Romania | [jobs.smartrecruiters.com/BoschGroup/744000140212639](https://jobs.smartrecruiters.com/BoschGroup/744000140212639-ai-ml-engineer) |
| post-032 | carryover | ASOS | Machine Learning Engineer | London, UK | [jobs.smartrecruiters.com/ASOS/744000138330460](https://jobs.smartrecruiters.com/ASOS/744000138330460-machine-learning-engineer) |
| post-034 | carryover | May Mobility | Machine Learning Engineer II — Training Infrastructure | Remote US | [job-boards.greenhouse.io/maymobility/jobs/8580411002](https://job-boards.greenhouse.io/maymobility/jobs/8580411002) |
| post-035 | carryover | True Anomaly | Machine Learning Engineer (II-III), Space Agentic AI | Denver, CO / Long Beach, CA / DC | [job-boards.greenhouse.io/trueanomalyinc/jobs/5138856007](https://job-boards.greenhouse.io/trueanomalyinc/jobs/5138856007) |
| post-036 | carryover | Lila Sciences | Machine Learning Engineer, Physical Sciences AI | Cambridge, MA / San Francisco | [job-boards.greenhouse.io/lilasciences/jobs/4116513009](https://job-boards.greenhouse.io/lilasciences/jobs/4116513009) |
| post-039 | carryover | Glean | Machine Learning Engineer, Assistant Quality | Mountain View, CA | [job-boards.greenhouse.io/gleanwork/jobs/4711484005](https://job-boards.greenhouse.io/gleanwork/jobs/4711484005) |
| post-040 | carryover | Scale AI | Machine Learning Engineer, Public Sector | Denver / Honolulu / DC | [job-boards.greenhouse.io/scaleai/jobs/4631848005](https://job-boards.greenhouse.io/scaleai/jobs/4631848005) |
| post-041 | carryover | PatternAI | Machine Learning Engineer | San Mateo, CA | [jobs.smartrecruiters.com/patternai/743999808217169](https://jobs.smartrecruiters.com/patternai/743999808217169-machine-learning-engineer) |
| post-042 | carryover | CoVar | Machine Learning Engineer | Durham, NC | [job-boards.greenhouse.io/covar/jobs/5097883007](https://job-boards.greenhouse.io/covar/jobs/5097883007) |
| post-043 | carryover | Loka, Inc. | Machine Learning Engineer | LatAm / N. Macedonia / Portugal / Serbia | [job-boards.greenhouse.io/lokainc/jobs/4097610007](https://job-boards.greenhouse.io/lokainc/jobs/4097610007) |
| post-045 | carryover | Rackner | AI/ML Engineer — GenAI Mission Systems | Remote US (onsite Laurel, MD occasional) | [job-boards.greenhouse.io/rackner/jobs/4717776005](https://job-boards.greenhouse.io/rackner/jobs/4717776005) |
| post-046 | carryover | Bosch Group (Robert Bosch LLC) | Deep Learning Engineer II (Multiple) | Pittsburgh, PA | [jobs.smartrecruiters.com/BoschGroup/744000126551708](https://jobs.smartrecruiters.com/BoschGroup/744000126551708-deep-learning-engineer-ii-multiple-positions-ref286216i-) |
| post-047 | carryover | ServiceNow / Moveworks | ML Engineer, GAI Search Platform — Moveworks | Mountain View, CA | [jobs.smartrecruiters.com/ServiceNow/744000125181170](https://jobs.smartrecruiters.com/ServiceNow/744000125181170-machine-learning-engineer-gai-search-platform-moveworks) |
| post-048 | carryover | Skild AI | Computer Vision AI & ML Engineer | San Mateo, CA | [job-boards.greenhouse.io/skildai-careers/jobs/5239930008](https://job-boards.greenhouse.io/skildai-careers/jobs/5239930008) |
| post-050 | new | Twilio | Machine Learning Engineer 2 (Customer Memory) | Remote US | [job-boards.greenhouse.io/twilio/jobs/8240487](https://job-boards.greenhouse.io/twilio/jobs/8240487) |
| post-052 | new | Together AI | Machine Learning Engineer - Inference | San Francisco | [job-boards.greenhouse.io/togetherai/jobs/4385540007](https://job-boards.greenhouse.io/togetherai/jobs/4385540007) |
| post-053 | new | Eve | Machine Learning Engineer | San Francisco / San Mateo (hybrid) | [job-boards.greenhouse.io/eve/jobs/4204170009](https://job-boards.greenhouse.io/eve/jobs/4204170009) |

### Prior-cycle postings dropped this cycle

Full reasons live in `diff_vs_prior_cycle.dropped_postings` in [`.aicg/job-requirements.json`](.aicg/job-requirements.json):

- `post-002` Torc Robotics (App Engine) — Greenhouse redirect to parent, requisition absent
- `post-003` Torc Robotics (Learned Planning RL) — Greenhouse 302 redirect to parent, requisition absent
- `post-008` Affirm (Underwriting ML) — Greenhouse redirect to parent, requisition absent (this was the prior cycle's REQUIRED mention of AI coding tools — loss drops E3 freq from 0.05 → 0.03)
- `post-012` CLEAR — Greenhouse redirect to parent, requisition absent
- `post-017` May Mobility (Perf Evaluation) — Greenhouse redirect to parent, requisition absent
- `post-018` Pinterest (Responsible AI) — Greenhouse 302 redirect to Pinterest careers site, requisition absent
- `post-033` StackAdapt — Greenhouse redirect to parent, requisition absent
- `post-037` Intuitive Surgical — SmartRecruiters "Sorry, this job has expired"
- `post-038` Reddit (Ads) — Greenhouse redirect to parent, requisition absent
- `post-044` AI Squared — HTTP 404 Not Found
- `post-049` EVB — SmartRecruiters "Sorry, this job has expired"

### Fresh-find candidates excluded under filters

- Goodfire "Member of Technical Staff (Engineer)" — dropped under strict title filter (frontier-lab senior-equivalent nomenclature; consistent with post-022 Exadel's drop in 2026-11)
- RoboForce "Machine Learning Engineer Intern, AI & Robotics" — dropped under intern exclusion
- CERN "Machine Learning Engineer (IT-CD-2026-239-GRAE)" — SmartRecruiters expired banner
- Syngenta Group "Machine Learning Engineer" — SmartRecruiters expired banner
- Quidient "Staff Deep Learning Engineer" — dropped under Staff exclusion

## Ownership map — quick reference

- **ML Engineer (this track, level 20)** owns the build-altitude foundation: data → feature engineering → model → evaluation → deploy → monitor → iterate.
- **Senior / Staff / Principal ML Engineer** (levels 30 / 40 / 48) inherit this curriculum and add depth, architecture, and leadership framing.
- **AI Infrastructure Engineer** (level 20, peer) owns Docker, Kubernetes, cloud, CI/CD plumbing.
- **AI Infrastructure MLOps Engineer** (`ai-infra-mlops-learning`) owns deep MLOps automation (Kubeflow / Argo / Airflow orchestration engineering beyond "use it correctly").
- **AI Infrastructure ML Platform Engineer** (level 30) owns self-service platforms — feature stores, managed-service depth (SageMaker / Vertex AI / Azure ML).
- **Training Pipeline Engineer** (level 35) owns distributed training infrastructure (DDP / FSDP / DeepSpeed / Ray).
- **Model Evaluation Engineer / AI Evaluation Engineer** own evaluation engineering depth (LLM-as-judge, DeepEval-style production eval tooling).
- **NLP / RAG / LLM Application / Fine-Tuning / Applied AI Engineers** own their respective specializations, including agentic frameworks (LangChain / LangGraph / AutoGen / MCP).
- **AI Infrastructure Security Engineer** (level 35) owns ML/AI security depth.
- **AI Governance Analyst** owns governance and compliance depth.

## Diff vs 2026-11 cycle

| Signal | 2026-11 (38 posts) | 2026-12 (30 posts) | Direction |
|---|---|---|---|
| Python + ML toolchain | 0.95 | 0.97 | stable (near-universal) |
| Deep learning fundamentals | 0.76 | 0.80 | stable (↑ slightly) |
| Model deployment | 0.68 | 0.70 | stable |
| LLM / transformer awareness (broad) | 0.50 | 0.60 | ↑ (partly driven by agentic-AI generics) |
| ML systems design | 0.55 | 0.53 | stable |
| Data engineering | 0.58 | 0.50 | stable (small ↓) |
| Cloud + K8s | 0.37 | 0.43 | ↑ (consultancy / public-sector mix) |
| Model evaluation | 0.34 | 0.33 | stable |
| Experiment tracking | 0.32 | 0.30 | stable (on gate) |
| Git / Linux prerequisite | 0.29 | 0.30 | stable |
| Classical ML modeling | 0.29 | 0.27 | stable |
| ML monitoring | 0.29 | 0.23 | stable (small ↓) |
| Math/stats foundations | 0.21 | 0.20 | stable |
| ML/AI security depth | 0.18 | 0.20 | stable |
| Distributed training (general) | 0.18 | 0.17 | stable |
| **Emerging — agentic AI generics (loose)** | 0.37 | 0.47 | **↑↑ CLIMBING — now two consecutive cycles above 0.30 gate** |
| **Emerging — agentic frameworks (strict, named)** | 0.11 | 0.13 | stable (sample noise) |
| **Emerging — AI coding tools** | 0.05 | 0.03 | ↓ (Affirm REQUIRED expired; Twilio REQUIRED is new) |
| **Emerging — low-latency inference** | 0.16 | 0.13 | stable (composition shift) |
| **Emerging — robotics RL / sim-to-real** | 0.11 | 0.10 | stable (3rd consecutive cycle) |
| **Emerging — LLM post-training** | 0.08 | 0.10 | stable |

Most frequencies are stable within normal sample noise given the smaller 30-posting base. The one signal worth watching is the broad "agentic AI generics" bucket climbing from 0.37 to 0.47 — clearly above the loose-definition gate for two consecutive cycles. Under the WIDEN-not-add rule the appropriate response is to update the existing delegation-map lesson content to name current agent systems, not to add a module.

## Conclusion

The 30-posting evidence base validates the existing 10-module / 3-project curriculum without gaps. Fourth consecutive zero-additions cycle. No emerging theme clears both the ≥3-postings and ≥0.30-frequency gates under the strict methodology consistent with prior cycles. The loose-definition agentic-AI generics signal at 0.47 is correctly handled by WIDENING the existing delegation-map coverage path — mod-105 lesson 10 and mod-110 lesson 06 — in a next-cycle lesson-content edit. That edit is NOT a new module/exercise/project and is not in scope for this cycle's additive proposal.

<!-- needs-research: next cycle, (1) retry Lever (jobs.lever.co) and Ashby (jobs.ashbyhq.com) with a browser-capable fetcher — four consecutive cycles blocked is a persistent harness gap that is affecting coverage breadth, (2) ESCALATE the agentic-AI-generic WIDEN action — the loose-definition count has climbed 0.37 → 0.47 across two consecutive cycles while the strict named-framework count stays at 0.11–0.13; next cycle's ops job should EDIT lessons/mod-105-deep-learning-fundamentals/10-transformer-llms-and-when-to-delegate.md and lessons/mod-110-ml-systems-design/06-build-vs-buy-and-delegation.md to name LangChain / LangGraph / MCP / AutoGen / tool-use harnesses explicitly, and link out to llm-application-developer-learning for depth; do NOT add a new module, (3) re-check the 'AI coding tools as REQUIRED' trend — Twilio's Machine Learning Engineer 2 is the only in-sample REQUIRED instance (Affirm's prior REQUIRED mention expired); if ≥3 distinct employers REQUIRE it next cycle, add a single exercise in mod-102-python-ml-toolchain, not a module, (4) re-check named distributed-training vocabulary (DDP/FSDP/DeepSpeed/Ray) — still only post-014 10a Labs, post-034 May Mobility, and post-036 Lila Sciences cite these by name; if the count crosses 0.20 or 0.30 at level 20 the right increment is a cross-link exercise in mod-108 or mod-105, not a new module, (5) decide whether frontier-lab 'Member of Technical Staff' titles should be included in the Machine Learning Engineer sample filter — this cycle excluded conservatively, but frontier-lab naming is becoming mainstream and the filter may need to be made explicit. -->
