# STRATA + GNN Pathfinding: Research Notes, Methodology, & Literature

**Date:** November 16, 2026  
**Validation status (2026-12-04):** all 21 citations verified; corrections applied below.  
**Workspace:** `STRATA v2.0` (`modules/universe.db`, Schema v7)  

---

## 1. Hardware & GPU Requirements

### Current STRATA Inference (No GNN Training)
* **GPU Required?** **No.** STRATA is designed to run on standard CPUs.
* **Default Neural Footprint (< 1 GB RAM):**
  * **Embedder:** `jina-embeddings-v5-text-nano` (~350 MB)
  * **LLM:** `qwen2.5-coder-0.5b-instruct` (4-bit GGUF via `llama-cpp-python`, ~398 MB)
  * **Vector Search:** `faiss-cpu`
* **Latency:** < 1.5s per query on modern CPUs.
* **Optional GPU Acceleration:** Automatically detected (`CUDA` or Apple Silicon `MPS` in `src/hardware.py` via `HardwareProfiler.get_optimal_device()`). Only recommended if running the Heavy tier (`Qwen2.5-Coder-7B-Instruct-GGUF`, ~4.68 GB).

### GNN Training Requirements
* **Current Universe Size (`modules/universe.db`, Schema v7):**
  * **Nodes:** 1,265 morphisms across 15 compiled module manifests in `modules/*.json` (`~84` morphisms/manifest)
  * **Measured:** 4,349 port bindings, 902 distinct `(carrier, typestate)` pairs, **5,850 bipartite edges** (`1,255` prod + `3,094` cons + `1,501` poset across 27 multi-parent types) vs. **36,804 concrete non-wildcard `signatures_unify` edges** (`13,973` primary-typestate clique edges; **6.3× bipartite edge reduction**).
  * **Edges:** 36,804 directed typed transitions (`~29.1:1` edge-to-node ratio; median out-degree: 8 overall / 24 across outgoing sources, max: 163)
  * **Training Hardware:** Fits easily in < 500 MB RAM/VRAM; trains in minutes on Apple Silicon `MPS`, CUDA, or even CPU (`--device auto`).
* **Scaled Python Ecosystem Estimates:**

| Scope | Estimated Nodes | Estimated Edges | Footprint | Training Hardware |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1: Stdlib + Core PyPI (~30 libs)** | ~5,000 – 10,000 | ~250,000 – 600,000 | ~100 – 250 MB | Laptop CPU / Apple MPS / Entry GPU |
| **Tier 2: Stdlib + Top 100–150 PyPI** | ~25,000 – 40,000 | ~1,200,000 – 3,500,000 | ~500 MB – 1.5 GB | GPU (≥ 8–12 GB VRAM) + Neighbor Sampling |
| **Tier 3: Broad Ecosystem (~1,000 libs)** | ~100,000 – 200,000 | ~5,000,000 – 18,000,000 | ~3 – 8 GB | GPU (≥ 12–16 GB VRAM) + `NeighborLoader` |

* **Key Scaling Challenge (Carrier Hub Explosion):** High-degree "carrier types" (e.g., `(dataframe, any)`: 48 prod / 66 cons = 3,168 clique edges; `(ndarray, numpy::nd_tensor)`: 48 prod / 52 cons = 2,496; `(series, any)`: 36 prod / 50 cons = 1,800; plus `Image`, `str`, `dict`) create $M \times N$ complete-bipartite cliques under naive function-to-function edges (thousands per carrier now; $25\text{M}+$ edges at full Python ecosystem scale). Naive GNNs suffer from quadratic memory blowup and severe hub over-smoothing/over-squashing.
* **SOTA Solution (Still 100% a GNN — Heterogeneous Bipartite / Hypergraph GNN + `A*Net`):**
  1. **Bipartite Morphism–Typestate Star Expansion (`AllSet`, ICLR 2022):** Represent **Morphisms ($V_{\text{fn}}$)** and **Typestate Carriers ($V_\tau$)** as two node types in a **Heterogeneous Bipartite GNN** ($V_{\text{fn}} \to V_\tau \xrightarrow{\text{poset}} V_\tau \to V_{\text{fn}}$). Edges drop from $M \times N$ ($O(N^2)$) to $M + N$ (**exact $O(N)$**), implemented in `experiments/gnn/graph_builder.py` over `modules/universe.db`.
  2. **Poset Edges:** Poset edges are derived from `CarrierLattice` (`src/type_system.py`: 27 carriers with multiple declared parents, state subtyping, and qualified/generic base extraction); the edge-validity oracle is STRATA's 6-axis `signatures_unify` check (`src/coercion_graph.py`) with pure wildcard/type-variable endpoints excluded from direct shortcut transitions.
  3. **Neural Priority Top-$K$ Hub Pruning (`A*Net`, NeurIPS 2023 + `NBFNet`, NeurIPS 2021):** Anchor Bellman-Ford GNN message passing at $v_{\text{start}}$, and at each Typestate Hub $\tau$, use a learned priority scorer $s_\theta(v \mid \tau, \mathbf{e}_{\text{prompt}}, v_{\text{end}})$ to propagate messages **only to the Top-$K$ relevant functions** ($K \approx 16$) per hop; messages to selected consumers are multiplied by $s_\theta(u)$ so gradients reach the priority scorer (as in `A*Net`)—preventing hub collapse. `A*Net` reports visiting ~10% of nodes/edges per iteration on its KG benchmarks.
  4. **Scope (v1):** v1 handles linear chains over primary ports; multi-input DAG joins are future work.

---

## 2. Problem Formulation & Complexity

### Problem Definition
* **Inputs ($\mathcal{X}$):**
  1. **Bipartite Graph $G_{\text{bip}} = (V_{\text{fn}} \cup V_\tau, \, E_{\text{prod}} \cup E_{\text{poset}} \cup E_{\text{cons}})$:** Inductive features for both function nodes and typestate carrier nodes ($O(|V|)$ edges).
  2. **Start:** $v_{\text{start}} \in V_{\text{fn}}$ (or entry typestate $\tau_{\text{start}} \in V_\tau$)
  3. **End:** $v_{\text{end}} \in V_{\text{fn}}$ (or terminal goal typestate $\tau_{\text{end}} \in V_\tau$)
  4. **Constraints ($\mathbf{C}$):** Semantic prompt embedding $\mathbf{e}_{\text{prompt}}$ + hard constraints (required/forbidden domains, max steps $k$)
* **Labels / Outputs ($\mathcal{Y}$):**
  * **Trajectory Label:** $\mathcal{P}^* = (v_0^*, v_1^*, \dots, v_k^*)$ with $v_0^* = v_{\text{start}}$ and $v_k^* = v_{\text{end}}$, defined as the **shortest type-valid path that visits the required prompt clauses in order** (not the unconstrained shortest path — e.g., `CV2_IMREAD` $\to$ `CV2_IMWRITE` is a direct edge).
  * **Step-Level Supervision ($t = 0 \dots k-1$):**
    1. **Next-Morphism Classification Target ($y_{\text{next}}^{(t)}$):** Ground-truth next morphism $v_{t+1}^*$ among candidates passing STRATA's 6-axis edge-validity oracle (produced type/state must subtype the required slot and satisfy its value rules; overlap is not enough; Robinson unification instantiates type variables only — `signatures_unify`, `src/coercion_graph.py`; `CarrierLattice`, `src/type_system.py`; Team15 Lit Review §B.5). Steps with several equally optimal next nodes use all of them as targets (Cross-Entropy / multi-target Loss).
    2. **Cost-to-Go Heuristic Target ($y_{\text{dist}}^{(t)} = k - t$):** Remaining hop count conditioned on the history/clause state: $\hat{h}_\theta(v_t, \mathbf{s}_t \mid v_{\text{end}}, \mathbf{C})$ (Huber Loss).

### Why This Is Non-Trivial
1. **Combinatorial Explosion:** With median non-zero out-degree 24 (and max 163), a 5-step path already spans $24^5 \approx 7,962,624$ directed combinations (and far more around dense carrier hubs).
2. **NP-Completeness:** Unlike shortest-path (Dijkstra, polynomial), **Multi-Constrained Path Finding (MCPF)** is NP-complete.
3. **High-Degree Carrier Bottlenecks:** Generic carriers (`ndarray`, `DataFrame`, `str`) form negatively curved bottlenecks that defeat naive homogeneous GNNs unless factored into a Bipartite `A*Net` GNN.
4. **State-Dependent Dead Ends:** Nodes are typed morphisms with preconditions/postconditions. A greedy step can mutate a typestate (e.g., `uint8` $\to$ `float64`) and cause downstream unification failure.
5. **Semantic-to-Topology Alignment:** Mapping ambiguous natural language clauses to exact compositional diagrams.

---

## 3. Recommended Methodology & Accuracy Ranking

### 🥇 #1 Highest Accuracy & Scalability: Heterogeneous Bipartite `A*Net` GNN + Beam Search
* **Yes, this is 100% a GNN**—specifically a **Heterogeneous / Hypergraph Message-Passing GNN** coupled with **`A*Net` sparse Bellman-Ford layers**:
  1. **Heterogeneous Bipartite GNN Encoder (`V_fn <-> V_τ`):** Passes messages from active functions $\to$ output typestate hubs $\to$ subtype poset $\to$ Top-$K$ priority-gated consumer functions (`AllSet` + `A*Net`).
  2. **Dual Prediction Heads + History GRU:**
     * Transition policy: $\pi_\theta(u \mid v_t, \mathbf{s}_t, v_{\text{end}}, \mathbf{C})$ (tracking visited nodes & satisfied prompt clauses in $\mathbf{s}_t$)
     * Cost-to-go heuristic: $\hat{h}_\theta(v_t, \mathbf{s}_t \mid v_{\text{end}}, \mathbf{C})$
  3. **Search & Symbolic Gate:** The GNN only ranks candidates (Team15 Option E); the symbolic check is the final gate. Run **Beam Search** ($B = 4\text{–}8$) or **A\***, pruning any invalid transition with STRATA's 6-axis edge-validity oracle (`signatures_unify`, `src/coercion_graph.py`; `CarrierLattice`, `src/type_system.py`; Team15 Lit Review §B.5) and integrating via `GNNChoiceScorer` into `CategoricalPlanner(..., choice_scorer_fn=...)` (`src/categorical_planner.py`, matching Profile Omega `uses_choice_scorer` in `src/config.py`).
* **Why It Wins:** Exact $O(|V|)$ linear memory, zero `ndarray`/`str` hub over-smoothing, supports backtracking from dead ends, and outputs programs that are type-correct with respect to the declared typestate system (runtime/semantic correctness is measured separately by sandbox execution).

### 🥈 #2 Runner-Up: Autoregressive Pointer GNN (with Beam Search, $B=5$)
* Recurrent/Transformer decoder generates next-node logits over valid outgoing neighbors $\mathcal{N}_{\text{out}}(v_t)$ via topological masking ($-\infty$ for non-edges).
* Strong at sequential multi-clause tracking, but without an explicit $h_\theta$ heuristic toward $v_{\text{end}}$ it can wander around hub nodes (`ndarray`, `DataFrame`) and loses accuracy under greedy decoding ($B=1$).

### 🥉 #3 Lowest Accuracy: Static Edge-Reweighting + Dijkstra
* Static edge weights $w(u, v)$ are Markovian (memoryless) and cannot enforce stateful or order-dependent prompt constraints.

---

## 4. Generalization Strategy (Inductive Design)

To avoid memorizing a closed static graph (`modules/universe.db`) and generalize zero-shot to unseen libraries:
1. **No Node-ID Embeddings:** Never use `nn.Embedding(num_nodes, d)`. Compute initial node features $\mathbf{x}_v$ purely from **docstring/name embeddings** + **input/output typestate signatures**.
2. **Pointer Attention Over Neighbors:** Score only dynamic outgoing neighbors $u \in \mathcal{N}_{\text{out}}(v_t)$ via dot-product/bilinear attention rather than fixed-size softmax (`Linear(d, N)`).
3. **Subgraph Tunneling:** Extract a local candidate subgraph $G_{\text{sub}}$ (e.g., 50–200 nodes via semantic routing / $k$-hop bidirectional BFS between $v_{\text{start}}$ and $v_{\text{end}}$) and run GNN message passing only on $G_{\text{sub}}$.
4. **Domain-Agnostic Edge Relations:** Use universal structural relation types (`intra_domain_transform`, `cross_domain_bridge`, `type_refinement`, `sink_egress`) instead of library-specific edge types.
5. **Training Against Exposure Bias:** Pre-train with Cross-Entropy on synthetic/verified paths, then refine with **Contrastive Ranking Loss** or **DAgger / RL** using STRATA's 6-axis edge-validity oracle (`signatures_unify`, `src/coercion_graph.py`) and `GEVRSandbox` as the oracle/reward.
6. **Validation Protocol:** **Leave-One-Domain-Out** evaluation (train on 12 compiled domains, test zero-shot on 3 held-out domains: `seaborn`, `cryptography`, `audio`).

### Known Failure Modes to Watch
* **Tunneling Recall Bottleneck:** If subgraph extraction misses a required bridge node, the GNN cannot recover it.
* **Compounding Error:** Greedy decoding over $k$ steps scales as $(1 - \epsilon)^k$.
* **Frozen Embedder Blind Spots:** Unseen domain jargon not well-separated by `jina-embeddings-v5-text-nano`.

---

## 5. Senior Project Timeline & Publishability

### Estimated Timeline (4 – 6 Months, ~15–20 hrs/week)
1. **Dataset & Ground Truth Generation (3–4 weeks):** 10k–30k `(start, end, prompt) -> path` tuples via random walks + `SplitOracle` / `CategoricalPlanner` + `GEVRSandbox`.
2. **GNN & Masked Decoder / Heuristic (4–5 weeks):** pure-PyTorch implementation (PyG not installed), debugging over-smoothing and dead-end traps.
3. **STRATA Integration (3 weeks):** Hooking `GNNChoiceScorer` (`experiments/gnn/strata_adapter.py`) into `CategoricalPlanner(..., choice_scorer_fn=...)` (`src/categorical_planner.py`) and `StrataPipeline` (`src/strata_pipeline.py`).
4. **Benchmarking & Ablations (3 weeks):** Comparing GNN + symbolic edge-validity oracle (`signatures_unify`) vs. Pure LLM vs. Pure Symbolic search on Execution Success %, Declared Type Correctness %, Latency, and Leave-One-Domain-Out generalization.
5. **Thesis & Defense (3 weeks).**

### Publishability & Target Deadlines (from Nov 16, 2026)
* **Main-Track Tier-1 (NeurIPS/ICML/ICLR/PLDI):** Hard unless proving either (a) **10x+ speedup** over classical search on dense graphs, or (b) **major execution-success advantage** over hallucinating LLMs + **zero-shot OOD generalization**.
* **Best Realistic Targets:**
  * **ICLR 2027 Workshops** (e.g., Neuro-Symbolic / AI4Code): **~Feb 1, 2027** (4-page workshop paper)
  * **ASE 2027** (Automated Software Engineering): **Mar 10, 2027**
  * **OOPSLA 2027 (Round 2)**: **Apr 7, 2027**
  * **NeurIPS 2027**: **~May 2027** (Main) / **~Aug 2027** (Workshops)

---

## 6. Literature & Citations

### A. Recent State-of-the-Art (2024 – 2026)
1. **Can Graph Learning Improve Planning in LLM-based Agents?**  
   *X. Wu, Y. Shen, C. Shan, K. Song, S. Wang, B. Zhang, J. Feng, H. Cheng, W. Chen, Y. Xiong, D. Li (NeurIPS 2024)* — [`arXiv:2405.19119`](https://arxiv.org/abs/2405.19119)  
   *Shows sparse attention and lack of graph-isomorphism invariance limit Transformers on sequential graph inputs (Prop. 1), and next-token auto-regressive loss introduces frequency-based spurious correlations (Thm. 2); proposes static `SGC`/`GAT`/`GraphSAGE` + BPR for greedy 1-to-1 step retrieval on flat homogeneous task graphs (§4.2–4.3, distinct from our multi-hop bipartite typed pathfinder).*
2. **GTool: Graph Enhanced Tool Planning with Large Language Model**  
   *W. Chen, W. Li, D. Yao, X. Meng, C. Gong, J. Bi (2025)* — [`arXiv:2508.12725`](https://arxiv.org/abs/2508.12725)  
   *Constructs request-specific tool subgraphs and handles multi-step tool planning under incomplete dependencies.*
3. **Framework-Aware Code Generation with API Knowledge Graph-Constructed Data: A Study on HarmonyOS (APIKG4Syn)**  
   *M. Liu, Z. Pei, Y. Wang, Z. Wang, Z. Li, E. Lin, X. Peng, Z. Zheng (Dec 2025)* — [`arXiv:2512.00380`](https://arxiv.org/abs/2512.00380)  
   *Uses API knowledge graphs + MCTS to synthesize valid multi-API training pairs for low-resource program synthesis.*
4. **Graph neural networks extrapolate out-of-distribution for shortest paths**  
   *R. R. Nerem, S. Chen, S. Dasgupta, Y. Wang (COLT 2026, PMLR 336:5273–5331)* — [`arXiv:2503.19173`](https://arxiv.org/abs/2503.19173)  
   *Proves GNNs trained with sparsity-regularized loss under neural algorithmic alignment extrapolate OOD to larger unseen graphs for shortest-path tasks.*
5. **GATNextHop: A GAT for Shortest Path Routing with Cross-Topology Generalization**  
   *C.-H. Chou, K. Potika (Aug 2026)* — [`arXiv:2608.23917`](https://arxiv.org/abs/2608.23917)  
   *Demonstrates zero-shot cross-topology generalization of GATs for shortest-path next-hop routing.*
6. **Graph Neural Networks are Heuristics**  
   *Y. Min, C. P. Gomes (2026)* — [`arXiv:2601.13465`](https://arxiv.org/abs/2601.13465)  
   *Non-autoregressive, unsupervised GNN that produces TSP tours in one forward pass without search; argues the GNN can be the heuristic itself.*
7. **TTFT-Aware Graph Chain-of-Thought: Distance-Indexed Neural A\* for Low-Hallucination Multi-Hop Reasoning**  
   *Dardouri et al. (Jun 2026)* — [`arXiv:2606.23108`](https://arxiv.org/abs/2606.23108)  
   *PLL-bounded corridor + lightweight neural A\* heuristic on ~700K-node medical KG to prune hallucinations and guide multi-hop paths.*

### B. Foundational Building Blocks (2011 – 2022)
8. **GraphSAGE — Inductive Representation Learning on Large Graphs**  
   *W. Hamilton, R. Ying, J. Leskovec (NIPS 2017)* — [`arXiv:1706.02216`](https://arxiv.org/abs/1706.02216)  
   *Inductive neighborhood aggregation over node features instead of fixed node IDs.*
9. **GATv2 — How Attentive are Graph Attention Networks?**  
   *S. Brody, U. Alon, E. Yahav (ICLR 2022)* — [`arXiv:2105.14491`](https://arxiv.org/abs/2105.14491)  
   *Fixes static attention in GAT to enable dynamic query-conditioned neighbor scoring.*
10. **R-GCN — Modeling Relational Data with Graph Convolutional Networks**  
    *M. Schlichtkrull, T. Kipf, P. Bloem, R. van den Berg, I. Titov, M. Welling (ESWC 2018)* — [`arXiv:1703.06103`](https://arxiv.org/abs/1703.06103)  
    *Relation-specific message passing for multi-relational directed graphs.*
11. **Neural A\* — Path Planning using Neural A\* Search**  
    *R. Yonetani, T. Taniai, M. Barekatain, M. Nishimura, A. Kanezaki (ICML 2021)* — [`arXiv:2009.07476`](https://arxiv.org/abs/2009.07476)  
    *Differentiable A\* module trained end-to-end with a neural guidance encoder.*
12. **Neural Execution of Graph Algorithms**  
    *P. Veličković, R. Ying, M. Padovano, R. Hadsell, C. Blundell (ICLR 2020)* — [`arXiv:1910.10593`](https://arxiv.org/abs/1910.10593)  
    *Shows `MPNN-max` aggregators align with BFS/Bellman-Ford and generalize to much larger graphs.*
13. **Pointer Networks**  
    *O. Vinyals, M. Fortunato, N. Jaitly (NIPS 2015)* — [`arXiv:1506.03134`](https://arxiv.org/abs/1506.03134)  
    *Attention as a discrete pointer over variable-sized candidate sets.*
14. **Attention, Learn to Solve Routing Problems!**  
    *W. Kool, H. van Hoof, M. Welling (ICLR 2019)* — [`arXiv:1803.08475`](https://arxiv.org/abs/1803.08475)  
    *Graph attention encoder + masked autoregressive pointer decoder trained with REINFORCE.*
15. **DAgger — A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning**  
    *S. Ross, G. Gordon, J. Bagnell (AISTATS 2011)* — [`arXiv:1011.0686`](https://arxiv.org/abs/1011.0686)  
    *Iterative dataset aggregation to eliminate exposure bias / compounding errors in sequential prediction.*

### C. High-Degree Carrier Hub Mitigation & Linear-Scale Path GNNs
16. **A\*Net — A Scalable Path-based Reasoning Approach for Knowledge Graphs**  
    *Z. Zhu, X. Yuan, M. Galkin, S. Xhonneux, M. Zhang, M. Gazeau, J. Tang (NeurIPS 2023)* — [`arXiv:2206.04798`](https://arxiv.org/abs/2206.04798)  
    *Path-based GNN using neural priority scoring to expand only Top-$K$ nodes/edges per hop; A\*Net reports visiting ~10% of nodes/edges per iteration on its KG benchmarks.*
17. **AllSet — You are AllSet: A Multiset Function Framework for Hypergraph Neural Networks**  
    *E. Chien, C. Pan, J. Peng, O. Milenkovic (ICLR 2022)* — [`arXiv:2106.13264`](https://arxiv.org/abs/2106.13264)  
    *Proves $O(N^2)$ Clique Expansion is lossy and formulates $O(N)$ Bipartite Star Expansion ($V \to E \to V$) with Set-Transformer multiset GNN layers.*
18. **NBFNet — Neural Bellman-Ford Networks: A General Graph Neural Network Framework for Link Prediction**  
    *Z. Zhu, Z. Zhang, L.-P. Xhonneux, J. Tang (NeurIPS 2021)* — [`arXiv:2106.06935`](https://arxiv.org/abs/2106.06935)  
    *Formulates inductive single-source path reasoning as generalized Bellman-Ford GNN message passing (`INDICATOR`, `MESSAGE`, `AGGREGATE`).*
19. **Understanding over-squashing and bottlenecks on graphs via curvature**  
    *J. Topping, F. Di Giovanni, B. P. Chamberlain, X. Dong, M. M. Bronstein (ICLR 2022, Outstanding Paper HM)* — [`arXiv:2111.14522`](https://arxiv.org/abs/2111.14522)  
    *Proves high-degree hubs induce negative discrete Ricci curvature and exponential over-squashing in standard GNNs.*
20. **NeuralSparse — Robust Graph Representation Learning via Neural Sparsification**  
    *C. Zheng, B. Zong, W. Cheng, D. Song, J. Ni, W. Yu, H. Chen, W. Wang (ICML 2020, PMLR 119:11458–11468, no arXiv version)*  
    *End-to-end learned Top-$K$ edge sparsification to strip task-irrelevant hub connections before GNN aggregation.*
21. **Exphormer — Sparse Transformers for Graphs**  
    *H. Shirzad, A. Velingker, B. Venkatachalam, D. J. Sutherland, A. K. Sinop (ICML 2023)* — [`arXiv:2303.06147`](https://arxiv.org/abs/2303.06147)  
    *Achieves $O(|V|)$ linear-complexity sparse graph attention using virtual connector/hub nodes instead of $O(N^2)$ dense attention.*

---

## 7. Empirical Results on STRATA v2.0 Schema v7 (`BipartiteAStarGNN` on CPU)

* **Dataset (`seed=0`, `modules/universe.db`):** `4,000` train / `500` val (12 modules) / `500` zero-shot `test_heldout` (`seaborn`, `cryptography`, `audio`; every test path traverses $\ge 1$ unseen-module morphism). Multi-optimal step ties: `856 / 14,537` (`5.89%`).
* **Training Runtime (CPU):** `BipartiteAStarGNN` (12 supervised + 4 DAgger epochs, `d_model=128, top_k=16`): **208.1s** (`val_acc` peak `0.969`, `val_rollout` `0.917`); `ablation_no_gnn` (12 supervised epochs): **28.2s**.
* **Evaluation (`experiments/gnn/eval_gnn.py`, saved to `reports/gnn_eval.json`):**

### Val (In-Domain, 12 modules)
| Method | Overall StepAcc | Overall PlanSucc | Overall ExactOpt | Bridge (`N=97`) StepAcc | Bridge PlanSucc | Bridge ExactOpt | ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `greedy_cosine` | 92.4% | 83.8% | 82.2% | 82.5% | 49.5% | 41.2% | 0.16 |
| `ablation_no_gnn (B=6)` | 96.7% | 92.4% | 91.6% | 97.2% | 92.8% | 91.8% | 19.28 |
| `bipartite_gnn_greedy (B=1)` | 96.9% | 92.4% | 91.8% | 98.6% | 92.8% | 90.7% | 7.59 |
| `bipartite_gnn_no_h (B=6, a=0)` | 96.9% | 92.8% | 91.8% | 98.6% | **94.8%** | **93.8%** | 21.64 |
| `bipartite_gnn_no_topk (B=6)` | **97.0%** | **93.0%** | **91.8%** | 98.6% | **94.8%** | **93.8%** | 57.82 |
| `bipartite_gnn_full (B=6)` | 96.9% | 92.8% | **91.8%** | **98.6%** | **94.8%** | **93.8%** | 57.87 |

### Test Held-Out (Zero-Shot OOD: `seaborn` / `cryptography` / `audio`)
| Method | Overall StepAcc | Overall PlanSucc | Overall ExactOpt | Bridge (`N=149`) StepAcc | Bridge PlanSucc | Bridge ExactOpt | ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `greedy_cosine` | 91.6% | 84.8% | 83.0% | 88.3% | 70.5% | 64.4% | 0.10 |
| `ablation_no_gnn (B=6)` | 93.9% | 89.0% | 88.4% | 92.5% | 90.6% | 90.6% | 13.01 |
| `bipartite_gnn_greedy (B=1)` | 94.5% | **92.4%** | 88.6% | **95.0%** | **94.0%** | 83.9% | 8.49 |
| `bipartite_gnn_no_h (B=6, a=0)` | 94.5% | 90.6% | **89.4%** | **95.0%** | **94.0%** | **92.6%** | 20.13 |
| `bipartite_gnn_no_topk (B=6)` | **94.7%** | 90.8% | **89.4%** | **95.0%** | **94.0%** | 91.9% | 52.56 |
| `bipartite_gnn_full (B=6)` | 94.5% | 90.6% | **89.4%** | **95.0%** | **94.0%** | **92.6%** | 54.14 |

---

## 8. Milestone 4: Pluggable Encoders, Fast Option E Adapter, Blind SDKs, & Live `CategoricalPlanner` Eval

* **Code Added:**
  * Pluggable encoders (`hash`, `dense` with STRATA's SQLite float16 `PersistentEmbeddingCache`, `hybrid`): [`experiments/gnn/features.py`](../experiments/gnn/features.py)
  * Fast static (`mode="fast"`) & trajectory-aware (`score_step`, `observe_selection`, `reset`) Option E adapter: [`experiments/gnn/strata_adapter.py`](../experiments/gnn/strata_adapter.py)
  * Blind-SDK + live `CategoricalPlanner` evaluation CLI: [`experiments/gnn/eval_gnn_strata.py`](../experiments/gnn/eval_gnn_strata.py) (`reports/gnn_strata_eval.json`)
  * Single-command Colab GPU encoder & `10k`-node `Top-K` scaling suite: [`experiments/gnn/run_gnn_colab_suite.py`](../experiments/gnn/run_gnn_colab_suite.py)

### Part A: Zero-Shot Unseen Blind-SDK Pathfinding (`seed=0`, exhaustive paths len 3–6, no retraining)
| SDK | Morphs | Tasks (Bridge) | `greedy_cosine` PlanSucc / ExactOpt | `ablation_no_gnn (B=6)` PlanSucc / ExactOpt | `bipartite_gnn_no_h (B=6)` PlanSucc / ExactOpt | `bipartite_gnn_full (B=6)` PlanSucc / ExactOpt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `aetheris` | 15 | 85 (40) | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| `cryopulse` | 11 | 58 (27) | 100.0% / 96.6% | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| `helioflux` | 9 | 16 (8) | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| **Aggregate** | **35** | **159 (75)** | **100.0% / 98.7%** (`0.11 ms/q`) | **100.0% / 100.0%** (`2.05 ms/q`) | **100.0% / 100.0%** (`1.76 ms/q`) | **100.0% / 100.0%** (`2.88 ms/q`) |

*Note: the three fixture SDKs are compact (`9–15` morphisms, `7–14` edges), so this confirms zero-shot schema/graph portability rather than stress-testing carrier hubs.*

### Part B: Live STRATA v2.0 `CategoricalPlanner` Option E Disambiguation (`N=30` docstring-only workflows, hash retriever)
| Arm | DerivOK | Ambiguity Refusals | ExactMid (Accepted) | AST-Valid Emitted | Scorer Calls | Mean Scorer ms/call | Mean Planner ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `retriever_only` | 13.3% | 2 | 9.6% | 6.7% | 0 | 0.00 | 2.02 |
| `retriever_gnn_fast` | **20.0%** | **0** | **15.1%** | **13.3%** | 32 | **0.28** | **2.28** |
| `retriever_gnn_full` | **20.0%** | **0** | **15.1%** | **13.3%** | 32 | 1.53 | 3.65 |

*Honest refusal breakdown for `retriever_gnn_fast`/`full`: `UNCOMPOSABLE_TYPES: 17`, `UNDER_SPECIFIED: 6`, `MISSING_EXTERNAL_ASSET: 1` (upstream hash retrieval / ungrounded literal config parameters; `AMBIGUITY` dropped from `2` to `0`). `mode="fast"` scores **5.4× faster** than `mode="full"` (`0.28 ms/call` vs. `1.53 ms/call`, adding only `0.26 ms/query` total planner latency).*

### Colab GPU Next Step (`hash` vs. `dense` vs. `hybrid` + `10k`-node `Top-K` Scaling)
Open [`benchmarks/STRATA_GNN_Colab_Benchmark.ipynb`](../benchmarks/STRATA_GNN_Colab_Benchmark.ipynb) in Google Colab (T4 / L4 / A100 GPU), or run the CLI directly:

```bash
python experiments/gnn/run_gnn_colab_suite.py \
  --device cuda \
  --encoders hash dense hybrid \
  --embedder-model BAAI/bge-small-en-v1.5 \
  --epochs 12 --dagger-epochs 4 --seed 0 \
  --scale-test --scale-nodes 10000 \
  --out reports/gnn_colab_suite.json
```



