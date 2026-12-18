# Related work and novelty check (R0)

Search date: 2026-12-13. Sources: web + arXiv search (titles, abstracts and the first part of each full text were read; details marked *(abstract only)* were not checked in the full text).

## Verdict

**No prior work found in which a robot manipulation policy learns to deliberately change the physical scene (move, rotate, nudge, open objects) so that it can later read that change back as memory.** The gap is real but narrow, and the closest work is recent:

- **Martin et al. 2026 (arXiv 2604.08756)** is the closest conceptual neighbour: it formalises *artifacts* (observations that certify a past observation) and shows that observing them lets agents get by with less capacity. But the artifacts are pre-existing or produced *unintentionally* (a fading path the agent leaves behind), the agent never chooses to write them, and all experiments are 2D grid navigation with linear Q-learning / DQN. Their discussion explicitly separates reading from writing and leaves deliberate writing open. **This is the paper we must position against, and a follow-up from the same group is the main scooping risk.**
- **Peshkin, Meuleau & Kaelbling (2001)** and **Toro Icarte et al. (2020)** give agents *write actions*, but the writes go to an abstract bit register / observation buffer, not to the physical world. These are our "internal memory" baselines, not competitors.
- **Deverett et al. (2019)** observed that memoryless (feedforward) agents spontaneously used their own movement as a clock ("autostigmergy"). Emergent, transient, not object manipulation, not studied as a design principle.
- **All 2025–2026 robot memory papers checked (16)** store history *inside* the policy (recurrent/SSM state, keyframes, token banks, language summaries, event banks). None modifies the scene as memory.

**Proposed positioning (for Karima to decide):** "Martin et al. show that *reading* world artifacts substitutes for internal capacity; we study *writing*: when does a capacity-limited manipulation policy learn to create its own physical notes, and how do such notes compare with internal memory under interruptions, resets and distribution shift?" The contribution is (1) the write side, (2) manipulation (persistent object state instead of fading trails), (3) direct comparison with modern internal-memory policies, (4) robustness to internal-state loss, which is where world memory should win.

Risks to keep in mind:
- Reviewers may see "mark the object" as trivially engineered. Mitigation: notes must be *learned* from a cost on internal memory, not given as a designed action with a reward; ablate mark cost and memory budget.
- A trace can be confused with a task-relevant state change, or erased by others. This is a feature to study (trace persistence / noise), linked to R4 theory.

## 1. External / world memory in RL (closest)

| Work | What it does | Difference from us |
|---|---|---|
| J. D. Martin, F. Mince, E. Saleh, A. Pajak. *Artifacts as Memory Beyond the Agent Boundary.* arXiv **2604.08756**, Apr 2026. | Defines *artifacts* (an observation that implies a specific earlier observation) and proves they reduce the information needed to represent history (Theorem 1). Grid-world navigation: agents seeing paths or landmarks reach the goal with fewer weights than agents without (e.g. capacity 16 with an optimal path beats capacity 64 without). A dynamic path left by the agent also helps, but "this effect arises unintentionally". | Read side only; no deliberate writing, no objective for writing; grid navigation, no manipulation; no comparison with recurrent memory. We study learned, deliberate writes in manipulation. Their formalism (artifact, "externalizes memory" via capacity comparison) is reusable for our theory (R4). |
| L. Peshkin, N. Meuleau, L. P. Kaelbling. *Learning Policies with External Memory.* arXiv **cs/0103003** (posted 2001; conference venue to verify before citing). | Calls it a "stigmergic approach": actions can set/clear bits of an external memory that is fed back as input; SARSA(λ) and VAPS learn reactive policies in non-Markovian domains. | The "external" memory is an abstract register, not the physical world; no manipulation. It is the canonical *finite internal memory* baseline we implement. |
| R. Toro Icarte, R. Valenzano, T. Q. Klassen, P. Christoffersen, A.-m. Farahmand, S. A. McIlraith. *The Act of Remembering: A Study in Partially Observable Reinforcement Learning.* arXiv **2010.01753**, 2020. | Agent picks a tuple (environment action, memory-write action); memory types Ok / OAk (buffers of chosen observations/actions) learned jointly with PPO/DDQN, beating LSTMs on several benchmarks. | Writes change only the memory, never the environment. Our factored action (motor action × note) mirrors their tuple but the "memory" is the world state. |
| B. Deverett, R. Faulkner, M. Fortunato, G. Wayne, J. Z. Leibo. *Interval timing in deep reinforcement learning agents.* NeurIPS 2019, arXiv **1905.13469**. | Feedforward agents in an interval-timing task "uses the external environment as a clock" through stereotyped gaze trajectories, called "autostigmergy"; LSTM agents use an internal counter. | Emergent and transient (gaze position), not persistent object changes; not a method. Good evidence that memoryless learners *do* discover world-based strategies when internal memory is absent. |

## 2. Memory for robot manipulation policies (all internal)

Checked full text (first part) unless marked. None of these modifies the scene to store memory.

| Work | Memory mechanism |
|---|---|
| Y. Gao, J. J. Liu, S. Li et al. *Gated Memory Policy: In-Context Memorization and Adaptation.* arXiv **2604.18933**, 2026. | Learned gate decides when to attend to cached history action/image tokens. |
| K. Wang, S. Yeom, J. Cao et al. *Remember what you did?: Learning Behavioral Memories for Partially Observable Object Manipulation* (CAMP). arXiv **2606.21188**, 2026 *(aggregator page only)*. | LSTM over the robot's own compressed (DCT + VQ) action history. |
| M. Torne, K. Pertsch, H. Walke et al. *MEM: Multi-Scale Embodied Memory for Vision Language Action Models.* arXiv **2603.03596**, 2026. | Video encoder for short-term memory + rewritten language summary for long-term memory. |
| T. Chen, Y. Wang, M. Li et al. *RMBench: Memory-Dependent Robotic Manipulation Benchmark with Insights into Policy Design.* arXiv **2603.01229**, 2026. | Benchmark + Mem-0 (subtask key window, anchor frame, sliding latent window). |
| Y. Dai, H. Fu, J. Lee et al. *RoboMME: Benchmarking and Understanding Memory for Robotic Generalist Policies.* arXiv **2603.04639**, 2026. | Benchmark comparing 14 symbolic / perceptual / recurrent memory variants on a π0.5 VLA. |
| N. Chung, T. Hanyu, T. Nguyen et al. *Rethinking Progression of Memory State in Robotic Manipulation: An Object-Centric Perspective* (LIBERO-Mem, Embodied-SlotSSM). arXiv **2511.11478**, AAAI 2026. | Persistent object slots + slot state-space model. Closest internal analogue to per-object notes. |
| J. Chen. *AURA: Action-Gated Memory for Robot Policies at Constant VRAM.* arXiv **2606.02775**, 2026. | Fixed-size fast-weight state written only when an action-surprise gate fires. |
| N. Gorlo, D. K. Wise, A. Speranzon et al. *Worth Remembering: Surprise-Gated Robot Episodic Memory.* arXiv **2606.03787**, 2026. | Bayesian surprise on V-JEPA-2 features selects episodic records for a 4D scene graph. |
| X. Liu, C. Li, M. Yao, G. Ren. *Remember What Changes the Odds: Critic-Gated Event Memory for Long-Horizon Manipulation* (CGEM). arXiv **2611.16386**, Nov 2026 *(abstract only)*. | Stores events that change the critic's success probability. |
| X. Guo, C. Jiang, H. B. Kim et al. *Chameleon: Control-Indexed Prospective Memory for Visuomotor Manipulation.* arXiv **2603.24576**, 2026. | Event tokens + selective SSM traces recalled by a learned control index. |
| Y. Hu, X. Zhu, F. Chen et al. *AgentMem: Agent-Side Memory with Steerable Action Models in Long-Horizon Manipulation.* arXiv **2609.11308**, 2026. | VLM agent keeps keyframes, subgoal history and a facts list. |
| A. Sridhar, J. Pan, S. Sharma, C. Finn. *MemER: Scaling Up Memory for Robot Control via Experience Retrieval.* arXiv **2510.20328**, 2025. | High-level VLM selects keyframes and emits subtasks. |
| G. Kim, D. Kim, M. Choi et al. *HeLM: Hierarchical Explicit Language Memory for Non-Markovian Manipulation.* arXiv **2611.02660**, 2026. | Explicit text memory (working + episodic) rewritten by a VLM. |
| Y. Zhou, Y. Wang, N. Wang et al. *Chronos: A Physics-Informed Full-History Framework for Non-Markovian Long-Horizon Manipulation.* arXiv **2606.30318**, 2026. | Selective SSM over one token per control step. |
| Y. Zhang, Z. Huang, T. Cai et al. *Mem4Act: Learning Effective Latent Memory for Long-Horizon Robotic Manipulation.* arXiv **2610.22323**, 2026. | 512-slot latent memory built hierarchically over history frames. |
| X. Zhang, W. Yuan, X. Zhu et al. *M²-WAM: Efficient Hierarchical Memory Across Modalities and Timescales for World-Action Models.* arXiv **2611.33710**, 2026. | Anchor frame + FIFO + gated-delta associative states. |
| X. Sun, R. Zhang, C. Cao et al. *HiMem-WAM: Hierarchical Memory-Gated World Action Models for Robotic Manipulation.* arXiv **2606.10363**, 2026. | Skill-level latent token bank with learned read/write gates. |
| Z. Gong, M. Barannikov, Z. Wu et al. *Endogenous and Exogenous Memory for World Action Models.* arXiv **2611.35690**, 2026. | "Exogenous" = bottom-up surprise-driven event bank; scene changes come from outside (lights, a person), never the robot. Name clash to be aware of. |
| C. Chen, R. Ding, L. Zhang et al. *Memory before Goal: Role of Pre-History Memory for Humanoid Loco-Manipulation.* arXiv **2610.31166**, 2026. | Object events select a few past frames + object tokens. |
| C.-Y. Tu. *Externalise the Memory: A Pre-Registered Study of Where an Embodied Agent's Experience Should Live.* arXiv **2610.30478**, 2026. | "External" = a frozen retrieval buffer of text lessons + images in a VLM prompt (vs. weights). Not world memory despite the title. |

Takeaway: the field is converging on ever more elaborate *internal* memory (gates, SSMs, token banks, VLM summaries). Our angle, the robot writing to the world, is orthogonal and can be combined with any of them. RMBench, RoboMME and LIBERO-Mem are candidate evaluation suites for R2/R3 (check whether their tasks allow "note" actions physically).

## 3. Cognitive science background

- D. Kirsh, P. Maglio. *On Distinguishing Epistemic from Pragmatic Action.* Cognitive Science 18, 513–549, 1994. "Epistemic action": "a physical action whose primary function is to improve cognition". Our physical notes are epistemic actions that reduce memory load; useful framing for the introduction.
- Standard background, not re-fetched this session (verify before citing in the paper): Clark & Chalmers, *The Extended Mind*, Analysis 1998; Risko & Gilbert, *Cognitive Offloading*, Trends in Cognitive Sciences 2016; Grassé (1959) for the term *stigmergy*.

## 4. Adjacent but not overlapping

- Swarm-robotics stigmergy (virtual pheromones, markers) is multi-robot coordination with hand-designed marking rules, not single-robot learned memory.
- LLM agents writing notes to files (e.g. text memory files) are memory in a digital store, not the physical task scene.
- Cloos et al., *Is this machine playing?* (arXiv 2610.07130, 2026): agents move objects on a simulated island, but memory is text files and the world is reset hourly; not framed as memory.

## 5. Pricing internal memory (for the R1 information cost, added 2026-12-15)

| Work | What it does | Difference from our E9 cost |
|---|---|---|
| A. A. Alemi, I. Fischer, J. V. Dillon, K. Murphy. *Deep Variational Information Bottleneck.* arXiv **1612.00410**, 2016 (ICLR 2017). | Variational bound: a stochastic encoder p(z\|x) with a KL to a fixed prior upper-bounds I(X; Z). | We use the same bound, on the state a recurrent policy carries from one step to the next. |
| M. Igl, K. Ciosek, Y. Li, S. Tschiatschek, C. Zhang, S. Devlin, K. Hofmann. *Generalization in Reinforcement Learning with Selective Noise Injection and Information Bottleneck* (IBAC, SNI). arXiv **1910.12911**, NeurIPS 2019. | VIB on the features of the current observation inside an actor-critic, for generalization (Multiroom, Coinrun). | Theirs compresses what is read from the current state; ours prices only what is kept across time (memory), and the policy reads the current observation for free. |
| A. Koul, S. Greydanus, A. Fern. *Learning Finite State Representations of Recurrent Policy Networks* (Quantized Bottleneck Insertion). arXiv **1811.12530**, ICLR 2019. | Inserts quantized bottlenecks into a trained RNN policy to read off a small finite-state machine (e.g. 3 memory states for Pong). | Post-hoc analysis of memory size, not a cost during training; a possible tool to count how many memory states our GRUs actually use. |
| N. Tishby, D. Polani. *Information Theory of Decisions and Actions.* In *Perception-Action Cycle*, Springer Series in Cognitive and Neural Systems, 2011 (publisher page read 2026-12-18). | Tracks the information cost of a behaviour sequence next to its expected reward; recursive optimality equation and algorithms that trade reward against information; grid worlds. | Same reward-vs-information trade-off, but the information priced is in choosing actions (perception-action channel), not the memory carried across time. Our E12 reference curve (return minus price × nats) is this kind of trade-off for memory. |
| J. Rubin, O. Shamir, N. Tishby. *Trading Value and Information in MDPs.* In *Decision Making with Imperfect Decision Makers*, Springer ISRL vol. 28, 2012 (publisher page read 2026-12-18). | Control information combined with value; both satisfy Bellman-style recursions and their weighted sum ("free energy") is optimized (info-RL), giving stochastic policies. | Fully observed MDPs, information in the policy; no memory. Background for pricing information with a Lagrange multiplier, as our price per nat does. |

## Search log
Queries (web + arXiv, Dec 2026): "artifacts as memory beyond the agent boundary"; "robot manipulation external memory environment markers stigmergy"; "autostigmergy reinforcement learning environment as memory"; "cognitive offloading embodied agent environment as memory"; "robot leaves physical marker to remember task progress"; "agents learn to intentionally create artifacts externalize memory"; "epistemic actions robot learning rearrange objects"; "memory-constrained agent writes into environment"; "robot swarm stigmergy markers"; "environment as memory / world as memory robot manipulation"; plus each arXiv ID in ROADMAP R0. Added 2026-12-18 (E12): "information-constrained POMDP memory rate-distortion", "Trading value and information in MDPs", "Information theory of decisions and actions"; no paper found that gives a hand-built minimal-memory reference for a priced recurrent policy, but the search was short. Re-run the search before submission (fast-moving area).
