# Contractive / Lipschitz / Equilibrium Approaches to Stabilizing Weight-Tied Recurrent Loops

Local experiments treated as given (assignment-given, hereafter "local"): baseline state norms grow linearly in K with aligned increments yet live play is good at K=4 and non-collapsing at K=6/8, all loop-internal reads pre-norm; hard per-iteration RMS rescale of both X (per-slot) and Z (per-pixel) flattened norms but sharply degraded live play; per-channel exponential anchor to Z0 plus scale-free pool plus trajectory hinge normalized stuck but reduced frags and made Z increments decay geometrically; learned per-slot convex gate toward X0-anchored target plateaued ||X|| but on catastrophic seeds gate mean rose to ~0.50, decision flip rate collapsed to 0.02, plan went static, stuck 69-75%.

Preprint = arXiv only / venue not independently verified by me. Dates are arXiv submission (v1) unless noted.

## Q1. Residual scaling for tied loops: Loop-muP / DeepNorm, epsilon=1/K damping vs state normalization, LayerScale compensation

### Takeaway
For tied loops the theoretically favored prescription is damping the *increment* (1/N per loop), not rescaling the *state*: shared weights make increments positively correlated so their sum grows linearly in N, and 1/N is the unique scaling keeping both a stable forward pass and maximal updates in the infinite-width limit — but DeepLoop shows the exponent depends on LN placement (Post-LN DeepNorm vs pre-norm reads), so the exponent must not be transplanted blindly.

### Cited Findings
- Loop-muP: untied layers add nearly uncorrelated increments summing as sqrt(L), whereas a shared layer adds positively correlated increments every loop, summing linearly in N; for a single layer looped N times, multiplying the residual branch by 1/N (learning rate independent of N) is the only parameterization with both stable forward pass and maximal residual-stream updates in the infinite-width limit; generalized to L distinct layers looped N times as loop factor 1/N combined with depth factor L^-1/2; empirically the base LR tuned on the smallest model stayed best for loop counts up to 8 and executed depths up to 384 layers — [Loop-muP, arXiv:2606.18524v3, submitted 16 Jun 2026, rev. 18 Oct 2026 (preprint, unverified)](https://arxiv.org/abs/2606.18524)
- DeepLoop: the tied-depth effect is controlled by a visit-alignment coefficient kappa_R; the bound recovers the DeepNorm exponent (1/4) when visits decorrelate, but in the conservative aligned regime the exponent must rise from 1/4 to 1/2 as loop count grows at fixed physical depth; DeepLoop keeps Post-LN DeepNorm and sets alpha=(2N)^{1/2}, beta=(8N)^{-1/2} for unrolled depth N, improving validation loss/downstream accuracy on GPT-style looped models once a block is revisited, neutral when no block is revisited — [DeepLoop, arXiv:2607.13491, 2026 (preprint, unverified)](https://arxiv.org/abs/2607.13491)
- DeepNorm (classic, essential): up-scales the residual before LN and down-scales initialization with theoretically derived exponents, bounding model updates stably and enabling 1000-layer Post-LN Transformers — [DeepNet/DeepNorm, arXiv:2203.00555, Mar 2022](https://arxiv.org/abs/2203.00555)
- Loop-muP explicitly builds on Depth-muP, which multiplies each residual branch by L^{-1/2} for untied depth L — [Loop-muP, arXiv:2606.18524](https://arxiv.org/abs/2606.18524)

### Inferences
- Direct match to local baseline: linear norm growth with aligned increments is exactly the tied-weight prediction, not a pathology per se; 1/sqrt(K) (untied intuition / DeepNorm 1/4-exponent family) is predicted insufficient for tied loops.
- Increment damping (X <- X + dX/K) differs crucially from local hard state rescale: it is a scalar multiplication of the *update*, so it preserves within-channel spatial contrast in Z (each pixel's increment scaled equally) and preserves X direction trajectory up to time-reparameterization of the loop ODE, whereas per-pixel RMS rescale scales each pixel by a pixel-specific factor, destroying spatial energy contrast before GroupNorm consumers — consistent with the suspected local failure mechanism.
- LayerScale compensation: a learnable per-channel multiplier alpha on the branch can absorb a fixed 1/K at the *training* K (expected loss is approximately invariant to alpha -> K*alpha along the damped trajectory, and exactly so for the scale-invariant pre-norm reads' direction field up to step size). Inference: if alpha is freely learnable and K is fixed in training, the published 1/N benefit will be trained away and eval-K scaling will break. The damping must be tied to K at forward time (alpha_eff = alpha_static / K) or alpha frozen at 1 (no learnable residual scale) for the K-scaling law to survive to eval at different K.
- Conflict to flag, not resolve: Loop-muP 1/N branch damping vs DeepLoop residual *up*-scaling alpha=(2N)^{1/2} are not contradictory once LN placement is accounted for — DeepNorm up-scales the residual stream relative to a down-scaled branch under Post-LN; local reads are pre-norm, which places local closer to the Loop-muP setting. I found no paper comparing 1/K-damping vs state-normalization head-to-head in a pre-norm tied loop at small scale (see Gaps).

### Gaps
- No reliable source found comparing epsilon=1/K increment damping against per-iteration state RMS rescale in the same architecture; the comparison above is an inference from mechanism, mapped to the local result.
- Loop-muP full-text details on LN placement variants could not be extracted in this session (HTML fetch returned abstract only); the pre-norm mapping is inferred from the abstract's residual-branch formulation.

## Q2. Gated / convex updates: nGPT, GRU-style gates, ReZero/LayerScale, gates learning to shut off recurrence

### Takeaway
State-independent scaling (static per-channel alpha, initialized at/below identity) is the safe member of this family; input-dependent *convex* (interpolation) gates are the documented failure mode — they can close per-state, reintroduce vanishing gradients, and train/stabilize into exactly the frozen-plan behavior seen locally. nGPT's interpolation is safe(r) because its alpha is a learned constant vector plus a hard retraction to the sphere, not a function of state.

### Cited Findings
- nGPT: hidden states, embeddings and block outputs live on the unit hypersphere; updates are h <- Norm(h + alpha_A (Attn(h) - h)) and h <- Norm(h + alpha_M (MLP(h) - h)) with learnable *vectors* alpha_A, alpha_M ("eigen learning rates") — state-independent constants, not gates computed from h; Norm is a retraction (unit-norm projection, no element-wise scale factors); matrices also row-normalized after each step; reported 4-20x fewer training steps to same accuracy — [nGPT, arXiv:2410.01131, 1 Oct 2024, v2 23 Apr 2025 (preprint, venue unverified)](https://arxiv.org/abs/2410.01131)
- Review Residuals (2026): a convex (Highway-style) input-dependent gate reintroduces vanishing gradients and fails to train beyond ~20 layers, whereas the additive identity-preserving form h + r*u trains stably at all depths tested; their gate is sigmoid(W[RMSNorm(h), RMSNorm(u)]) — [Review Residuals, arXiv:2606.31859, 30 Jun 2026 (preprint, unverified)](https://arxiv.org/abs/2606.31859)
- ReZero (classic): gating the residual branch with a single zero-initialized *scalar constant* improves signal propagation and convergence at large depth — [ReZero, arXiv:2003.04887, Mar 2020](https://arxiv.org/abs/2003.04887)
- LayerScale (classic): per-channel learnable constants on residual branches enable deeper ViTs without early saturation — [Going Deeper with Image Transformers (LayerScale), arXiv:2103.17239, 31 Mar 2021](https://arxiv.org/abs/2103.17239)

### Inferences
- Taxonomy that maps onto local results: (i) static scalar/per-channel branch multipliers (ReZero, LayerScale, nGPT alpha) cannot close in some states and not others — worst case is a global scale, visible and boundable; (ii) input-dependent convex gates toward an anchored target (local catastrophic variant, g_mean->0.50 toward X0 on bad seeds) have a per-state shutdown mode that the training objective apparently exploits on some seeds, freezing the plan. The Review Residuals depth result is independent (untied) evidence that convex gating is the fragile member of the family even without weight tying.
- Local per-slot X RMS rescale alone was suspected direction-invariant by induction (pre-norm reads see only direction): that is precisely the nGPT retraction half without the convex half. The local failure is therefore more plausibly attributed to the Z per-pixel rescale half, which has no nGPT analogue (nGPT normalizes per-token vectors, not per-spatial-pixel energies of a separate state tensor consumed by GroupNorm).
- A bounded static alpha (e.g. alpha in [0.05, 0.5] via scaled sigmoid) keeps nGPT's anti-growth retraction while removing both shutdown (alpha->0 per state impossible; global floor >0) and overshoot modes; monitor the learned alpha distribution as the diagnostic the local gate experiment lacked a bound for.

### Gaps
- No source found directly measuring "learned gates shut off recurrence in closed-loop control" — the gate-freeze failure is documented locally and mechanism-supported by the convex-gate vanishing result above, but I found no published closed-loop replication.
- nGPT's reported gains are entangled with simultaneous weight normalization; no ablation found isolating the retraction-only (X-only, weights untouched) variant at small scale.

## Q3. Equilibrium formulations: DEQ, monotone operator splitting, Krasnoselskii-Mann, implicit differentiation at K<=8 vs explicit unrolling

### Takeaway
At K<=32 unroll and 2.5M parameters, full DEQ machinery buys its classic benefit (constant memory in depth) at a scale where that benefit is worthless, while paying its classic costs (well-posedness restrictions on the block, solver iterations that can exceed the unroll budget, non-static-graph root-finding in the control loop). The salvageable pieces for this regime are training-side only: Mann damping (= increment damping when the block is residual) and fixed-point-residual penalties.

### Cited Findings
- DEQ: finds equilibrium points of an infinite-depth weight-tied network via root-finding and backpropagates analytically via implicit differentiation, requiring constant memory regardless of effective depth — [Deep Equilibrium Models, arXiv:1909.01377, 3 Sep 2019](https://arxiv.org/abs/1909.01377)
- monDEQ: plain DEQs suffer unstable convergence and lack existence guarantees; monDEQ parameterizes operators to remain monotone, guaranteeing a unique equilibrium, and solves via monotone operator splitting with guaranteed stable convergence — [Monotone Operator Equilibrium Networks, arXiv:2006.08591, Jun 2020](https://arxiv.org/abs/2006.08591)
- Lipschitz-bounded equilibrium networks achieve a training-time Lipschitz bound via reparameterization without projections, with well-posedness under monotone, slope-restricted activations — [Lipschitz Bounded Equilibrium Networks, arXiv:2010.01732, Oct 2020](https://arxiv.org/abs/2010.01732)

### Inferences
- Cost/benefit at local scale: explicit unroll backward through K<=32 block applications on a 2.5M fp32 model is already cheap and exact; DEQ implicit differentiation replaces that with a linear solve/sfixed-point iteration whose iteration count is data-dependent — directly against the static-graph/deterministic-latency requirement for closed-loop live play, and likely *more* block evaluations than K=8 unrolling to reach comparable residual tolerance.
- Well-posedness is the binding constraint, not the solver: guaranteeing existence/uniqueness (monDEQ monotonicity, Lipschitz reparameterization) restricts the block class (which lines, attention, FiLM gains satisfy it is unproven here — see Gaps). An attention+memory+FiLM block is exactly the kind of composite where the monotone/Lipschitz certificate is hardest to maintain cheaply.
- Krasnoselskii-Mann iteration x <- (1-lambda)x + lambda*T(x) with static lambda, when T(x)=x+d(x) is residual, collapses algebraically to x <- x + lambda*d(x): Mann damping *is* increment damping (Q1) for residual blocks. It is not a separate mechanism locally; its value in the literature is convergence guarantees for nonexpansive T, which a trained transformer block is not certified to be.
- The portable DEQ idea at this scale is the fixed-point residual ||X_{k+1}-X_k|| as a training signal/monitor (cf. local trajectory hinge, which was only tried confounded with the anchor; and STARS, Q4/Q6) — zero inference cost, static graph preserved.

### Gaps
- No source found applying monDEQ/Lipschitz-equilibrium parameterizations to a block containing attention + FiLM conditioning; feasibility cost for that composite is unquantified in the literature I found.
- No reliable benchmark of "DEQ solver block-evaluations to tolerance tau" vs "unroll K=8" at comparable small scale; the cost claim above is arithmetic inference from the formulations.

## Q4. Jacobian / spectral contractivity: Jacobian regularization, spectral normalization, Lipschitz-constrained blocks (BCOP)

### Takeaway
Full-block Lipschitz certification (BCOP-style orthogonal convolutions) does not transfer to an attention+memory+FiLM block, but the *training-only* Jacobian spectral-radius penalty does — it is the one mechanism with direct 2026 evidence on looped models that it removes late-K collapse while preserving (even improving) peak performance, and it changes nothing at inference.

### Cited Findings
- STARS: looped LMs often peak at an iteration depth then collapse with further recurrence; STARS constrains latent states toward asymptotically stable fixed points via Jacobian Spectral Radius Regularization with random loop sampling; on arithmetic tasks it achieves reliable test-time scaling and on complex math reasoning substantially mitigates degradation with depth while improving peak performance; arXiv page lists ICML 2026 — [STARS, arXiv:2605.26733, 26 May 2026 (preprint; ICML 2026 per arXiv comments, unverified)](https://arxiv.org/abs/2605.26733)
- BCOP: provably 1-Lipschitz orthogonal *convolutions* via block parameterization, addressing gradient-norm attenuation of naive Lipschitz composition — [Preventing Gradient Attenuation in Lipschitz Constrained Convolutional Networks (BCOP), arXiv:1911.00937, Nov 2019](https://arxiv.org/abs/1911.00937)
- Lipschitz-bounded equilibrium parameterizations give accurate Lipschitz bounds and robustness gains on image classification, under monotone/slope-restricted activations — [arXiv:2010.01732, Oct 2020](https://arxiv.org/abs/2010.01732)

### Inferences
- Feasibility split: (a) explicit full Jacobian of the loop state is infeasible (state dimension x state dimension at 2.5M params, K up to 32); (b) randomized Jacobian-vector probing (power iteration / Hutchinson-style finite differences on one block application, occasionally sampled) is feasible but is several lines plus a threshold hyperparameter, and its penalty targets *sensitivity*, not norm growth per se — note local baseline's problem is arguably not sensitivity explosion (K=6/8 live play does not collapse) but relative-step/temperature drift, which pre-norm reads already neutralize.
- Risk specific to local closed-loop setting: a spectral-radius<1 penalty makes the loop map contractive around its fixed point; per Q6, loop contraction is not policy contraction, and over-contraction is functionally similar to the local gate-freeze (plan insensitive to iteration). STARS' own framing — an inherent stability/effectiveness trade-off in existing architectures — warns the threshold must be a hinge (penalize rho(J) above ~1), not a pull to 0. [STARS, arXiv:2605.26733](https://arxiv.org/abs/2605.26733)
- BCOP/orthogonal-conv machinery addresses conv layers' Lipschitz certificates; attention Lipschitz constants depend on token norms and softmax gains, FiLM gains multiply streams — no cheap exact certificate found. Targeted spectral normalization of *one* injection/output linear map is the feasible residue (see Parcae diagnosis, Q5).

### Gaps
- STARS' efficient spectral-radius estimator details (probe count, cost per step) were not extractable from the HTML fetched in this session; implementation cost at 2.5M scale is extrapolated, not measured.
- No reliable source found on spectral normalization of a full attention+FiLM+memory block's Jacobian bound; product-of-layer-bounds is known-loose in the cited Lipschitz literature but I found no tighter usable bound for this composite.

## Q5. Linear-recurrent carry parameterization: SSM diagonal decay, Parcae negative-diagonal discretization, Gated DeltaNet data-dependent decay

### Takeaway
Restricting the *carry* to a contractive diagonal map while re-injecting a fresh normalized signal every iteration is the strongest 2026 loop-specific result found (Parcae); it differs from the local anchor experiment in the one term that likely hurt locally — Parcae has no pull toward the initial state. Data-dependent decay (Gated DeltaNet) works but reintroduces a per-state gate, i.e. the local failure class, in decay clothing.

### Cited Findings
- Parcae: recasting looping as a dynamical system, instability in existing looped architectures traces to large spectral norms in injection parameters; Parcae parameterizes the continuous system matrix as negative diagonal, A := Diag(-exp(log_A)), discretizes it (e.g. ZOH: Abar = exp(Delta*A), rho(Abar)<1), normalizes the injection e, and reaches up to 6.3% lower validation perplexity than prior large-scale looped models; its stability table shows convergence across learning rates where baseline recurrent-depth models fail — [Parcae, arXiv:2604.12946, 14 Apr 2026 (preprint, unverified)](https://arxiv.org/abs/2604.12946)
- Gated DeltaNet: combines a data-dependent decay gate alpha_t in (0,1] (rapid memory erasure) with the delta-rule targeted update S_t = alpha_t S_{t-1}(I - beta_t k_t k_t^T) + beta_t v_t k_t^T; gating and delta update are complementary and jointly outperform Mamba2/DeltaNet baselines — [Gated DeltaNet, arXiv:2412.06464, 9 Dec 2024, ICLR 2025](https://arxiv.org/abs/2412.06464)
- Mamba (classic SSM): diagonal selective state-space recurrences with input-dependent parameters for content-based propagate/forget decisions — [Mamba, arXiv:2312.00752, 1 Dec 2023](https://arxiv.org/abs/2312.00752)

### Inferences
- Mechanism comparison to local anchor (Z <- a_c Z + (1-a_c) Z0 + dZ): the local variant has two ingredients — geometric decay of increments *and* a constant pull toward Z0, whose equilibrium is dominated by the initial state, plausibly washing out late-loop plan revision (local: frags fell). Parcae's carry h_t = Abar h_{t-1} + Bbar e_t instead re-injects fresh (normalized) block signal e_t each iteration, so the equilibrium is a function of repeated injection, not of Z0; and per-channel decay of the *carry* with fresh injection does not force increments to decay geometrically from iteration 1. These are different enough that the local anchor result does not falsify Parcae.
- Static vs data-dependent decay: Parcae's log_A is a learned constant vector (decay per channel fixed across states/time) — cannot freeze per-state. Gated DeltaNet's alpha_t is input-dependent by design for erasure; transplanted to loop iterations, alpha_t->0 in some states is formally the local gate-close failure, now on the carry. For closed-loop control, static decay is the safer member; data-dependent decay's benefits (rapid erasure) are for sequence memory, not demonstrated for within-decision loop iterations.
- For Z specifically: per-*channel* decay scales all spatial positions of a channel equally, preserving within-channel spatial contrast (unlike local per-pixel rescale); combined with fresh injection this is the cheap static-graph-safe way to bound Z growth without the suspected local harm. Bound the decay away from 0 (e.g. (1-a_c) floored) to remove the global-shutdown mode.

### Gaps
- Parcae evidence is language-model perplexity at >=~100M+ scale; no small-scale control/RL or 2.5M-scale validation found. Transfer to Z (spatial tensor with GroupNorm consumers) is inference, not reported.
- No source found ablating Parcae's two ingredients (negative-diagonal decay vs injection normalization) at small scale; which one carries the stability gain is unresolved.

## Q6. Closed-loop compounding angle and input re-injection (Huginn) as anti-collapse

### Takeaway
Loop contraction and closed-loop policy stability are different objects and can trade off: contraction makes the within-decision iteration insensitive, which in a closed loop reads as an unreactive/static plan — the local gate-freeze symptom. The literature's anti-compounding levers are input re-injection/fresh conditioning each iteration and training-distribution coverage, not loop contraction; Huginn's design (re-inject prelude every recurrence, random recurrence counts in training) is the loop-internal analogue.

### Cited Findings
- Imitation/compounding (classic): sequential prediction where future observations depend on previous actions violates i.i.d. assumptions, causing compounding error; training under the induced distribution (DAgger-style no-regret reduction) is the principled fix — [Ross, Gordon & Bagnell, arXiv:1011.0686, 2 Nov 2010](https://arxiv.org/abs/1011.0686)
- 2025 theory: BC errors can compound exponentially with horizon in continuous control; action chunking and exploratory data collection circumvent exponential compounding in different regimes, with control-theoretic stability identified as the key mechanism — [Action Chunking and Exploratory Data Collection..., arXiv:2507.09061, Jul 2025 (preprint, unverified)](https://arxiv.org/abs/2507.09061)
- Huginn: prelude embeds input, recurrent core starts each recurrence from an adapter over concat(s_i, e) of latent state and re-injected embedding e (addition works at small scale, concatenation best at scale; a parameter-free s+e adapter was implicated in a collapsed training run), trains with randomized recurrence counts, and scales test-time recurrence to r=32+ improving reasoning — [Scaling up Test-Time Compute with Latent Reasoning (Huginn), arXiv:2502.05171, 7 Feb 2025](https://arxiv.org/abs/2502.05171)

### Inferences
- Two distinct stability notions were conflated in local experiments: (i) loop-map contraction (||X_{k+1}-X_k|| -> 0, bounded norms) and (ii) closed-loop policy sensitivity (action responds appropriately to new observations/perturbations). Mechanisms that buy (i) by making the loop insensitive (convex gate to X0 target, strong anchor to Z0, over-strong Jacobian penalty) purchase it with (ii) — static plan, repeated actions, stuck. This predicts the local ordering: baseline (no loop contraction, good live play) > anchor (mild pull, stuck normalized but frags down) > convex gate (per-state shutdown, stuck 69-75%).
- Input re-injection is the counter-mechanism: if every loop iteration re-reads a normalized function of the prelude X0 (static additive term or adapter), the fixed point remains input-dependent however contractive the carry — collapse to a state-independent fixed point is structurally prevented. This is the loop-internal version of training under the induced distribution: each iteration sees fresh input conditioning rather than compounding its own drift.
- Random-K training (Huginn, STARS) additionally prevents the weights from specializing to a single iteration count/temperature, which matters locally because state scale (hence pooling temperature) is K-dependent in the baseline.

### Gaps
- No published closed-loop control study found isolating loop-contraction strength vs policy sensitivity (flip rate, stuck rate); the (i)/(ii) trade-off above is an inference synthesizing the compounding literature with the local gate-freeze observation.
- Huginn's adapter findings are at LLM scale; whether concat-vs-add and learned-vs-parameter-free adapter differences persist at 2.5M is unreported.

## Ranked Shortlist: Mechanisms NOT Yet Tried (static-graph-safe, few lines/params, 2.5M fp32, K=1..32)

Constraints honored: no input-dependent gates, no per-pixel state rescale, no anchor-to-initial-state pull, no data-dependent solver. Local tried-and-excluded: hard RMS state rescale (X+Z), Z0-anchor + scale-free pool + hinge, learned convex gate to X0 target.

### 1. Increment damping tied to K: dX, dZ scaled by 1/K (Loop-muP), retrained, no learnable compensator
- Sketch: `x = x + dx / K; z = z + dz / K` with K the actual unroll count of this forward; remove or freeze any learnable residual scale, or fold it as `alpha_static / K`.
- Expected effect: total aligned growth sum_k dx/K = O(1) instead of O(K); bounds ||X||, ||Z|| growth at source; preserves Z spatial contrast (uniform scalar on increments); turns K into an ODE step-size (more iterations = finer integration of the same trajectory), which is the only scaling with a stability theorem behind it [arXiv:2606.18524](https://arxiv.org/abs/2606.18524).
- Risk: must retrain (eval-only application to baseline shrinks total movement by 1/K); if trained at single K with free LayerScale, alpha absorbs 1/K and eval-K law breaks — mitigate by tying to K / freezing alpha and randomizing K in training. At K=1..2 the trajectory is coarsely stepped; train across K range.

### 2. X-only nGPT retraction with bounded static alpha; Z completely untouched
- Sketch: `x = rms_norm(x + alpha_c * dx)` per slot, alpha_c static per-channel bounded in [0.05, 0.5] (scaled sigmoid), applied to X only; Z keeps baseline residual (optionally #1 damping).
- Expected effect: ||X|| exactly flattened (hypersphere retraction [arXiv:2410.01131](https://arxiv.org/abs/2410.01131)); by the local direction-invariance argument, pre-norm X reads are unaffected in direction, isolating whether Z per-pixel rescale was the local harm; alpha is state-independent so per-state freeze is impossible, global floor prevents global shutdown.
- Risk: changes X/Z relative scale and output-pooling temperature vs baseline (local readout (b)) — retrain, and consider temperature-compensating the pool by the known constant target RMS. Do not add nGPT's weight normalization initially (untested interaction; keep one change).

### 3. Parcae-style static diagonal carry for Z (and optionally X): decayed carry + fresh normalized injection, no Z0 pull
- Sketch per channel: `a = exp(-exp(log_a))` floored so `(1-a) >= 0.1`; `z = a*z + (1-a)*dz_normed` where dz_normed is the block increment with per-channel-over-space normalization (not per-pixel), i.e. per-channel increment damping plus carry decay with fresh injection each iteration [arXiv:2604.12946](https://arxiv.org/abs/2604.12946).
- Expected effect: bounds Z growth geometrically while late iterations still inject fresh signal (equilibrium set by injection, not by Z0) — directly fixing the two suspect ingredients of the local anchor (pull-to-Z0, geometrically decaying increments); per-channel (not per-pixel) scaling preserves within-channel spatial contrast for GroupNorm consumers.
- Risk: closest cousin to a failed local experiment — if frags still fall, decay itself (not the anchor pull) is implicated and this family should be abandoned locally; LM-scale evidence only. Keep decay floor and monitor per-channel (1-a) distribution.

### 4. Huginn-style static input re-injection every iteration
- Sketch: `x_in = rms_norm(x) + s * rms_norm(x0)` (s static scalar, init small) or a learned linear adapter on concat(x, x0) if a projection already exists; applied at block input each iteration, no gate [arXiv:2502.05171](https://arxiv.org/abs/2502.05171).
- Expected effect: fixed point structurally input-dependent — cannot collapse to a static plan regardless of carry contraction; addresses the gate-freeze failure mode directly rather than norm growth; also gives late iterations fresh prelude information to revise the plan.
- Risk: excess re-injection can wash out accumulated loop computation (effective depth < K); tune s small. If the block already re-reads X0/prelude each iteration, this is already-tried — check before implementing.

### 5. STARS-style Jacobian spectral-radius hinge (train-only, randomized probing)
- Sketch: every T steps, sample random loop step and random direction v; penalize `relu(||f(x+v)-f(x)||/||v|| - 1.0)^2` (finite-difference JVP probe), plus random-K sampling in training [arXiv:2605.26733](https://arxiv.org/abs/2605.26733).
- Expected effect: zero inference change/cost; only mechanism with direct evidence of removing late-K collapse while improving peak in looped models; targets oscillation/sensitivity rather than norms, complementing #1.
- Risk: threshold and probe cost tuning; over-contraction reproduces static-plan unreactivity in closed loop (hinge at 1.0, never pull toward 0). Local baseline does not collapse at K=6/8, so expected gain may be small unless K=16-32 stability is the goal.

### 6. Spectral normalization of the injection/output linear map only (Parcae diagnosis, surgical version)
- Sketch: wrap the single linear that injects block output into the loop state (or the read-out projection) with spectral norm parametrization; leave attention/FiLM/memory untouched [arXiv:2604.12946](https://arxiv.org/abs/2604.12946).
- Expected effect: caps the gain through which aligned increments accumulate, if Parcae's "large spectral norms in injection parameters" diagnosis holds locally; one-line, static graph.
- Risk: if increments' alignment is driven by the nonlinear block rather than this map, effect may be nil; whole-block Lipschitz certification (BCOP-style [arXiv:1911.00937](https://arxiv.org/abs/1911.00937)) is explicitly *not* recommended — no feasible certificate for attention+FiLM+memory composite found.

### Explicitly not shortlisted
- Full DEQ/implicit differentiation: memory saving irrelevant at 2.5M/K<=32, solver iteration count breaks static-graph determinism, well-posedness restrictions on the block unproven [arXiv:1909.01377](https://arxiv.org/abs/1909.01377), [arXiv:2006.08591](https://arxiv.org/abs/2006.08591).
- Data-dependent decay/gates (Gated DeltaNet-style [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)): reintroduces per-state shutdown — the documented local catastrophe — for erasure benefits demonstrated in sequence memory, not within-decision loops.
- Mann damping as a separate item: algebraically identical to #1 for residual blocks.
- Eval-only fixes on the existing baseline (e.g. pooling-temperature rescaling by measured RMS growth): useful as a one-off diagnostic for local readout (b), but not a mechanism; if it recovers live play, #1/#2 retraining is still the principled version.
