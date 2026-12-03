# Modifications to Make to PLAN.md1.

1. ## Correct the "Static vs. No-Movement" Baseline (and Add Forced-Commit)

    In §3 and §10, PLAN.md treats GeoGuesser Bench's "No Movement" ablation as a static single-image baseline. In reality, GeoGuesser Bench's No Movement condition removes move_* tools while keeping look-and-zoom for up to 40 steps—closer to your E1 (Crop-world) than E0 (static). Also, GeoGuesser Bench scores timeouts and invalid outputs as 0.

    - Modification: Separate E0 (single view), E1 (pan/zoom only), and E2 (move + pan/zoom) cleanly in your framing. More importantly, add a forced-commit wrapper (auto-submit the current decoder D guess if the step budget expires) to all baselines, including untrained VLMs. Otherwise, your RL agent might look dramatically better simply because it learned not to time out, rather than learning where to move.2. 

2. ## Don't Let "CLIP Blindness" Cause a False Negative on H0

    Phase 2 tests H0 (whether movement has headroom) using an oracle over cached perception outputs (StreetCLIP/GeoCLIP + geocell head). That creates a hidden trap: CLIP-based geo-encoders capture foliage, architecture, and road texture well, but they are largely blind to small text, road shields, phone area codes, and domain extensions—which is the primary reason humans move down a road in GeoGuessr.

    - Modification: Split H0 into two numbers:

        1. Perceptual headroom: Oracle score gain using cached perception A across E2 nodes.

        2. Semantic/OCR headroom: On a 50–100 episode subset, run a lightweight open OCR model (or cheap VLM API) across neighboring nodes to measure how often movement reveals readable place/language clues that A misses.
        
        If perceptual headroom is small while semantic headroom is large, H0 is not dead—it just means A alone cannot drive the reward or decoder once the agent starts moving.

3. ## Fix the One-Way Belief Bottleneck in Component B

    Right now, belief updates flow only from perception A into P_t(g), and the VLM merely reads a text summary of P_t(g). Two things break here:

    - Zoomed crops corrupt A: Passing a Tier-1 zoomed crop (e.g., a close-up of a street sign) into a street-view encoder trained on full panoramas produces out-of-distribution garbage. Gate B so only full-FOV views update P_t(g).

    - Symbolic discoveries vanish from the belief: If the VLM moves to an intersection and reads "RUTA 40 - BARILOCHE", A won't know what that text means, so P_t(g) won't update—meaning the VLM gets no shaping reward for finding the best clue on the map, and Decoder D will still hedge over the wrong region.

    - Modification: Let the VLM emit a lightweight belief update action (e.g., soft country/region filter or candidate coordinates that reweight P_t(g)), or explicitly train/prompt the VLM to choose between commit(decoder_D) (rely on visual intuition) vs. commit(lat, lon) (override with symbolic/OCR evidence).

4. ## Upgrade the Shaping Signal: Drop -H(P) for Ground-Truth Expected Score

    You rightly flagged that -H(P) invites overconfidence gaming and that log P(g*) + -H(P) telescope under vanilla GRPO. Even beyond gaming, Shannon entropy is geometrically blind: a 50/50 split between two adjacent geocells 15 km apart has the exact same entropy as a 50/50 split between Brazil and Australia.

    - Modification: Use ground-truth expected GeoGuessr score as your potential:

    $$\Phi_{\text{true}}(P_t) = \mathbb{E}_{g \sim P_t}\big[S(g, g^*)\big] \quad \text{or} \quad S\big(\text{decode}_D(P_t),\, g^*\big)$$

    It is geometry-aware, cannot be gamed by confident wrong predictions, and is measured in exact GeoGuessr points (so your step cost $c_{\text{step}}$ has an immediate meaning: "moving must improve expected score by at least $c$ points"). To avoid telescoping under GRPO without immediately building a full critic, use discounted step returns ($\gamma < 1$) or branch-and-compare advantages (PivotRL-style forks from state $s_t$: commit vs. pan/zoom vs. move).

5. ## Fix Multi-View Overconfidence in H2

    The product rule $P_t(g) \propto \prod_{i=1}^t p(g \mid v_i)^\tau$ assumes conditional independence across views. Five panoramas 10 meters apart along the same road are strongly correlated; multiplying them causes posterior collapse as $t$ grows, even with a tuned constant $\tau$.

    - Modification: Include tempered geometric mean (log-odds averaging) in H2:

    $$\log P_t(g) = \frac{\alpha}{t^\beta} \sum_{i=1}^t \log p(g \mid v_i) - \log Z$$

    With $\beta = 1$ (pure average) vs. $\beta \in (0.5, 1)$ (sublinear evidence accumulation), you can test directly whether calibration stays flat as the agent takes more steps.

6. ## Compress the Solo Scope Before Touching VLM RL

    Phases 4–5 (multi-turn VLM RL with SFT + GRPO/HyGAE + 10 ablations × 3 seeds) will easily demand 4–8× 80GB GPUs and weeks of debugging. Right now, your plan treats Phase 5 as the main deliverable.

    - Modification: Promote Phases 1–3 + an API-backed VLM probe (H3/H6) into a self-contained Milestone 1. That milestone alone tests calibration, expected-score decoding, headroom, Tier-S RL (cost-aware movement), and whether frontier VLMs actually benefit from a belief-state interface—and it is strong enough for a workshop submission or a pitch deck to join a lab with GPUs.