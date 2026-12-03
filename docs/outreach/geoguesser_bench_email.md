# Draft: email to the GeoGuesser Bench authors

**Not sent.** Fill in the placeholders and send it yourself. The corresponding-author address is on the arXiv PDF (arXiv 2611.02698; the authors are at UC Berkeley, Sky Computing Lab).

---

**Subject:** GeoGuesser Bench: environment release and use for RL training

Hi [corresponding author],

I'm [your name], [one line on who you are, e.g. an undergraduate researcher at …]. I read *GeoGuesser Bench: Benchmarking Vision–Language Agents on Interactive Geolocation* with great interest, especially your note that the environment's verifiable rewards and restorable state could make it a training ground for agents.

That is the direction I'm working on. I'm studying whether an RL-trained agent can learn *when* moving or zooming is worth it. The agent pairs a perception module that keeps a probability distribution over geocells with a cost-aware policy. Your finding that look-and-zoom-only beats full movement for most models is the failure I'm trying to fix.

I had three questions:

1. **Release:** is there a timeline for the offline package?
2. **License:** will it permit using the environment (or the Synthetic split) for *training*, with the Competition split held out for evaluation?
3. **Scoring:** to make results comparable, I've mirrored your episode rules (40-step budget, one final answer turn, zero for timeouts, abstentions and invalid answers) and your scoring rule with D = 14,916.862 km. Are there details beyond the paper I should match? I also report a "forced-commit" variant that auto-submits the agent's best guess, so RL gains can't come just from learning not to time out.

I'd be glad to share results once I have them, and I'd welcome any feedback on the approach.

Thanks for the great benchmark,
[your name]
[affiliation / link to repo, once public]
