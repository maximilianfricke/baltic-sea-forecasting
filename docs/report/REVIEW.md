# Review of the first report draft (commit 0dfcf21)

Read as a co-author and as two reviewers would read a course-project submission: is the
claim supported, can a reader with a computer-science background but no knowledge of our
project follow it, and can someone reproduce it. Each point lists the change made in the
second version.

## Reviewer 1 (methods and claims)

**Summary.** Splits a hierarchical GNN ocean model across 4 GPUs, shows that a geometric split
is unbalanced, fits a three-term model of the step time and uses it to build a partitioner.
Careful statistics. Main concerns: the headline number is selected from the more favourable
resolution, the evaluation mixes measurement procedures, and some quantities are under-specified.

1. **Headline result is the favourable case.** The abstract and conclusion quote 9% (1°). At
   the model's real resolution (0.25°) Coordinate Bisection is only 2.2% slower. Both must be
   in the abstract, or the reader will assume 9% at full resolution.
   *Change:* abstract, results and conclusion state both, and the conclusion explains when
   balancing matters most.
2. **"Within 2 ms of the best possible partition" overstates the bound.** The 692 ms bound
   combines the ideal span with the lowest traffic of *any* strategy; no partition is known to
   reach it, so it is a lower bound, not the optimum.
   *Change:* worded as "within 2 ms of a lower bound".
3. **Mixed measurement procedures.** 1–2 GPU points are fresh launches, 3–4 GPU points are
   in-process rounds, and the text says in-process runs on 1–2 GPUs were anomalous. Why should
   the 3–4 GPU rounds be trusted?
   *Change:* added the cross-check: on 4 GPUs, fresh launches of the published model take
   701.6 ms, inside the range of the two in-process jobs (702.1 and 713.8 ms).
4. **The fit's intercept is unstable.** c₀ is 69.8 ms fitted on all 18 partitions but 31.4 ms
   on the 7 artificial ones; interpreting c₀ as "the fixed cost" is not supported.
   *Change:* stated explicitly; the text now says only the slopes matter for ranking
   partitions and avoids reading c₀ physically.
5. **Which 11 "real strategies"?** The fit uses 11 real partitions, but Table 2 lists 8.
   *Change:* named the extra variants (equal-node slices, work-weighted bisection, two more
   mesh-anchored variants).
6. **Fit and evaluation data.** Is WAVES evaluated on the same runs it was tuned on?
   *Change:* stated that the fit uses an earlier job (10330, 3 runs per partition) and every
   comparison in Section 4 uses separate, later jobs.
7. **Reproducibility.** Search parameters of WAVES and SURF are missing; no pointer to code
   and data (Hoefler & Belli rule 9).
   *Change:* parameters added (4 starting longitudes, initial step of N/64 nodes, up to 4,000
   evaluations; SURF 8 passes, smoothing 0.05 ms); a reproducibility paragraph points to the
   repository, the case files and the figure script.
8. **Speed-up base case (rule 1).** Speed-ups are relative to our faster one-GPU code. Also
   give the speed-up over the original code, since that is what a user would compare with.
   *Change:* added (3.0× on four GPUs).
9. **Memory determinism (rule 5).** Memory is reported without intervals; say why.
   *Change:* busiest-GPU peak varies by at most 10 MiB between runs, so memory is reported
   as a single value.

## Reviewer 2 (presentation and context)

1. **Hard to follow without a picture of ownership and halo.** The halo is defined in prose
   only. *Change:* new Fig. 1, a schematic of a partition and one GPU's local view, using the
   example of two halo copies serving three cut edges.
2. **Undefined or unexplained terms** for a CS reader outside ML and HPC: ensemble, latent
   variable, all-reduce, NCCL, CSC, gradient checkpointing, Shapiro–Wilk, bootstrap, Amdahl's
   law, bfloat16, rollout/forecast step, Propagation Network.
   *Change:* each gets a one-clause explanation on first use; "pass", "forecast step" and
   "rollout" added to the terminology paragraph.
3. **Contributions buried in a sentence.** *Change:* itemised.
4. **Inconsistent strategy names** ("coordinate bisection" vs "Coordinate Bisection").
   *Change:* strategy names are always capitalised as proper names.
5. **Fig. 3 (profile) bars exceed the step time** without explanation.
   *Change:* caption explains that communication kernels overlap computation.
6. **Practical recommendation comes last in its paragraph.** *Change:* leads with it.
7. **Graph Transformer paragraphs** mix speed and accuracy and run long. *Change:* split into
   speed and accuracy, with the caveats first.
8. **Overclaim in the motivation** ("comparable forecasts in seconds").
   *Change:* softened to what the Njord paper supports.

## Co-authors (writing)

- Several sentences exceed 40 words, especially in the measurement paragraph; split them.
- Prefer the same word for the same thing: "published model" (not "paper's model"),
  "step time" (not "time per step" and "duration").
- Each results paragraph should open with its question and close with its answer.
- Related work: mention that numerical ocean models already use domain decomposition with
  halo exchange; it makes the approach familiar to HPC readers.

## Readability check

Automated check on the second version: no sentence over 40 words; average sentence length
about 20 words; every acronym defined at first use (GNN, NCCL, CSC, RCB, METIS, SURF, WAVES,
RMS, fp32). Manual check: every figure is referenced and discussed, every results paragraph
asks and answers one question, each section opens with a one-sentence overview.

## Not changed, and why

- **No new experiments** (per instructions): the in-process/fresh-launch artefact on 1–2 GPUs
  stays unexplained, the one-GPU speed explanation stays "by elimination", and the 0.25°
  explanation for Coordinate Bisection stays marked as unverified.
- **Hidden size 256 scaling** stays out, as decided for the slides.
