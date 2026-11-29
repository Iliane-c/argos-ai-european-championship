# ARGOS at the European AI Championship

*Paris, 21–22 November 2026. Organized by CISPA, SprintML and PoC Innovation.*

Twenty-four hours, three research problems in AI security, one shared supercomputer, and a lot less
GPU time than we had planned. This repository is what came out of that weekend: the code, the full
experiment logs, and, in this README, the story of how we actually worked.

We want to tell it honestly, in the order it happened. Not just the ideas that worked, but the hours
where nothing moved, the dead ends, and the moments where looking at a problem differently changed
everything.

| Challenge | What it asks | Where we ended up |
|---|---|---|
| [Watermark localization](watermarking-localization/) | Find exactly where an invisible watermark hides in an image | **0.6957** mean IoU (public) |
| [Model equality testing](model-equality-testing/) | Tell which of 33 anonymous APIs secretly serve the same model | **0.10**, families recovered exactly |
| [Machine unlearning](unlearning/) | Make a classifier forget 3,500 images without the data it should keep | **0.3742** |

One rule ran through all three: **the leaderboard you see is not the one that counts.** Each task was
scored live on a small public split, and ranked at the end on a hidden one. So we tried hard to never
fool ourselves: every idea had to prove itself on data we had not used before we trusted it.

---

## 1. Watermark localization: from guessing to proving

### The problem

Every image is 512×512, and part of it carries an invisible watermark from one of three methods:
PixelSeal, TrustMark or StegaStamp. Sometimes the whole image is marked except a few small holes;
sometimes only one small patch is. We must output a 128×128 mask of where the watermark is.

The metric looked innocent: IoU, averaged over the marked and unmarked classes, image by image. But it
hides a trap. Miss every hole of an almost fully marked image, and even a perfect answer everywhere else
drops to 0.47. **The small region decides the score.** That one observation shaped the whole weekend.

### What the state of the art would do

The natural approach is segmentation: train a network to predict, pixel by pixel, where the watermark
is. *Watermark Anything* (Sander et al., 2024) goes further and trains a model to both locate a
watermark and read its message. That is where we started too, and it worked well: networks with the
official decoders frozen inside them, test-time augmentation with shifted copies, and an ensemble
brought us to **0.668** on a held-out fold we never trained on.

Then the gains stopped.

### Where we went beyond

**We knew the hidden message.** Every image came with its method and its secret bits. A segmentation
network ignores that: it guesses. But if you know the message, you don't need to guess, you can *test*.
Crop a candidate region, run the official decoder, count how many bits match the true message, and ask:
is that more than chance?

We made "chance" precise by decoding the same region against 256 random messages, which gives the null
distribution directly instead of assuming one. This is the *a contrario* idea from image analysis
(Desolneux, Moisan and Morel): only accept what would be very unlikely if nothing were there. The
evidence turned out to be strikingly clear: true regions came out at 9.8 standard deviations or more,
false ones at 2.3 or less. Nothing in between. The decoder had become a judge.

That was our biggest jump on the leaderboard, **0.6656 → 0.6786**.

Then we fell into our own trap. Some accepted boxes were huge, a third of the image. A high score only
proves the message is somewhere *inside* the box, not that the box is right. Rejecting boxes larger than
90% of the training patches, a threshold taken from the training data rather than tuned, gave another
**+0.005**.

**Then we optimized the metric we were actually judged on.** Everyone thresholds probabilities at 0.5,
but 0.5 is optimal for counting correct pixels, not for IoU. Following Nowozin (CVPR 2014), the mask that
maximizes the *expected* IoU is always the k most probable cells, for the right k. No parameter, nothing to
tune: **0.6936**. When we computed the exact expectation by Monte Carlo, we got exactly the same score,
which told us something important: our decision layer was already optimal. From then on, gains could
only come from better maps.

### Losing the GPUs

On Sunday morning, we lost GPU access on one account, after a night of fighting cluster nodes. That was
frustrating, and it is not how we wanted the weekend to go. But it forced us to work with what we already
had, and to think harder about it.

Two ensembles we had validated turned out to win in different places, one on PixelSeal, the other on
TrustMark. Averaging them with equal weights, tuning nothing, gave our best score: **0.6957**. Our last
points came without training a single network.

### The wall

Every gain was small, so we asked why. We counted: on **12% of the test images**, no model sees any small
region at all, and borrowing what another model sees there is wrong every time. Pixel-level forensics,
edge refinement, bigger encoders: all at chance or below. Then the explanation clicked. The real images
had been resampled *after* watermarking, which erased the fine traces, while our synthetic training data
had skipped that step. The fix is already in the generator, ready for the next run.

*Full story, figures and code: [`watermarking-localization/README.md`](watermarking-localization/README.md).*

---

## 2. Model equality testing: learning what does not work

### The problem

Thirty-three anonymous chat APIs. Some serve exactly the same model; others serve variants, quantized to
fp8 or fine-tuned with LoRA. We had to group them, with only 100 answers per endpoint for the whole
weekend. Most of the score, 90%, rewards separating exact models inside a family.

### The state of the art

Recent work frames this as a two-sample test: sample outputs from two APIs and test whether they come
from the same distribution (Gao, Liang and Guestrin, *Model Equality Testing: Which Model Is This API
Serving?*, 2024). Distribution tests on short, constrained answers are the standard tool.

### What we did, and what we found

Clustering the answers recovered the model families exactly within the first hours: our **0.10**, the
family part of the score at its maximum. The hard part was the rest.

We had nine practice endpoints with known answers: a small model in plain form, four *disguises* of it
(a system prompt, a persona, a watermark, a higher temperature) and four genuine variants. So we made a
rule: no probe would touch the real budget before proving itself on the practice set. Number and animal
histograms, style features, 0/1 sequences, multiple choice, completions, log-probabilities from a proxy
model: we tested them all.

The finding that surprised us most: **distribution tests see the disguises as different models.** A
system prompt or a temperature change shifts the answer distribution as much as a real change of model,
and collecting more answers makes it worse, not better. fp8 was never separable. Only one signal
replicated out of sample: whether a model overruns an "exactly N sentences" instruction, which caught
strong LoRA on the small model. On the real, larger endpoints, it showed nothing.

So the score stayed at 0.10, and every one of our seven alternative partitions scored the same, because
each endpoint that looked apart had a near-identical twin in its family. It is a negative result, but a
rigorous one: we now know which probes do not separate these models, and why.

*Full write-up: [`model-equality-testing/FINDINGS.md`](model-equality-testing/FINDINGS.md).*

---

## 3. Machine unlearning: reading the metric

### The problem

A ViT-B/16 classifier must forget 3,500 of its training images, without access to the data it should
keep. The score compares the edited model with the original, which memorized those images, and with
"gold" models that never saw them.

### The state of the art

The usual toolbox: fine-tune on the forget set with a reversed loss (gradient ascent, or negative
gradient), distill from the original while pushing away from the forget set (SCRUB, Kurmanji et al.,
2023), and evaluate against retrained reference models, as in the NeurIPS 2023 Machine Unlearning
Challenge.

### What we did

We tried the toolbox first: a head-only update, last-block fine-tuning, negative gradient. Everything
scored **0.0**, for hours.

The breakthrough came from reading the metric instead of changing the model. It normalizes by the gap
between the memorizing original and the gold models, and our careful edits had moved the forget-set loss
from 0.0003 to 0.0006. On that scale, that was worth about one hundred-thousandth, rounded to zero. We were
being far too gentle.

So we went much further: distill the model toward its own outputs minus a penalty on the class it knew by
heart, on every augmented view, with a strength we could dial up afterwards. Then each step was an
observation:

- making the loss heavier on low-margin images was the only change that kept helping, which suggested the
  gold models are confidently wrong on some atypical images;
- generated in-domain images let us protect what the model should keep, without the real retain set;
- sharper targets gave the largest single gain;
- a dedicated loss on the hardest images, followed by a short repair, pushed further;
- and, as in the watermark task, averaging models trained with different seeds was the most robust final
  gain.

From 0.0 to **0.3742**, one validated step at a time.

| Step | Public score |
|---|---|
| Head-only, last block, negative gradient | 0.0 |
| Delta-shift distillation | 0.0692 |
| Heavier loss tail on low-margin images | 0.0956 |
| Generated in-domain retention | 0.1097 |
| Sharpened targets | 0.2088 |
| Depth loss on the hardest images + repair | 0.2431 |
| Wider depth band | 0.3044 |
| Head scaling + three-seed soup | 0.3572 |
| Final round (image siblings, audit of altered images) | **0.3742** |

*Full log with every submission: [`unlearning/EXPERIMENTS.md`](unlearning/EXPERIMENTS.md).*

---

## What we take away

- **Read the metric before the model.** It explained why the small region decides everything in
  watermark localization, and why we were stuck at zero in unlearning.
- **Use what you know.** Knowing the hidden message turned a guessing problem into a testing problem.
- **Validate out of sample, always.** A held-out fold, practice endpoints, decision rules written before
  the result. The public score only confirmed.
- **A measured failure is a result.** It tells you where to stop looking, and where the remaining points are.
- **Average models that disagree.** It gave us our best score on two of the three tasks.

---

## Running the code

Jobs ran on the JURECA cluster (Jülich), project `training2666`. The cluster allows one 4-GPU node per
team at a time; `watermarking-localization/scripts/_common.sh` refuses a second job. Each task folder has
its own setup, Slurm scripts and `EXPERIMENTS.md`.

Datasets, model weights, caches and outputs are never committed (see `.gitignore`). Every experiment has
an ID in its task's log, referenced in commit messages.
