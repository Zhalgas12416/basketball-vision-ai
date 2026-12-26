# B.3 Phase 4 | First controlled fit

Question for this pilot: does adapting one prediction head improve held-game
crop detection at 0.35 confidence? Keep the original detector. Objectness
gained four hits and four false positives. The classifier lost two hits.

## Experiment ledger

Use the reviewed private ball-v2 snapshot. Game 2 was excluded. Rotate
Games 4, 1 and 3 as validation with 493, 67 and 70 images respectively.
Each fit starts from the same pinned YOLOX-M weights. No checkpoint
selection, learning rate search or production integration. Four background
crops all come from Game 4. Assisted labels, positive-conditioned crops,
related frames, asymmetric game sizes and only three games limit inference.

From the repository root in an environment containing CUDA PyTorch, ONNX,
OpenCV and NumPy, run these commands in order. Use an empty runs/b3_fit for
extraction. Use a fresh run name for each fit. Files stay private.

    python -m evaluation.ball_features
    python -m evaluation.ball_fit first
    python -m evaluation.ball_replay first

A native BGR input (1,3,640,640) yields 8,400 decoded rows. Freeze the
network except the final basketball class row or the objectness row at
each stride. Save the top 64 objectness candidates per stride. Validate
the original decisions at both thresholds and reconstruct the logits from
192 input channels. For each arm fit 579 parameters on CPU in FP32 using
ten full-batch Adam steps at 0.001. A positive candidate has IoU >= 0.5.
A hard negative has IoU < 0.2, ball probability >= 0.25 and objectness
>= 0.01. Ignore other candidates. This is a custom binary loss on fixed
proposals. Objectness is shared with other classes and adapting it could
damage their scores. No other class accuracy was evaluated.

## Results

One prediction per crop, correct at IoU >= 0.50. A poorly located detection
on a positive counts as both a miss and a false positive. Pooled counts
weight the largest game most. These are crop-level measurements.

| Arm | Threshold | TP | FP | FN | F1 |
|---|---:|---:|---:|---:|---:|
| Original | 0.35 | 174 | 45 | 452 | 0.412 |
| Basketball class | 0.35 | 172 | 49 | 454 | 0.406 |
| Objectness | 0.35 | 178 | 49 | 448 | 0.417 |
| Original | 0.05 | 240 | 110 | 386 | 0.492 |
| Basketball class | 0.05 | 240 | 109 | 386 | 0.492 |
| Objectness | 0.05 | 246 | 117 | 380 | 0.497 |

Training loss decreased in all six fits. A repeat produced identical pooled
counts and maximum absolute parameter difference 2.99e-8 or less. Fresh
CUDA replay recomputed all logits on all 8,400 candidates and matched each
fold's TP and FP counts at both thresholds. The oracle using any valid
box before scoring can reach 579/626 at IoU >= 0.5. This is an upper bound
for these fixed boxes. Peak PyTorch reserved memory was 846 MiB during
extraction and 848 MiB during replay on an RTX 5060 Laptop GPU.

Next isolate class gating, confidence and ranking losses before changing
the backbone. Add diverse verified negatives before drawing conclusions
about false alarms. Full fine-tuning, augmentation, calibration, independent
test evaluation and deployment remain outside this first run.
