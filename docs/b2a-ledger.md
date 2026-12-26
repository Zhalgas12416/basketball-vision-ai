# B.2A experiment ledger

Base revision 2b64861. All production code unchanged. Private evidence stays
in work/b2a alongside the checkout. No private labels or videos belong in Git.

| Work | Evidence | Result |
|---|---|---|
| Profile fresh rendered 120-frame interval | profile, short_cpu.json, short/summary.json | 90.19 s monitored, 49.57 s network forward, 21.16 s frame iteration including conversion, 7.19 s render including nested calls. Timings overlap. |
| OpenCV thread counts | threads4.json, threads24.json | 89.75 vs 89.84 s. Same trajectory, player and timeline tables. Neither short run had any event. One observation per setting, concurrent system load. |
| Five-minute event replay | events_result.txt, events/events.json | 0.986 s on existing analytics. All three event records equal, scoring 1.14 ms. No inference or video render. |
| Selective video read | events_check.py, events_result.txt | 28.12 vs 1.74 s, all 120 PTS and decoded BGR hashes matched. No general variable-rate guarantee. |
| Warm CUDA stage sampling | transfers.csv, gpu.log | Median 2.68 ms blob, 1.46 ms upload and binding, 12.00 ms forward, 0.28 ms download, 0.95 ms decode. Synchronized API times include overhead. |
| Fixed-tile cache | verified.npz, build2.txt | 74.81 s build including startup of detector, 16824 bytes. Raw float32 tensor payload would be 326592000 bytes. |
| Three-cutoff verification | fresh.json, verify.txt | All 324 decisions and metrics matched. Source hashing and validation 0.45 to 0.79 s. |
| CPU and storage trials | verify.txt | Vectorized selection 6.83 vs 80.89 ms for 500 loops. Four threads slowed 91 warm trials from 31 to 46 ms. Compression reduced array storage but cost more CPU. |
| Early stop | verify.txt | Optimistic F1 bound skipped 1100 of 5460 development rows with identical winner. No time benefit on this small set. |
| Annotation trials | verify.txt | On frozen B.1 labels, disagreement alone queued 51 of 108 and omitted 29 tile errors. Union with uncertainty queued 95 and omitted zero observed errors. No human timing or independent adjudication. |
| Interrupted build | build.txt, tests/test_threshold_replay.py | Windows hard links failed. Changed to no-overwrite rename on Windows. Code change during capture invalidated the first build. |

Amdahl bound for the profiled sample: even eliminating all forward calls leaves
40.62 s, or at most 2.22x from that change alone. Further savings require reducing
decode passes and other costs. Reuse saved geometry and analytics only for
downstream experiments with identical upstream assumptions. Do not automatically
carry over player features or camera transformations to new footage.

Remaining evidence: a timed and independently graded human review trial,
a dedicated per-process VRAM trace, and longer fresh production comparisons.
Keep threshold choices on development data. Do not tune on the cross-game sample.

## Matched CUDA sweep

108 frozen frames, nine clips across two games. Twelve cutoffs 0.05 to 0.60
inclusive in steps of 0.05. No model or threshold selection from pooled results.
Local evidence in matched.py, twelve.py, sweep_output.json, twelve.json,
replay0 through replay2 logs and telemetry, proof.py and proof.txt.
The monitor and result writer both targeted twelve.json. A watcher captured
the result before telemetry replaced it. All 12 rows were verified.
The committed verifier compares in memory without that intermediate file.

* Separate inference passes in one process took 204.022 s including startup
  and 145.758 s summed across the warm loops. One fresh trial, 7776 tile
  inferences excluding warmup. Validated replay wall times were 1.363, 1.348,
  1.346 s including imports and hashing. The same process monitor polls about
  every 0.67 s, limiting precision on short runs.
* 151.3x versus independent passes, or 108.1x using just the warm fresh loops
  divided by median full replay wall time. All 1296 choices including scores,
  coordinates and abstentions, and all quality metrics matched exactly.
  Equivalent throughput at these batch sizes is 212 vs 32040 cutoffs/hour,
  extrapolated. The first cache build costs 74.81 s before reuse.
* Fresh GPU sweep peaked at 2047 MiB process working set and sampled
  1839 MiB device-wide VRAM. Mean GPU utilization 49%, CPU 0.98 core,
  process reads 39.1 MiB/s. Short CPU run peaked at 967 MiB working set,
  1725 MiB device-wide, 4.68 CPU cores and 171.5 MiB/s logical reads.
  Replay used no detector. Polling is too sparse for reliable replay peaks.
  These are logical I/O counters and sampled device totals, not physical disk
  bandwidth or process-specific GPU allocation.
* Short CPU profile also showed 0.436 s blob creation, 0.034 s exclusive
  player association, 0.002 s reconstruction and about 0.012 s parquet writes.
  Event replay tested three review records. There were no confirmed events
  to establish general event agreement. No fresh end-to-end gain demonstrated.

## Other decisions

B.1 bench.txt warm medians per crop were 288.62 ms OpenCV CPU, 16.21 ms CUDA
FP32, 13.44 ms half model and 15.76 ms batch six. B.2A resources.py compared
the saved outputs on 12 crops. All methods selected 9 detections at 0.15,
with zero presence disagreements. Maximum box-coordinate deviations vs FP32
were 0.0049, 0.0814 and 0.0030 px respectively for CPU, half and batch.
Raw tensors differed. Retain the original backend and precision for exact replay.
The sample cannot establish precision equivalence on new footage.

Uncompressed array write took 6.9 us vs 206 us compressed (15680 vs 2401
bytes without manifest). Keep the small candidate array uncompressed.
Do not persist feature maps or raw heads for cutoff-only trials. Motion-guided
crops can depend on previous decisions and require a new run if those change.

Every third frame omitted 46 of 69 observed tile errors. Uncertainty alone
queued 77 and omitted 8. The combined queue reduces count by 12% on this
pilot only. Preserve blind evaluation. To measure actual human time and error,
randomize comparable development clips between blind and assisted annotation,
time active work, and compare to separately adjudicated labels. No timed
paired human data were available. Do not infer labor savings from queue size.

## Existing shared-work comparison and stop point

shared_live.py ran the original Search tiles policy with one fresh detector
call per unique tile, shared across all twelve cutoffs. All 1296 choices
matched. The monitored process including final comparison took 70.455 s
(68.370 s loop including first inference). This is about 52.3x versus a
previously built cache, or 613 vs 32040 configurations/hour. A 100x result
at this baseline needs replay below 0.705 s. The observed median is 1.348 s.
There is no 100x proof relative to shared work or the production pipeline.
One-off sweeps should keep sharing crops. Reuse validated candidates on
subsequent sweeps. Next action if reopened is a repeated paired timing trial
with finer wall clocks and a timed human study. No deployment changes.
426 tests passed in tests_final.log. Lint passed on the three Python files.
