# C2AW — fixed high-resolution tile exploration (failed)

C2AV showed only 43.6% recall at full 640px width and a median 4.67px effective ball size. Four overlapping 1280×1280 views, x=0,896,1792,2560; y=384, resized to 640, cover the visible court; same 100 now-exposed frames and frozen COCO YOLOX-S. Primary tile-only player .50 and ball .35, merged IoU .50 NMS, six-pixel internal seam rejection, highest ball score. Secondary identical cache with nominal C2AV court gate. No frame selection changes, tuning, training, or GPU. Source frozen bd47e68; 56 pre-inference tests passed.

| Policy | TP | FP | FN | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| C2AV full frame | 436 | 139 | 564 | 43.6% | 75.83% |
| C2AW tiles | 664 | 1353 | 336 | 66.4% | 32.92% |
| C2AW tiles + gate | 645 | 505 | 355 | 64.5% | 56.09% |

Tiles raise recall by 22.8 percentage points, but fail the 80%/80% diagnostic target; court gate removes 848 false positives and 19 matched players. No production adoption. Ball: seven predictions, six within 16 native px and one incorrect; median emitted center error 2.12 px, 93 no detection. 6% annotated-frame hit rate does not meet 20 hits. Visibility not labelled, no absence cohort. First/last raw frames show slight camera drift, so absolute court gating is additionally uncertain. Not evidence of generalization; current camera exposed during development.

400 CPU forwards, 65.63s inference, total 79.32s. Cache SHA 1ad479dd7beaeee0066d95abffe4ba8418e9cfe35de898a8802a689e82f439f2; prereg SHA 1e4553aa0d9c512365b66d9c676b812ddf48d57e9d072cb1b8e8a8b8304c7981; report SHA 21eeaab502d278446b48595776e8a5b3178ce4c61b7c3b9b0b9518f3b63c4c53.

Next hypothesis: generic person detector cannot distinguish players/officials/bench members. Existing pinned basketball YOLOX-M distinguishes player action classes and referee explicitly. A small paired comparison at identical scale tests taxonomy/model, rather than another purely geometric filter. No new training. Compare a fixed 25-frame subset; do not claim independent validation on this exposed clip.
