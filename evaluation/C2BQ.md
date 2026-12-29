# C2BQ: class-specific low ball confidence and inactive-role veto

**Fixed diagnostic failed.** C2BJ contained location-level candidate headroom, but top rank is not actual ball accuracy. User suggested lowering only ball confidence to .15–.25. Test one fixed .15 class-specific objectness times ball probability on sealed raw specialist tensors, top100 per tile; same native geometry and seam filtering. Contrast with original .35 class-winner outputs and optional inactive-role veto: ball center must not lie inside a static-rejected player box unless also inside retained player box. No airborne floor projection, no threshold search, detector call, training, GPU or new footage. Published positive location references, unknown ball visibility/absence; no operational precision claim.

| Arm | Hit <=16px | Wrong | Missing | Any-candidate location ceiling | Emitted-hit precision |
|---|---:|---:|---:|---:|---:|
| Original specialist | 4/25 | 0 | 21 | 4/25 | 100% |
| Class-specific .15 | 4/25 | 2 | 19 | 4/25 | 66.67% |
| .15 + inactive-role veto | 4/25 | 2 | 19 | 4/25 | 66.67% |

Lower confidence emits two more wrong locations, no additional correct proposals even with oracle selection among 38 surviving boxes. Static-veto removes none from this pool. Both arms fail fixed >=15/25 and >=80% emitted-hit gate. The broader raw ceiling did not translate into viable candidates at .15; correct low-ranked locations do not necessarily reflect meaningful detector evidence. No further threshold sweep. Prioritize authentic small-ball supervision and independent active-ball/visibility labeling, with motion/context evidence only after sufficient actual observed proposals. 16 focused CPU tests passed, source-only report/evaluation, no production behavior or merge.