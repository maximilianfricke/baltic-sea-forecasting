# Benchmark results

Studies: benchmark_results/scaling-1deg

| Case | GPUs | Res. | Width | Rollout | Batch | Ckpt | Backend | Strategy | Median ms | p20 ms | Run medians | Peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w64-2gpu | 2 | 1° | 64 | 1 | 1 | on | physicsnemo | Model-optimised bands | 378.6 | 377.6 | 378, 382, 379 | 3.77 |
| w64-2gpu | 2 | 1° | 64 | 1 | 1 | on | physicsnemo | RCB (old default) | 470.9 | 469.0 | 469, 471, 474 | 3.99 |
| w64-3gpu | 3 | 1° | 64 | 1 | 1 | on | physicsnemo | Model-optimised bands | 315.8 | 313.9 | 314, 316, 316 | 2.52 |
| w64-3gpu | 3 | 1° | 64 | 1 | 1 | on | physicsnemo | RCB (old default) | 364.0 | 361.1 | 364, 365, 361 | 3.02 |
| w64-4gpu | 4 | 1° | 64 | 1 | 1 | on | physicsnemo | Model-optimised bands | 279.0 | 277.9 | 278, 279, 280 | 1.92 |
| w64-4gpu | 4 | 1° | 64 | 1 | 1 | on | physicsnemo | RCB (old default) | 279.8 | 279.1 | 281, 280, 279 | 2.11 |
| w128-2gpu | 2 | 1° | 128 | 1 | 1 | on | physicsnemo | Model-optimised bands | 638.3 | 624.7 | 625, 638, 641 | 7.25 |
| w128-2gpu | 2 | 1° | 128 | 1 | 1 | on | physicsnemo | RCB (old default) | 708.5 | 706.6 | 720, 706, 708 | 7.73 |
| w128-3gpu | 3 | 1° | 128 | 1 | 1 | on | physicsnemo | Model-optimised bands | 474.8 | 474.3 | 474, 475, 475 | 4.90 |
| w128-3gpu | 3 | 1° | 128 | 1 | 1 | on | physicsnemo | RCB (old default) | 554.3 | 550.6 | 551, 554, 556 | 5.79 |
| w128-4gpu | 4 | 1° | 128 | 1 | 1 | on | physicsnemo | Model-optimised bands | 361.9 | 358.8 | 359, 362, 366 | 3.72 |
| w128-4gpu | 4 | 1° | 128 | 1 | 1 | on | physicsnemo | RCB (old default) | 386.5 | 380.8 | 386, 381, 398 | 4.05 |
| w192-3gpu | 3 | 1° | 192 | 1 | 1 | on | physicsnemo | Model-optimised bands | 684.1 | 676.9 | 677, 684, 685 | 7.27 |
| w192-3gpu | 3 | 1° | 192 | 1 | 1 | on | physicsnemo | RCB (old default) | 795.6 | 788.6 | 788, 796, 801 | 8.64 |
| w192-4gpu | 4 | 1° | 192 | 1 | 1 | on | physicsnemo | Model-optimised bands | 524.2 | 519.0 | 519, 524, 524 | 5.50 |
| w192-4gpu | 4 | 1° | 192 | 1 | 1 | on | physicsnemo | RCB (old default) | 564.6 | 559.9 | 560, 565, 566 | 6.02 |
| w256-3gpu | 3 | 1° | 256 | 1 | 1 | on | physicsnemo | Model-optimised bands | 919.0 | 917.4 | 919 | 9.68 |
| w256-4gpu | 4 | 1° | 256 | 1 | 1 | on | physicsnemo | Model-optimised, refined | 708.6 | 693.3 | 693, 709, 754 | 7.35 |
| w256-4gpu | 4 | 1° | 256 | 1 | 1 | on | physicsnemo | Model-optimised bands | 714.1 | 700.2 | 700, 728, 725 | 7.34 |
| w256-4gpu | 4 | 1° | 256 | 1 | 1 | on | physicsnemo | Per-layer split (Max) | 722.5 | 699.0 | 699, 733, 736 | 7.50 |
| w256-4gpu | 4 | 1° | 256 | 1 | 1 | on | physicsnemo | METIS on mesh 0 (Nils) | 732.8 | 711.4 | 711, 747, 743 | 7.47 |
| w256-4gpu | 4 | 1° | 256 | 1 | 1 | on | physicsnemo | Per-layer RCB (Alex) | 736.5 | 708.1 | 708, 742, 751 | 7.42 |
| w256-4gpu | 4 | 1° | 256 | 1 | 1 | on | physicsnemo | RCB (old default) | 790.3 | 770.2 | 770, 805, 828 | 8.07 |

Out of memory: w192-2gpu, w256-2gpu, w256-3gpu
