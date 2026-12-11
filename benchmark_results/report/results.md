# Benchmark results

Studies: benchmark_results/scaling-1deg, benchmark_results/scaling-1gpu, benchmark_results/scaling-025, benchmark_results/capacity, benchmark_results/settings-1deg, benchmark_results/settings-extra, benchmark_results/breakdown, benchmark_results/breakdown-1gpu, benchmark_results/breakdown-w64, benchmark_results/transformer

| Case | GPUs | Res. | Width | Rollout | Batch | Ckpt | Backend | Strategy | Median ms | p20 ms | Run medians | Peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bd-w128-2gpu | 2 | 1° | 128 | 1 | 1 | on | physicsnemo | Model-optimised bands | 656.8 | 643.0 | 643, 657, 661 | 7.25 |
| bd-w128-2gpu | 2 | 1° | 128 | 1 | 1 | on | physicsnemo | RCB (old default) | 727.0 | 725.6 | 739, 725, 727 | 7.73 |
| bd-w128-4gpu | 4 | 1° | 128 | 1 | 1 | on | physicsnemo | Model-optimised bands | 385.5 | 383.2 | 383, 385, 386 | 3.72 |
| bd-w128-4gpu | 4 | 1° | 128 | 1 | 1 | on | physicsnemo | RCB (old default) | 412.8 | 401.9 | 413, 402, 418 | 4.05 |
| bd-w256-4gpu | 4 | 1° | 256 | 1 | 1 | on | physicsnemo | Model-optimised bands | 713.5 | 708.1 | 707, 713, 715 | 7.35 |
| bd-w256-4gpu | 4 | 1° | 256 | 1 | 1 | on | physicsnemo | RCB (old default) | 783.5 | 776.9 | 777, 782, 790 | 8.07 |
| bd-w64-1gpu | 1 | 1° | 64 | 1 | 1 | on | physicsnemo | RCB (old default) | 874.1 | 750.2 | 749, 874, 877 | 7.41 |
| bd-w64-2gpu | 2 | 1° | 64 | 1 | 1 | on | physicsnemo | Model-optimised bands | 407.4 | 405.8 | 406, 410, 407 | 3.77 |
| bd-w64-2gpu | 2 | 1° | 64 | 1 | 1 | on | physicsnemo | RCB (old default) | 493.6 | 492.1 | 494, 492, 495 | 3.99 |
| bd-w64-4gpu | 4 | 1° | 64 | 1 | 1 | on | physicsnemo | Model-optimised bands | 331.7 | 328.9 | 331, 333, 329 | 1.92 |
| bd-w64-4gpu | 4 | 1° | 64 | 1 | 1 | on | physicsnemo | RCB (old default) | 332.1 | 330.7 | 339, 331, 331 | 2.11 |
| w320-4gpu | 4 | 1° | 320 | 1 | 1 | on | physicsnemo | Model-optimised bands | 941.8 | 941.2 | 942 | 9.21 |
| q64-2gpu | 2 | 0.25° | 64 | 1 | 1 | on | physicsnemo | RCB (old default) | 824.6 | 820.7 | 821, 825, 826 | 8.08 |
| q64-2gpu | 2 | 0.25° | 64 | 1 | 1 | on | physicsnemo | Model-optimised, refined | 836.7 | 830.0 | 829, 837, 837 | 7.87 |
| q64-2gpu | 2 | 0.25° | 64 | 1 | 1 | on | physicsnemo | Model-optimised bands | 837.8 | 833.4 | 838, 833, 840 | 7.89 |
| q64-3gpu | 3 | 0.25° | 64 | 1 | 1 | on | physicsnemo | Model-optimised, refined | 505.4 | 502.1 | 502, 506, 505 | 5.29 |
| q64-3gpu | 3 | 0.25° | 64 | 1 | 1 | on | physicsnemo | Model-optimised bands | 577.2 | 498.0 | 498, 577, 578 | 5.33 |
| q64-3gpu | 3 | 0.25° | 64 | 1 | 1 | on | physicsnemo | RCB (old default) | 613.9 | 610.7 | 611, 614, 619 | 5.76 |
| q64-4gpu | 4 | 0.25° | 64 | 1 | 1 | on | physicsnemo | Model-optimised, refined | 430.6 | 429.0 | 429, 431, 431 | 4.03 |
| q64-4gpu | 4 | 0.25° | 64 | 1 | 1 | on | physicsnemo | Model-optimised bands | 437.6 | 436.8 | 437, 438, 438 | 4.08 |
| q64-4gpu | 4 | 0.25° | 64 | 1 | 1 | on | physicsnemo | RCB (old default) | 447.9 | 447.1 | 447, 448, 449 | 4.22 |
| q128-3gpu | 3 | 0.25° | 128 | 1 | 1 | on | physicsnemo | Model-optimised, refined | 802.4 | 800.6 | 802 | 9.38 |
| q128-3gpu | 3 | 0.25° | 128 | 1 | 1 | on | physicsnemo | Model-optimised bands | 803.1 | 799.7 | 803 | 9.43 |
| q128-4gpu | 4 | 0.25° | 128 | 1 | 1 | on | physicsnemo | Model-optimised, refined | 696.6 | 692.0 | 707, 692, 697 | 7.12 |
| q128-4gpu | 4 | 0.25° | 128 | 1 | 1 | on | physicsnemo | Model-optimised bands | 698.0 | 697.5 | 698, 698, 700 | 7.17 |
| q128-4gpu | 4 | 0.25° | 128 | 1 | 1 | on | physicsnemo | Per-layer split (Max) | 703.5 | 703.2 | 703, 704, 708 | 7.13 |
| q128-4gpu | 4 | 0.25° | 128 | 1 | 1 | on | physicsnemo | Per-layer RCB (Alex) | 722.2 | 719.4 | 719, 722, 723 | 7.46 |
| q128-4gpu | 4 | 0.25° | 128 | 1 | 1 | on | physicsnemo | RCB (old default) | 722.5 | 716.8 | 717, 723, 724 | 7.45 |
| q128-4gpu | 4 | 0.25° | 128 | 1 | 1 | on | physicsnemo | METIS on mesh 0 (Nils) | 736.5 | 730.8 | 731, 737, 739 | 8.22 |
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
| w64-1gpu | 1 | 1° | 64 | 1 | 1 | on | physicsnemo | RCB (old default) | 843.8 | 720.5 | 720, 844, 849 | 7.41 |
| w64-original | 1 | 1° | 64 | 1 | 1 | on | None | Original (1 GPU) | 839.2 | 838.4 | 839 | 7.37 |
| w128-2gpu-p2p | 2 | 1° | 128 | 1 | 1 | on | p2p | RCB (old default) | 712.8 | 705.5 | 705, 713, 714 | 7.71 |
| w128-2gpu-p2p | 2 | 1° | 128 | 1 | 1 | on | p2p | Model-optimised bands | 713.1 | 712.6 | 713, 713, 714 | 7.23 |
| w128-nockpt | 4 | 1° | 128 | 1 | 1 | off | physicsnemo | Model-optimised bands | 245.5 | 244.2 | 244, 246, 249 | 3.72 |
| w128-nockpt | 4 | 1° | 128 | 1 | 1 | off | physicsnemo | RCB (old default) | 262.9 | 261.5 | 263, 261, 269 | 4.04 |
| ar4 | 4 | 1° | 256 | 4 | 1 | on | physicsnemo | Model-optimised bands | 2894.5 | 2734.8 | 2733, 2909, 2913 | 7.48 |
| ar4 | 4 | 1° | 256 | 4 | 1 | on | physicsnemo | RCB (old default) | 3216.0 | 3044.9 | 3039, 3237, 3220 | 8.21 |
| nockpt | 4 | 1° | 256 | 1 | 1 | off | physicsnemo | Model-optimised bands | 486.2 | 483.2 | 483, 486, 489 | 7.35 |
| nockpt | 4 | 1° | 256 | 1 | 1 | off | physicsnemo | RCB (old default) | 534.9 | 530.2 | 529, 535, 538 | 8.08 |
| p2p | 4 | 1° | 256 | 1 | 1 | on | p2p | Model-optimised bands | 722.2 | 719.5 | 719, 722, 726 | 7.33 |
| p2p | 4 | 1° | 256 | 1 | 1 | on | p2p | RCB (old default) | 797.0 | 780.0 | 779, 797, 805 | 8.05 |
| q128-ar4 | 4 | 0.25° | 128 | 4 | 1 | on | physicsnemo | Model-optimised, refined | 2790.4 | 2788.3 | 2843, 2788, 2790 | 8.04 |
| q128-ar4 | 4 | 0.25° | 128 | 4 | 1 | on | physicsnemo | RCB (old default) | 2894.2 | 2890.6 | 2890, 2894, 2895 | 8.36 |
| q128-ar7 | 4 | 0.25° | 128 | 7 | 1 | on | physicsnemo | Model-optimised, refined | 4913.9 | 4883.6 | 4987, 4884, 4899 | 8.91 |
| q128-ar7 | 4 | 0.25° | 128 | 7 | 1 | on | physicsnemo | RCB (old default) | 5076.9 | 5061.9 | 5062, 5078, 5091 | 9.22 |
| w128-ar4 | 4 | 1° | 128 | 4 | 1 | on | physicsnemo | Model-optimised bands | 1440.9 | 1423.2 | 1423, 1441, 1445 | 3.80 |
| w128-ar4 | 4 | 1° | 128 | 4 | 1 | on | physicsnemo | RCB (old default) | 1519.6 | 1497.6 | 1497, 1519, 1520 | 4.12 |
| w128-batch2 | 4 | 1° | 128 | 1 | 2 | on | physicsnemo | Model-optimised bands | 694.4 | 691.5 | 691, 694, 695 | 7.00 |
| w128-batch2 | 4 | 1° | 128 | 1 | 2 | on | physicsnemo | RCB (old default) | 739.9 | 734.0 | 734, 740, 741 | 7.70 |
| w128-2gpu | 2 | 1° | 128 | 1 | 1 | on | physicsnemo | Model-optimised bands | 303.5 | 302.7 | 303, 303, 304 | 3.64 |
| w128-2gpu | 2 | 1° | 128 | 1 | 1 | on | physicsnemo | lon_bands | 305.6 | 304.8 | 305, 305, 307 | 3.68 |
| w128-2gpu | 2 | 1° | 128 | 1 | 1 | on | physicsnemo | RCB (old default) | 313.2 | 312.5 | 313, 313, 314 | 3.89 |
| w128-4gpu | 4 | 1° | 128 | 1 | 1 | on | physicsnemo | RCB (old default) | 281.3 | 280.8 | 281, 281, 282 | 2.04 |
| w128-4gpu | 4 | 1° | 128 | 1 | 1 | on | physicsnemo | lon_bands | 281.6 | 280.6 | 281, 282, 282 | 1.91 |
| w128-4gpu | 4 | 1° | 128 | 1 | 1 | on | physicsnemo | Model-optimised bands | 282.0 | 281.5 | 282, 283, 282 | 1.88 |
| w256-4gpu | 4 | 1° | 256 | 1 | 1 | on | physicsnemo | Model-optimised bands | 315.5 | 314.9 | 316, 315, 316 | 3.63 |
| w256-4gpu | 4 | 1° | 256 | 1 | 1 | on | physicsnemo | lon_bands | 316.3 | 315.8 | 316, 316, 317 | 3.73 |
| w256-4gpu | 4 | 1° | 256 | 1 | 1 | on | physicsnemo | RCB (old default) | 324.8 | 324.4 | 325, 325, 325 | 3.99 |

Out of memory: ar4-batch2, ar4-nockpt, batch2, bd-w128-1gpu, q128-2gpu, q128-3gpu, q128-original, q64-original, q96-original, w128-1gpu, w128-ar4-nockpt, w128-original, w160-original, w192-1gpu, w192-2gpu, w192-original, w256-2gpu, w256-3gpu, w256-original, w384-4gpu, w96-original
