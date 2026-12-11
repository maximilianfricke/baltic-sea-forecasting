# Time breakdown of one training step (ms, median of measured steps)

Phases are timed with the GPUs synchronised between them. Kernel times are summed per step on each GPU; communication includes time spent waiting for other GPUs.

| Case | Strategy | Forward | Backward | Gradient all-reduce | Optimizer | Kernels: communication (mean / busiest GPU) | matrix multiply | other |
|---|---|---|---|---|---|---|---|---|
| bd-w128-2gpu | Model-optimised bands | 200 | 437 | 7 | 12 | 37 / 38 | 269 | 346 |
| bd-w128-2gpu | RCB (old default) | 229 | 480 | 7 | 12 | 168 / 302 | 270 | 377 |
| bd-w128-4gpu | Model-optimised bands | 119 | 245 | 8 | 13 | 143 / 191 | 140 | 189 |
| bd-w128-4gpu | RCB (old default) | 128 | 264 | 9 | 13 | 159 / 254 | 140 | 197 |
| bd-w256-4gpu | Model-optimised bands | 210 | 472 | 17 | 14 | 70 / 85 | 344 | 319 |
| bd-w256-4gpu | RCB (old default) | 233 | 520 | 19 | 14 | 204 / 412 | 346 | 318 |
| bd-w64-1gpu | RCB (old default) | 300 | 551 | 8 | 14 | 9 / 9 | 254 | 473 |
| bd-w64-2gpu | Model-optimised bands | 126 | 263 | 7 | 12 | 36 / 58 | 137 | 239 |
| bd-w64-2gpu | RCB (old default) | 168 | 307 | 7 | 12 | 133 / 252 | 133 | 280 |
| bd-w64-4gpu | Model-optimised bands | 103 | 209 | 9 | 13 | 239 / 317 | 72 | 140 |
| bd-w64-4gpu | RCB (old default) | 105 | 206 | 8 | 13 | 257 / 379 | 73 | 149 |
