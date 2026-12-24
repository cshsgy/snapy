| arm | N | C | X | C_s | C+C_s | cond | X valid | D | R | A(N) | excess | excess/A | A(N) pass | E_max | S+K+2u64 | per-step pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| keyon32 | 1 | 0.0270 | 0.0270 | 0.0264 | 0.0534 | True | True (3/3/3) | 1.240e-02 | 1.0003 | 8.716e-08 | 3.223e-08 | 0.370 | PASS | 1.886e-08 | 8.713e-08 | PASS |
| keyon32 | 100 | 0.0351 | 0.0351 | 0.0347 | 0.0699 | True | True (300/300/300) | 1.240e-02 | 1.0134 | 3.414e-06 | 5.793e-08 | 0.017 | PASS | 2.287e-08 | 9.416e-08 | PASS |
| keyon32tr32 | 1 | 0.0270 | 0.0270 | 0.0264 | 0.0534 | True | True (3/3/3) | 1.240e-02 | 1.0003 | 4.438e-07 | 7.173e-08 | 0.162 | PASS | 5.612e-08 | 4.437e-07 | PASS |
| keyon32tr32 | 100 | 0.0351 | 0.0351 | 0.0347 | 0.0699 | True | True (300/300/300) | 1.240e-02 | 1.0134 | 2.835e-05 | 8.596e-07 | 0.030 | PASS | 1.139e-07 | 4.568e-07 | PASS |
| keyon64 | 1 | 0.0270 | 0.0270 | 0.0264 | 0.0534 | True | True (3/3/3) | 1.240e-02 | 1.0003 | 1.087e-15 | 2.135e-16 | 0.196 | PASS | 2.135e-16 | 1.309e-15 | PASS |
| keyon64 | 100 | 0.0351 | 0.0351 | 0.0347 | 0.0699 | True | True (300/300/300) | 1.240e-02 | 1.0134 | 6.751e-14 | 3.558e-15 | 0.053 | PASS | 4.355e-16 | 1.328e-15 | PASS |
| keyoff64 | 1 | 0.0270 | 0.0270 | 0.0264 | 0.0535 | True | True (3/3/3) | 0.000e+00 | 1.0003 | 1.432e-15 | 2.300e-16 | 0.161 | PASS | 2.300e-16 | 1.654e-15 | PASS |
| keyoff64 | 100 | 0.0351 | 0.0351 | 0.0347 | 0.0699 | True | True (300/300/300) | 0.000e+00 | 1.0134 | 1.247e-13 | 2.419e-15 | 0.019 | PASS | 4.432e-16 | 1.673e-15 | PASS |
control keyon32 N=1: excess 9.015e-08 vs A(N) of the bounded run 8.716e-08 -> breaks A(N): the limiter acts
control keyon32 N=100: excess 2.047e-02 vs A(N) of the bounded run 3.414e-06 -> breaks A(N): the limiter acts
control keyon32tr32 N=1: excess 1.238e-07 vs A(N) of the bounded run 4.438e-07 -> inside A(N): upper bound NOT exercised at this N
control keyon32tr32 N=100: excess 2.047e-02 vs A(N) of the bounded run 2.835e-05 -> breaks A(N): the limiter acts
control keyon64 N=1: excess 6.043e-08 vs A(N) of the bounded run 1.087e-15 -> breaks A(N): the limiter acts
control keyon64 N=100: excess 2.047e-02 vs A(N) of the bounded run 6.751e-14 -> breaks A(N): the limiter acts
control keyoff64 N=1: excess 6.043e-08 vs A(N) of the bounded run 1.432e-15 -> breaks A(N): the limiter acts
control keyoff64 N=100: excess 2.047e-02 vs A(N) of the bounded run 1.247e-13 -> breaks A(N): the limiter acts
