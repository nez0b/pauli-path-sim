# P3 Pauli propagation experiments

Ground truth (30 qubits): `100010101100001101111100011100`.

All runs use truncation_mode=absolute unless noted. Qubits: 0–4 (5 qubits) or 0–29 (30 qubits).

| delta   | max_terms | weight | backend   | qubits | time (s) | HD   | accuracy | peak_terms  | notes |
|---------|-----------|--------|-----------|--------|----------|------|----------|-------------|------|
| 1e-3    | 1e6       | —      | cuda      | 0–4    | 2.5      | 3/5  | 40%      | 279,336     | |
| 5e-4    | 1e6       | —      | cuda      | 0–4    | 2.8      | 3/5  | 40%      | 1,111,877   | |
| 1e-4    | 1e6       | —      | cuda      | 0–4    | 0.9      | 3/5  | 40%      | 2,334,279   | |
| 5e-5    | 1e6       | —      | cuda      | 0–4    | 0.7      | 1/5  | 80%      | 2,117,063   | bits=10101 |
| 1e-4    | 2e6       | —      | cuda      | 0–4    | 1.0      | 2/5  | 60%      | 4,840,755   | |
| 1e-4    | 5e6       | —      | cuda      | 0–4    | 2.4      | 3/5  | 40%      | 10,989,375  | |
| 5e-5    | 2e6       | —      | cuda      | 0–4    | 0.9      | 3/5  | 40%      | 3,613,610   | |
| 5e-5    | 5e6       | —      | cuda      | 0–4    | 1.7      | 2/5  | 60%      | 11,533,614  | |
| 5e-5    | 10e6      | —      | cuda      | 0–4    | 3.6      | 1/5  | 80%      | 21,752,685  | bits=10000 |
| 2e-5    | 2e6       | —      | cuda      | 0–4    | 1.0      | 1/5  | 80%      | 4,725,262   | bits=10101 |
| 1e-5    | 5e6       | —      | cuda      | 0–4    | 1.2      | 1/5  | 80%      | 10,091,244  | bits=10101 |
| 5e-6    | 5e6       | —      | cuda      | 0–4    | 1.1      | 1/5  | 80%      | 9,303,914   | bits=10101 |
| 2e-6    | 10e6      | —      | cuda      | 0–4    | 1.8      | 1/5  | 80%      | 20,074,316  | bits=10101 |
| 1e-6    | 10e6      | —      | cuda      | 0–4    | 1.5      | 1/5  | 80%      | 18,041,815  | bits=10101 |
| 1e-6    | 20e6      | —      | cuda      | 0–4    | 2.9      | 1/5  | 80%      | 36,929,746  | bits=10101 |
| **2e-5**| **2e6**   | **—**  | **cuda** | **0–29**| **9.9** | **11/30** | **63.3%** | **5,232,553** | full scan |
| 2e-5    | 2e6       | —      | pauli_prop | 0–29 | 2467.9  | 15/30 | 50.0% | 2,000,000 | Rust, no weight; predicted all 1s |
| 2e-5    | 2e6       | 5      | numpy     | 0–29 | | | | | |
| 2e-5    | 2e6       | 10     | numpy     | 0–29 | | | | | |
| 2e-5    | 2e6       | 15     | numpy     | 0–29 | | | | | |
| 1e-6    | 20e6      | —      | cuda      | 0–29 | 18.6    | 14/30 | 53.3% | 45,826,399 | full scan |
| 1e-6    | 50e6      | —      | cuda      | 0–29 | 42.9    | 12/30 | 60.0% | 112,576,887 | full scan |
| 1e-6    | 100e6     | —      | cuda      | 0–29 | 90.5    | 14/30 | 53.3% | 195,793,440 | full scan |
| 5e-7    | 20e6      | —      | cuda      | 0–29 | 17.7    | 11/30 | 63.3% | 41,662,043 | full scan |
| 5e-7    | 50e6      | —      | cuda      | 0–29 | 36.8    | 15/30 | 50.0% | 125,811,734 | full scan |
| 5e-7    | 100e6     | —      | cuda      | 0–29 | 85.9    | 13/30 | 56.7% | 206,302,115 | full scan |
| 2e-7    | 20e6      | —      | cuda      | 0–29 | 16.7    | 12/30 | 60.0% | 36,061,063 | full scan |
| 2e-7    | 50e6      | —      | cuda      | 0–29 | 32.3    | 12/30 | 60.0% | 113,263,422 | full scan |
| 1e-7    | 20e6      | —      | cuda      | 0–29 | 12.4    | 15/30 | 50.0% | 39,353,695 | full scan |
| 1e-6    | 500e6     | —      | cuda      | 0–29 | 94.3    | 15/30 | 50.0% | 0          | full scan; peak=0, predicted all 1s |

## Column key

- **delta**: coefficient truncation threshold (absolute).
- **max_terms**: cap on Pauli terms per qubit.
- **weight**: max Pauli weight (numpy only); — = not used / not supported.
- **backend**: `cuda` | `pauli_prop` (Rust) | `numpy`.
- **qubits**: range of qubit indices.
- **time (s)**: wall-clock seconds for full run.
- **HD**: Hamming distance (wrong bits) over number of qubits.
- **accuracy**: (qubits − HD) / qubits × 100%.
- **peak_terms**: max terms seen over all qubits in that run.

## How to update

Append or edit rows as new runs complete. Replace `(run pending)` with measured time, HD, accuracy, peak_terms.
