# ShadowSeqLearning
Numerical results for the paper "Designing Shadow Tomography Protocols by Reinforcement Learning"

The code is written in the `Julia` programming language and uses the `ITensors.jl` package for quantum circuit evolution, and the `Flux.jl` package for machine learning optimization.

## Calculation Scripts
[EntFeaOpt.jl](EntFeaOpt.jl) and [EFShadow.jl](EFShadow.jl) are used to optimize the entanglement feature of random two-qubit gates using the gradient descent method.

- Fig. 3: the average scaling parameter versus the support size `k` for `N=9`, `L=4` and for
  `N=15`, `L=6`;
- the circuits predicted for the logical operators of the [[8,3,2]] color code;
- the comparison of the number of shadow-norm evaluations with simulated annealing (SA).
A recurrent neural network (RNN) generates a brick-wall circuit of the gates {I, SWAP, iSWAP} for a
given support of a Pauli operator. It is trained by reinforcement learning on the support sizes of
one parity (odd `k` or even `k`) and then predicts circuits for the support sizes of the other
parity. The quantity in the figure is `alpha = C^(1/k)`, where `C` is the squared shadow norm of the
Pauli operator with the predicted circuit.

## Files

| File | Content |
| --- | --- |
| `src/shadow_cost.c` | exact shadow norm of a Pauli operator for a given circuit |
| `shadow_cost.py` | Python interface to the C file, and a slow version with exact fractions used as a check |
| `model.py` | the RNN generator, the support encoder used for `N=15`, backpropagation and the Adam optimizer |
| `supports.py` | training, validation and test supports |
| `train.py` | training by reinforcement learning (Algorithm 1 of the Supplementary Material) |
| `evaluate.py` | predicts a circuit for every support with each trained model and builds the data of Fig. 3 |
| `plot_fig3.py` | plots Fig. 3 |
| `color_code.py` | predicts circuits for the logical operators of the [[8,3,2]] color code |
| `src/sa_search.c` | simulated annealing for the circuit of one support |
| `sa_compare.py` | runs SA for all supports of the unseen parity and compares its cost with that of the generator |
| `plot_sa.py` | plots the comparison with SA |
| `Data/` | trained models, validation curves, predicted circuits and the data of Fig. 3 |

## Reproducing Fig. 3

From the stored data:

    python plot_fig3.py

From the stored models (about one minute; this rewrites `predictions.csv` and `Fig3_by_k.csv`):

    python evaluate.py
    python plot_fig3.py

From scratch (the results are written to `runs/`, the folder `Data/` is not changed):

    python train.py 9 odd 17
    python train.py 15 even 29
    ...
    python evaluate.py --models runs
    python plot_fig3.py --data runs/Fig3_by_k.csv --name Fig3_runs

The paper uses the seeds 1, 2, 3, 4, 5, 6, 7, 17, 29, 43 for `N=9` and 17, 29, 43 for `N=15`, each
for `odd` and `even`. On one CPU core one model takes about 4 minutes for `N=9` and about 1.5 to 2
hours for `N=15`. Setting `OMP_NUM_THREADS=1` and running several models in parallel is the fastest
way to train all of them.

The random numbers are fixed by the seed. The trained parameters still depend on the rounding of
the linear-algebra library, so another computer can give parameters that differ from those in
`Data/`. The averages are then expected to agree within the error bars and not digit by digit.

## Color code

    python color_code.py

The eight qubits of the [[8,3,2]] color code are the qubits 1 to 8 of the `N=9` chain. The supports
of the six logical operators are {1,3}, {1,5}, {1,2} for the logical Z operators 1, 2, 3 and
{1,2,5,6}, {1,2,3,4}, {1,3,5,7} for the logical X operators 1, 2, 3. The circuits are predicted by
the ten `N=9` models trained on odd `k`. The gate on the bond (8,9) is set to identity while the
circuit is generated, so that the circuit acts only on the eight qubits of the code. The script
writes `Data/color_code.csv` and prints `alpha` for every model and the circuits of one model
(seed 17 by default, the model used for the figures of the paper; `--seed` selects another one).

## Comparison with simulated annealing

From the stored data:

    python plot_sa.py

Recomputed (a few seconds for `N=9`; about one hour of CPU time for `N=15`):

    python sa_compare.py 9
    python sa_compare.py 15 --workers 8
    python plot_sa.py

For models trained with `train.py`, run `python evaluate.py --models runs` first and add
`--models runs` to `sa_compare.py`.

The task is to provide a circuit for every support of the parity that was not used in the training:
255 (odd-trained model) and 246 (even-trained model) supports for `N=9`, and 16,383 and 16,368
supports for `N=15`.

- Generator: the cost of one model is the number of evaluations in the training, plus the
  evaluations on the validation supports, plus one evaluation for each predicted circuit.
- SA: one run for each support, with the same layout, depth and gates as the generator. The run
  starts from a circuit of random gates. In each step one gate is replaced by one of the other two
  gates. The new circuit is accepted if `log C` does not increase, and otherwise with probability
  `exp(-increase / temperature)`. The temperature decreases geometrically from 0.5 to 0.001 over
  1,000 evaluations. The cost of SA for a support is the number of evaluations until
  `C_SA <= 1.05 C_RNN`, including the evaluation of the initial circuit. A support for which this
  value is not reached within 1,000 evaluations is counted with 1,000 evaluations.

The random numbers of an SA run are fixed by the support, so the same run is compared with all
models. An SA run is nevertheless not identical on all computers. The acceptance of a move depends
on the last digit of `log C`, and this digit depends on whether the compiler uses fused
multiply-add instructions (option `-ffp-contract`) and on the mathematical library. The stored
tables were produced with GCC 11 on Linux (arm64), with `-ffp-contract=fast` for `N=9` and
`-ffp-contract=off` for `N=15`; `sa_compare.py` uses these settings by default and `--contract`
changes them. On this computer the stored tables are reproduced exactly. With the other setting
for `N=9` the entry `hit_at` changes in about one third of the rows of `N9_targets.csv`, and the
averages change as follows.

| `N=9` | SA evaluations, O to E | SA evaluations, E to O | hit rate, O to E | hit rate, E to O |
| --- | --- | --- | --- | --- |
| `-ffp-contract=fast` (stored) | 97,052 +- 29,458 | 77,859 +- 19,691 | 84.6% | 90.4% |
| `-ffp-contract=off` | 97,965 +- 29,406 | 78,107 +- 19,942 | 84.4% | 89.3% |

On another computer the numbers are expected to differ from the stored ones by a similar amount.

## Training parameters

| | `N=9`, `L=4` | `N=15`, `L=6` |
| --- | --- | --- |
| Sublayers `T` x gates per sublayer `N_g` | 8 x 4 | 12 x 7 |
| Hidden units in each RNN layer | 320 | 320 |
| Trainable parameters | 318,400 | 347,248 |
| Supports per step `N_s` x circuits per support `N_a` | 4 x 8 | 4 x 8 |
| SWAP penalty weight `eta_g` | 3e-4 | 3e-4 |
| Initial entropy coefficient `beta_0` | 0.015 | 0.015 |
| Replay batch `N_r`, weight `lambda_r` | 24, 0.5 | 24, 0.5 |
| Training steps `N_step` | 15,000 | 150,000 |
| Shadow-norm evaluations in the training, per model | 480,000 | 4,800,000 |
| Training / validation supports (odd `k`) | 215 / 31 | 16,176 / 192 |
| Training / validation supports (even `k`) | 222 / 33 | 16,184 / 199 |
| Validation every `N_val` steps | 625 | 625 |
| Independently trained models for each parity | 10 | 3 |

The reward of a circuit is `r = -log(C)/k - eta_g * n_SWAP`. The validation value is `alpha` of the
circuits predicted for the validation supports, averaged over the supports of each `k` and then over
`k`, without the penalty. The parameters with the lowest validation value are saved as `best.npz`.
The supports of the other parity enter neither the training nor this selection.

## Data
Data required to reproduce the figures in "Designing Shadow Tomography Protocols by Reinforcement Learning":

`N3k3L2.CSV`, `N4k4L3.CSV`, `N5k5L4.CSV` illustrate the entanglement feature optimization process for different system sizes and layers.


    Data/
      Fig3_by_k.csv                  the numbers plotted in Fig. 3
      color_code.csv                 circuits for the logical operators of the color code
      SA/
        SA_summary.csv               the numbers plotted in the comparison with SA
        N9_models.csv                costs of the generator and of SA for each model
        N9_targets.csv               result of SA for each model and support
        N15_models.csv, N15_targets.csv
      N9_L4/
        validation_supports.csv      the validation supports for N=9
        odd_17/                      model trained on odd k with seed 17
          best.npz                   parameters of the model
          summary.json               number of evaluations, step and value of the saved model
          validation.csv             validation value during the training
          predictions.csv            predicted circuit and its shadow norm for every support
        ...
      N15_L6/
        odd_17/ ...

`Fig3_by_k.csv` has one row for each `N` and `k`. For each model `alpha` is averaged over the
supports of size `k`; the columns give the mean and the sample standard deviation over the models.

| Column | Meaning |
| --- | --- |
| `same_parity` | parity of `k` |
| `n_models` | number of models of each parity |
| `same_train_mean`, `same_train_sd` | models trained on the parity of `k`, training supports (solid curves) |
| `same_validation_mean`, `same_validation_sd` | models trained on the parity of `k`, validation supports |
| `cross_mean`, `cross_sd` | models trained on the other parity (dashed curves) |

`predictions.csv` has one row for each support with `2 <= k <= N-1`.

| Column | Meaning |
| --- | --- |
| `mask`, `k` | support and its size |
| `set` | `train` or `validation` for the parity used in the training, `cross` for the other parity |
| `C`, `alpha` | squared shadow norm of the predicted circuit, and `C^(1/k)` |
| `n_swap`, `n_iswap` | number of SWAP and iSWAP gates in the circuit |
| `gates` | the circuit as a string of gate codes |

`validation.csv` has one row for each validation: the step, the numbers of shadow-norm evaluations
used so far in the training and in the validation, and the validation value. For `N=15` it also
contains the value for each `k` and the average numbers of SWAP and iSWAP gates.

`color_code.csv` has one row for each of the ten odd-trained `N=9` models and each logical operator.

| Column | Meaning |
| --- | --- |
| `seed` | seed of the model |
| `operator`, `sites`, `mask`, `k` | logical operator, its occupied qubits, the same as a mask, and their number |
| `C`, `alpha` | squared shadow norm of the predicted circuit, and `C^(1/k)` |
| `C_RC`, `alpha_RC` | random Clifford circuit on `k` qubits: `C_RC = 2^k + 1` |
| `below_RC` | 1 when `C < C_RC` |
| `n_swap`, `n_iswap`, `gates` | the circuit |

`SA/N*_targets.csv` has one row for each model and each support of the parity not used in its training.

| Column | Meaning |
| --- | --- |
| `trained_on`, `seed` | the model |
| `mask`, `k` | support and its size |
| `rnn_C` | squared shadow norm of the circuit predicted by the model |
| `hit_at` | number of evaluations at which SA reached `1.05 rnn_C`; 0 when it did not within 1,000 |
| `evaluations` | cost of SA for this support: `hit_at`, or 1000 when `hit_at` is 0 |
| `sa_C` | lowest squared shadow norm found by SA at that point |

`SA/N*_models.csv` has one row for each model: the three parts of the cost of the generator
(`rnn_training`, `rnn_validation`, `rnn_prediction`) and their sum `rnn_evaluations`, the sum of
the SA cost over the supports `sa_evaluations`, and the number and fraction of the supports
reached by SA (`sa_hits`, `sa_hit_rate`). `SA/SA_summary.csv` gives the mean and the sample standard
deviation of `rnn_evaluations` and `sa_evaluations` over the models, and the mean hit rate, for each
`N` and direction (`odd_to_even`: trained on odd `k`, applied to even `k`).
