# Changelog

## 0.3.0

I rewrote the package from scratch. It has all algorithms of the paper now, and version 0.4.0 of the
[Python package](https://github.com/ban-epfl/rcd) was the reference for all of it.

### New

- **Algorithms:** RSL-W, MARVEL, L-MARVEL and ROL-HC, next to RSL-D. They are the types `RSLD`, `RSLW`, `MARVEL`,
  `LMARVEL` and `ROLHC`.
- **What you can learn:** `learn_skeleton` returns the edges, `learn_cpdag` also the directions, and `learn_pag` a PAG if
  there may be latent variables.
- **CI tests:** `FisherZ` for numbers with linear relations, `ChiSquare` and `GTest` for categories (at most 256 per
  column), `CustomTest` for your own function, and `DSeparation` for a known causal graph.
- **Tables:** the data can be a matrix or any table, for example a `DataFrame`. The learned graph keeps the column names.
- **Better directions:** for `FisherZ`, `ChiSquare` and `GTest`, a score corrects edge directions after the CI tests. Pass
  `use_score = false` to only use the CI tests.
- **Missing values** work with `FisherZ`.
- **Fewer samples than variables** work with all algorithms.
- **`BackgroundKnowledge`:** the order of the variables in time, and edges that must or cannot exist.
- **`link_stability`:** learns the graph from many random parts of the data, and returns how often it finds each edge.
- **True graphs:** `CPDAG(dag)`, `MAG(dag, observed)` and `PAG(mag)`, to compare a learned graph with a known one.

### Changed

- The Markov boundaries of Gaussian data are found in a more accurate way, and also after each removal. So the learned
  graphs are not exactly those of version 0.2.
- `learn_cpdag` finds the v-structures at the end, with a few additional CI tests. Before, `rsld` found them while it
  removed variables.
- `f1_score` also takes the new graph types.

### Deprecated

The functions of version 0.2 still work, except `opt_fisher_z`. Start Julia with `--depwarn=yes` to see where you use them.

| Before | Now |
| --- | --- |
| `rsld(data, (x, y, z, data) -> fisher_z(x, y, z, data, 0.01))` | `learn_cpdag(FisherZ(data))`, which is much faster |
| `rsld(data, ci_test)` | `learn_cpdag(CustomTest(ci_test, data))` |
| `rsld(data, ci_test, false)` | `learn_skeleton(CustomTest(ci_test, data))` |
| `rsld(data, ci_test; mkbd_ci_test)` | `learn_cpdag(CustomTest(ci_test, data); boundaries = markov_boundaries(CustomTest(mkbd_ci_test, data)))` |
| `fisher_z(x, y, z, data)` | `isindependent(FisherZ(data), x, y, z)` |
| `gen_er_dag_adj_mat(n, p)` | `random_dag(n, p)`, which returns a graph |
| `gen_gaussian_data(adj_mat, num_samples)` | `random_gaussian_data(SimpleDiGraph(adj_mat), num_samples)` |

`rsld` returns a `SimpleDiGraph`, and `learn_cpdag` a `CPDAG`, which also has the names of the variables.
`SimpleDiGraph(cpdag)` is the graph that `rsld` returned.

### Removed

- `opt_fisher_z`. It took a part of the precision matrix of all variables, but that only gives partial correlations given
  all other variables, not given the chosen ones. `FisherZ` is fast and does not have this problem.
- `learn_v_structures!`, `meek_rules!` and the other functions that were not exported. `CPDAG(dag)` replaces most uses of
  them.
