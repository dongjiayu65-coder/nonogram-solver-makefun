# nonogram-solver

A deterministic Nonogram (paint-by-numbers) solver for the make.fun bounty
[Build the best nonogram solver](https://make.fun/bounty/nonogram-solver-01-run-20261202).

Reads every `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`.
Line constraint propagation (automaton DP over block placements) to a fixpoint,
then depth-first search branching on the line with the fewest remaining
placements. All search is budgeted in deterministic work units — no wall
clock, no randomness — so repeated runs produce byte-identical output.
