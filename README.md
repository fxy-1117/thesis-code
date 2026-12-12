# Thesis experiments

Run Python commands from this directory. [Chapter 3](chapter3/README.md)
contains the shared AMR translator and fixed Hard-SAT baseline, the
sentence-relation experiments, and selection between supplied candidates.
[Chapter 4](chapter4/README.md) uses the same translator and Hard-SAT
implementation for its five-task comparison with Top-Link, PWAL and Direct NLI.
[Chapter 5](chapter5/README.md) evaluates the sentence classifier, its transfer
to atom pairs and the learned atom linker against the Chapter 3 baseline.
Install once with `python -m pip install -e .`; add `[linker]` for neural inference.
