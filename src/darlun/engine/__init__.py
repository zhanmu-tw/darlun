"""DARLUN engine core.

Submodules (import explicitly — this package must stay torch-free at import
time so CLI ``--help`` and CPU unit tests don't pay CUDA-init cost):
arena, loader, watchdog, metrics, cache, budget, pipeline, registry, io/.
"""