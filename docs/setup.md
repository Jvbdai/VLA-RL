# Setup

Use the current [team environment handoff](team-environments.md) for pinned source
revisions, asset requirements, observed dependency versions, live integration
checks and task-specific baseline/train/evaluation commands.

The project now implements frozen SmolVLA with bounded residual TD3. The old
starter-only setup and tracking-fault suggestions are superseded by the
[research protocol](research_protocol.md). Ground-truth task state is intentional;
camera corruption and human-guided learning are outside the main comparison.

For the existing Windows interpreter and camera mapping, see
[SmolVLA setup notes](smolvla.md). New machines must provision CUDA, simulator
assets and checkpoint/tokenizer caches before running the offline experiment
scripts. Submodule initialization alone does not install those dependencies.
