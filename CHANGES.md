# Changes

## Unreleased: terrain boxes

Static world boxes (stairs, steps, platforms) for the 14x bodies, differentiable like the floor; bodies without terrain build exactly
the kernels they did.

- **Colliders** (`core/soft/x14/collide14.h`, MuJoCo's geom type 6, static on the world body): sphere-box (MuJoCo Warp's sphere_box:
  the clamp to the box, the nearest face for a centre inside), capsule-box (the two end spheres and a closed-form edge witness, slot 2,
  for a capsule across an edge such as a stair nosing) and ellipsoid-box (MuJoCo's plane-ellipsoid on the box's separating face). Against
  MuJoCo 3.16's own collision: sphere-box and the capsule's edge contact bitwise, the ellipsoid to its convex solver's tolerance.
- **Their reverse** (`x14adj/collide14_adj.h` box_contact_vjp, in the rows' adjoint): the clamp branches held; the edge witness's own
  motion by the implicit function theorem. Against central finite differences, relative error <= 4e-8 per contact; through the engine
  (float64, a taped window on the stairs) the flat floor's own range.
- **The reverse holds the forward's contacts.** It recomputes each recorded contact by its pair and slot; the f32 forward and reverse
  kernels contract FMAs differently, so a decision at a threshold (a margin-0 self pair at distance 0, the edge witness's existence) can
  flip between them, and the adjoint flagged the world. A terrain build's reverse now computes the recorded slot with no gate
  (`collide14(..., hold = slot)`, `collide_held`); the forward is unchanged. A terrain build's adjoint flag word also names the
  failing contact (`1 | slot << 12 | pair << 16`).
- **Only terrain builds compile the box code** (`D16_BODY_BOXES`, defined by a terrain build's x14 header): every other body's kernels
  are the original code, registers and stack included. A box broad phase skips the pairs whose geom cannot reach the margin.
- **Building terrain**: `python -m diffneusim.model.terrain BODY SUFFIX --stairs RISE,RUN,N` (or `--boxes TERRAIN.json`) adds the boxes,
  each colliding with the feet and shanks' floor geoms with their floor pairs' parameters, and registers the build as one of the body's
  floors: `dn.Model.load(BODY, floor=SUFFIX)`. Shipped: `M356C-SRC` floor `stairs` (3 steps of 0.17 x 0.29 m and a landing).
- **Throughput** (RTX 5070 Laptop, 1024 worlds, f32, 32-step window, `tests/bench_terrain.py` on the `stairs` floor): rollout +0.1%
  standing before the stairs and -4.1% on a step, taped forward + backward -0.4% and -1.7%, against the body without terrain; the
  imitation trainer's epoch +1.9% on the stairs (0.597 s against 0.586 s on the flat floor).
- **Records and rendering**: `write_record(body, states, out, floor=...)` carries the floor's boxes, drawn in the ground's colour. The
  shadow fit takes each geom's own centre (a box far from the world origin cast no shadow), and the paper look's crease pass leaves the
  world body's geoms out, as it does the floor (a surface running past its depth cap creased along that depth).
- **Tests**: `tests/test_terrain.py` (CPU: the generator, the shipped floor, the colliders against MuJoCo and finite differences on the
  host compiler) and `tests/test_terrain_gpu.py` (CUDA: GPU against the CPU reference, the taped gradient against finite differences).

## 1.1.1: install notes

No change to the engine's code, its numbers or its bodies; the README's install notes, from a new user's install of 1.1.0:

- **The CUDA toolkit.** How the extension build finds the 12.8 toolkit, and the `CUDA_HOME` / `PATH` lines for a machine with several.
- **WSL2.** Keep the clone and the environment on the Linux filesystem; a clone on the Windows side needs `core.longpaths`.
- **GPU memory.** The paper's runs used a 24 GB RTX 4090; diffneusim-experiments's README gives each training's needs.

## 1.1.0: the engine split

- **The engine alone.** `diffneusim` is the engine: the models and muscle cases, the control step and its gradients, the fibre
  equilibrium, kinematics and contact queries, the CPU builds, the records and the viewer. The paper's environments, rewards,
  reference data, trainers (SAPO, PPO), evaluation and the Unitree G1 benchmark moved to the companion repository diffneusim-experiments
  (its `diffneusim_experiments` package, installed with that repository). It depends on the engine, never the reverse; a CUDA extension
  outside the engine builds against `diffneusim.get_include()`, the engine's extension interface.
- **Engine API.** `diffneusim.Model.load(body, floor=None, opt=Options())`, `Data(m, n)`, `reset`, `equilibrate`, `step`, `Tape` and
  `diff.step` / `diff.activation` (gradients through step), `kinematics`, `contact_query`. Runtime options are `Options`
  (fibre Newton count, reset rounds, the Millard reset schedule and its precision).
- **No settings from the environment.** A run's settings come only from its training config; the engine's options from the API
  (`diffneusim.options`). The process variables (`OMP_NUM_THREADS`, `CUDA_VISIBLE_DEVICES`, `CUDA_HOME`, `CXX`, `XDG_CACHE_HOME`,
  torch's cache directories) and three developer build-flag variables (`D16_ENGINE_EXTRA`, `SOFT14_EXTRA`, `SOFT_CAPI_EXTRA`) stay
  environment variables. A shell export can no longer change a run behind its config. The 416-muscle bodies (G416, M416C-SRC) need no
  export either: their CPU library's `D16_NV_GT64` variant follows from the body build, as their GPU builds always did (it once had
  to be given as `SOFT14_EXTRA=-DD16_NV_GT64`).
- **Typed training configs.** One TOML file with typed sections (`[run] [model] [task] [reward] [trainer] [impl]`), every field
  documented with its default in diffneusim-experiments's `diffneusim_experiments/config/CONFIG_REFERENCE.md`. Legacy task files are still
  read, with a deprecation line; `python -m diffneusim_experiments.config.convert` converts one. Every run records `config.resolved.toml`.
- **Fast implementations by default.** The engine's kinematics run compiled, in their pointwise form, with compiled twists, unless an
  option says otherwise. `[run] path = "paper"` sets each such option to the paper's value explicitly; the run prints and records it.
  The G1 runner takes `--path fused|paper` when started directly.
- **Reset from a given fibre state.** `diffneusim.save_fibre_state` / `load_fibre_state` store and restore the fibre lengths of a
  reset, and a reset given such a state computes no equilibrium for those worlds. A state is refused unless its body, build and
  muscle count match the model.
- **The paper's remaining runs.** The runs 1.0.0 could not replay (capped and effort-gated running, the jump for height, the
  R18 trainer settings, the Unitree G1 PPO rows, the Geyer KIT generalists) are in diffneusim-experiments 1.1.0, which pins this release.
- **Commands.** `python -m diffneusim_experiments.run CONFIG.toml --out DIR` in diffneusim-experiments (was `python -m diffneusim.run`);
  `python -m diffneusim_experiments.g1.arm_a3` (was `diffneusim.g1.arm_a3`).

### Known limits

- **One muscle body per process.** The body build is compiled into the engine extension and read once, when the engine is first
  imported; `Model.load` asserts that a process does not load a second body. Lifting this needs the engine's module constants (sizes,
  quaternion addresses) to move onto the model object.
- Inside `diffneusim_experiments`, settings are still keyed by their legacy names; a typed config is translated to them when it is loaded.
