# Changelog

All notable changes to FluidX3D-API. The format follows [Keep a Changelog](https://keepachangelog.com).

A version has the form `<upstream version>-api.<n>`, for example `3.8-api.1`: the FluidX3D release that the version
is based on, and the number of the FluidX3D-API release on that base. When FluidX3D-API moves to a new FluidX3D
release, `<n>` starts at 1 again. Each section names the exact upstream commit.

## [3.9-api.1]

Based on ProjectPhysX/FluidX3D v3.9 + 7 commits (60db47c).

### Added
- `HEAT_MAP`: a heat rate for each heated cell (`LBM::heat`), with the D3Q7 lattice and with `SCALAR_FV`. The Setup API
  gives it in physical units, one heat flux per floor cell: `HeatFluxMap`, `SurfaceForcing::from_map()` and
  `HeatSourceBuilder::flux_map()`. For dry runs.
- The example `warm_and_cool_ground`: a warm and a cool field side by side under a convective boundary layer.
- `LBM::fv_inventory()`: the heat that `SCALAR_FV` conserves, read from the device (one domain).

### Fixed
- `BlowUpCheck` stops a run at a vertical speed of 30 m/s by default. The old limit was 40 m/s. With the default time
  step rule of `CblDescription`, the lattice cannot hold more than 36.1 m/s, so the old limit was never reached.
- `CblDescription` names the cause when the interval is not a whole number of time steps.

### Changed
- The core is FluidX3D v3.9 (it was v3.8), with faster `FP16S`, `FP16C` and `FP32` on CPUs and the fixes that the
  [FluidX3D v3.9 release notes](https://github.com/ProjectPhysX/FluidX3D/releases/tag/v3.9) list.
- `tools/configure.bat` removes an existing build directory before it configures, as `configure.sh` does. Paths and
  CMake arguments can hold spaces.

## [3.8-api.1]

First release of FluidX3D-API. Based on ProjectPhysX/FluidX3D v3.8 + 10 commits (b85d64e).

### Added
- A CMake build: one build target per example, automatic dependency fetching, IDE support (Visual Studio, VS Code,
  CLion, Qt Creator). Each of the 42 examples has its own feature set.
- The Setup API: a `Simulation` in physical units (Au units library) for domain size, STL loading, voxelization,
  boundaries, graphics and a run loop in simulated time.
- SDF files for mesh voxelization, and a hash-based SDF cache (`sdf_cache`).
- Atmospheric convection: `THERMAL_DIFFUSIVITY_FIX`, a heated layer or patch as a flux boundary
  (`LBM::set_heat_rate()`), eddy heat diffusivity with `SUBGRID` (`LBM::set_inv_prandtl_t()`), `LEVEL_FORCING`,
  `MOISTURE`, conservative finite-volume scalars (`SCALAR_FV`), the atmosphere classes of the Setup API, and the
  example `convective_boundary_layer`. See [FORK_CHANGES.md](FORK_CHANGES.md) and
  [research/convection/README.md](research/convection/README.md).
- Python extension modules of FluidX3D applications (nanobind), and applications outside the repository.
- clang-tidy configuration and documentation checks.
- `scripts/release.sh` and the release workflow.

### Fixed
- The thermal lattice diffused with `alpha / 2` (behind `THERMAL_DIFFUSIVITY_FIX`).
- Vertical slice artifacts in mesh voxelization (ray jitter).
- The example CMake function wrote the `defines.hpp` of every target into one folder, so two targets in one example
  folder used the same file.

### Changed
- The project name is FluidX3D-API. The README marks it as a modified version of FluidX3D. The FluidX3D license
  applies without change.
- The documentation names the release pages of the Intel CPU runtime, oneTBB and the source code, and has no direct
  archive URLs.
