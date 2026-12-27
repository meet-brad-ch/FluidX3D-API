// A heat flux map through the atmosphere API (HeatFluxMap, SurfaceForcing::from_map(), HeatSourceBuilder::flux_map()):
// - the cells: a map whose fluxes all differ reaches LBM::heat in its own floor cells (the first fluid level, every cell a
//   TYPE_Y source), and every other cell's rate is 0;
// - the hash: two maps with the same mean give different set-up fingerprints;
// - the run: a map with the same flux in every cell gives the T field of the uniform flux, to the last bit;
// - the refusals: a map with a uniform flux, with a patch or of another size stops with a SetupError.
// Each check gives 0 (passed) or 1 (failed) against the limit 0.5, the cells' check the number of wrong cells.

#include "setup/setup.hpp"
#include "setup/atmosphere/convective_boundary_layer.hpp"
#include "physics_check.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace si::symbols;

/// @brief The checks of a heat flux map on a small dry boundary layer.
class MapChecks {
public:
	/// @brief Runs every check and prints its verdict line.
	/// @throws SetupError when a case cannot be built
	static void run() {
		check_cells();
		check_fingerprint();
		check_uniform_run();
		check_refusals();
	}

private:
	/// @brief Gives the small case: 640 x 320 m of 20 m cells (32 x 16, so that x and y cannot be swapped), the default
	/// sounding and flux, 80 s in two intervals.
	/// @return the case, with a uniform flux
	static CblDescription small_case() {
		CblDescription d = CblDescription();
		d = d.with_cell(cell_size);
		const ColumnExtent extent = ColumnExtent{ .east = 640.0 * m, .north = 320.0 * m, .lid = LidRule::at(2048.0 * m) };
		d = d.with_extent(extent);
		const RunSchedule schedule = RunSchedule{ .spinup = 40.0 * s, .record = 40.0 * s, .interval = 40.0 * s };
		d = d.with_schedule(schedule);
		return d;
	}

	/// @brief Makes a map of the small case's floor whose fluxes all differ.
	/// @param rising true: the flux rises with the cell's place; false: the same fluxes in the opposite order
	/// @return the map, 0.1 K m/s and above
	static HeatFluxMap sloped_map(bool rising) {
		const AtmosphereGrid grid = small_case().grid();
		const std::size_t cells = static_cast<std::size_t>(grid.nx()) * static_cast<std::size_t>(grid.ny());
		std::vector<si::KinematicHeatFlux> fluxes{};
		for(std::size_t i = 0u; i < cells; i++) {
			const std::size_t opposite = cells - 1u - i;
			const std::size_t place = rising ? i : opposite;
			const double step_count = static_cast<double>(place);
			const si::KinematicHeatFlux flux = lowest_flux + flux_step * step_count;
			fluxes.push_back(flux);
		}
		const HeatFluxMap map = HeatFluxMap::of(grid.nx(), grid.ny(), fluxes);
		return map;
	}

	/// @brief Prints a 0/1 verdict.
	/// @param name the check's name
	/// @param passed the verdict
	static void report(const char* name, bool passed) {
		const double error{ passed ? 0.0 : 1.0 };
		PhysicsCheck::report(name, error, verdict_limit);
	}

	/// @brief Compares every cell's rate with the map: the map's rate and the TYPE_Y flag on the first fluid level, no rate
	/// elsewhere.
	static void check_cells() {
		const HeatFluxMap map = sloped_map(true);
		const SurfaceForcing forcing = SurfaceForcing::from_map(map);
		ConvectiveBoundaryLayer run(small_case().with_surface(forcing));
		LBM& lbm = run.lbm();
		const si::LatticeConverter& converter = run.atmosphere().converter();
		const std::uint32_t floor_level = run.atmosphere().grid().levels().first_fluid();
		double wrong_cells{ 0.0 };
		const ulong cells = lbm.get_N();
		for(ulong n = 0ull; n < cells; n++) {
			uint x{ 0u };
			uint y{ 0u };
			uint z{ 0u };
			lbm.coordinates(n, x, y, z);
			float expected{ 0.0f };
			bool flag_right{ true };
			if(z == floor_level) {
				const si::KinematicHeatFlux flux = map.at(x, y);
				expected = converter.heat_rate(flux);
				flag_right = lbm.flags[n] == TYPE_Y;
			}
			const bool rate_right = lbm.heat[n] == expected;
			if(!rate_right || !flag_right) {
				wrong_cells += 1.0;
			}
		}
		const SourceSummary& sources = run.atmosphere().sources();
		const double mean_rate{ static_cast<double>(sources.heat_rate) };
		std::printf("\nheat flux map: %s; %.0f wrong cells of %llu, mean rate %.4e per step\n", map.describe().c_str(), wrong_cells, static_cast<unsigned long long>(cells), mean_rate);
		PhysicsCheck::report("heat flux map: every floor cell heats at its own rate, no other cell heats (wrong cells)", wrong_cells, verdict_limit);
		report("heat flux map: the summary says that a map is used", sources.mapped);
	}

	/// @brief Gives the set-up's hash of the small case with a sloped map.
	/// @param rising the slope (sloped_map())
	/// @return the fingerprint
	static std::uint64_t fingerprint(bool rising) {
		const HeatFluxMap map = sloped_map(rising);
		const SurfaceForcing forcing = SurfaceForcing::from_map(map);
		ConvectiveBoundaryLayer run(small_case().with_surface(forcing));
		const std::uint64_t hash = run.atmosphere().fingerprint();
		return hash;
	}

	/// @brief Checks that the set-up's hash sees which cell has which rate.
	static void check_fingerprint() {
		const std::uint64_t rising = fingerprint(true);
		const std::uint64_t falling = fingerprint(false);
		report("heat flux map: two maps with one mean have different fingerprints", rising != falling);
	}

	/// @brief Runs the small case and gives its last T field.
	/// @param forcing the floor's heating
	/// @return T of every cell in lattice units
	static std::vector<float> temperature_after(const SurfaceForcing& forcing) {
		ConvectiveBoundaryLayer run(small_case().with_surface(forcing));
		const RunSummary summary = run.run();
		std::printf("heat flux map: a run of %u intervals\n", summary.intervals);
		LBM& lbm = run.lbm(); // the last interval read T to the host
		const ulong cells = lbm.get_N();
		std::vector<float> temperature{};
		temperature.reserve(cells);
		for(ulong n = 0ull; n < cells; n++) {
			temperature.push_back(lbm.T[n]);
		}
		return temperature;
	}

	/// @brief Compares a run with the same flux in every cell of a map with the run of the uniform flux, and checks that a
	/// sloped map gives another field (so that the comparison can fail).
	static void check_uniform_run() {
		SurfaceForcing uniform{};
		uniform.flux = even_flux;
		const std::vector<float> uniform_t = temperature_after(uniform);
		const AtmosphereGrid grid = small_case().grid();
		const std::size_t cells = static_cast<std::size_t>(grid.nx()) * static_cast<std::size_t>(grid.ny());
		const std::vector<si::KinematicHeatFlux> fluxes(cells, even_flux);
		const HeatFluxMap even = HeatFluxMap::of(grid.nx(), grid.ny(), fluxes);
		const std::vector<float> even_t = temperature_after(SurfaceForcing::from_map(even));
		report("heat flux map: an even map gives the uniform flux's T field, bit for bit", even_t == uniform_t);
		const HeatFluxMap sloped = sloped_map(true);
		const std::vector<float> sloped_t = temperature_after(SurfaceForcing::from_map(sloped));
		report("heat flux map: a sloped map gives another T field", sloped_t != uniform_t);
	}

	/// @brief Tells whether a builder's apply() refuses its settings.
	/// @param sources the builder
	/// @return true when it throws a SetupError
	static bool refused(HeatSourceBuilder& sources) {
		try {
			sources.apply();
		} catch(const SetupError& error) {
			std::printf("heat flux map: refused as expected: %s\n", error.what());
			return true;
		}
		return false;
	}

	/// @brief Checks the settings that the middle layer refuses.
	static void check_refusals() {
		const CblDescription d = small_case();
		AtmosphereSimulation atmosphere(d.grid(), d.sounding().reference(), d.numerics(), d.domains());
		const HeatFluxMap map = sloped_map(true);
		HeatSourceBuilder with_flux = atmosphere.heat_sources();
		with_flux.surface_flux(even_flux).flux_map(map);
		report("heat flux map: refused together with a surface flux", refused(with_flux));
		HeatSourceBuilder with_patch = atmosphere.heat_sources();
		const HeatedPatch patch = HeatedPatch::disc(100.0 * m, 0.0 * m, PatchMode::SURFACE_LAYER);
		with_patch.patch(patch).flux_map(map);
		report("heat flux map: refused together with a patch", refused(with_patch));
		const std::vector<si::KinematicHeatFlux> one_flux{ even_flux };
		const HeatFluxMap one_cell = HeatFluxMap::of(1u, 1u, one_flux);
		HeatSourceBuilder wrong_size = atmosphere.heat_sources();
		wrong_size.flux_map(one_cell);
		report("heat flux map: refused with another size than the floor", refused(wrong_size));
	}

	static constexpr si::Length cell_size = au::meters(20.0); ///< the edge of one cubic cell
	static constexpr si::KinematicHeatFlux lowest_flux = (au::kelvins * au::meters / au::second)(0.1); ///< the sloped map's lowest flux
	static constexpr si::KinematicHeatFlux flux_step = (au::kelvins * au::meters / au::second)(0.001); ///< the sloped map's rise from one cell to the next
	static constexpr si::KinematicHeatFlux even_flux = (au::kelvins * au::meters / au::second)(0.24);  ///< the uniform flux
	static constexpr double verdict_limit = 0.5; ///< a 0/1 verdict or a count: 0 passes, 1 fails
};

} // namespace

void main_setup() { // extensions: VOLUME_FORCE TEMPERATURE SUBGRID THERMAL_DIFFUSIVITY_FIX LEVEL_FORCING SCALAR_FV HEAT_MAP
	MapChecks::run();
}
