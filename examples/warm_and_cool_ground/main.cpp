/// @file main.cpp
/// @brief A warm and a cool field side by side: a dry convective boundary layer whose floor has a heat flux for each cell
/// (HeatFluxMap, the extension HEAT_MAP).
///
/// The box is 5120 m west to east and 1280 m south to north, periodic across, with 20 m cells. The west half is a warm
/// field (0.36 K m/s), the east half a cool one (0.12 K m/s). The mean is 0.24 K m/s, the default of CblDescription. The
/// air rises over the warm field and sinks over the cool one.
///
/// The example has no command line. It prints the map, one FIELDS line per recorded interval (the mean vertical speed over
/// each field, 300 m above the floor) and a RESULT line with their means over the recorded time.

#include "setup/setup.hpp"
#include "setup/atmosphere/convective_boundary_layer.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

namespace {

using namespace si::symbols;

/// @brief The case: the box and the floor's two fields.
class TwoFields {
public:
    /// @brief Makes the run's description without the fields: the default sounding, 600 s of spin-up and 1200 s of
    /// records.
    /// @return the description, with the default uniform flux
    static CblDescription box() {
        CblDescription d = CblDescription();
        d = d.with_cell(cell);
        const LidRule lid = LidRule::at(2048.0 * m);
        const ColumnExtent extent = ColumnExtent{ .east = 5120.0 * m, .north = 1280.0 * m, .lid = lid };
        d = d.with_extent(extent);
        const RunSchedule schedule = RunSchedule{ .spinup = 600.0 * s, .record = 1200.0 * s, .interval = 40.0 * s };
        d = d.with_schedule(schedule);
        return d;
    }

    /// @brief Gives the border between the fields: the warm field is west of it, the cool field starts at it.
    /// @param nx the number of columns along x
    /// @return the cool field's first column, counted from 0 at the west edge
    static std::uint32_t border(std::uint32_t nx) {
        const std::uint32_t middle = nx / 2u;
        return middle;
    }

    /// @brief Makes the floor's heat flux map: the warm field in the west half, the cool field in the east half.
    /// @param grid the box's cells
    /// @return the map, of the floor's size
    /// @throws SetupError when the grid has no cells
    static HeatFluxMap flux_map(const AtmosphereGrid& grid) {
        const std::uint32_t nx = grid.nx();
        const std::uint32_t ny = grid.ny();
        const std::uint32_t cool_from = border(nx);
        const si::KinematicHeatFlux warm_flux = 0.36 * K * m / s;
        const si::KinematicHeatFlux cool_flux = 0.12 * K * m / s;
        std::vector<si::KinematicHeatFlux> fluxes{}; // x varies fastest, then y
        for(std::uint32_t y = 0u; y < ny; y++) {
            for(std::uint32_t x = 0u; x < nx; x++) {
                const bool warm = x < cool_from;
                const si::KinematicHeatFlux flux = warm ? warm_flux : cool_flux;
                fluxes.push_back(flux);
            }
        }
        const HeatFluxMap map = HeatFluxMap::of(nx, ny, fluxes);
        return map;
    }

private:
    static constexpr si::Length cell = au::meters(20.0); ///< the edge of one cubic cell
};

/// @brief Prints the mean vertical speed over each field, for every recorded interval and over the recorded time.
class FieldContrast final : public IntervalObserver {
public:
    /// @brief Adds a recorded interval and prints its FIELDS line. The spin-up is skipped.
    /// @param snapshot the interval, valid during the call
    void on_interval(const IntervalSnapshot& snapshot) override {
        if(!snapshot.recording) {
            return;
        }
        const si::Speed warm = field_mean(snapshot.fields, true);
        const si::Speed cool = field_mean(snapshot.fields, false);
        warm_sum_ += warm;
        cool_sum_ += cool;
        const double time_s = snapshot.time.in(s);
        const double warm_mps = warm.in(m / s);
        const double cool_mps = cool.in(m / s);
        std::printf("FIELDS t %.0f s: mean w over the warm field %+.3f m/s, over the cool field %+.3f m/s\n", time_s, warm_mps, cool_mps);
    }

    /// @brief Prints the RESULT line: the means over the recorded intervals.
    /// @param summary the run's summary (the number of recorded intervals)
    void on_finish(const RunSummary& summary) override {
        const double recorded = static_cast<double>(summary.recorded);
        const si::Speed warm = warm_sum_ / recorded;
        const si::Speed cool = cool_sum_ / recorded;
        const double warm_mps = warm.in(m / s);
        const double cool_mps = cool.in(m / s);
        std::printf("RESULT mean w over %u recorded intervals: the warm field %+.3f m/s, the cool field %+.3f m/s\n", summary.recorded, warm_mps, cool_mps);
    }

private:
    static constexpr si::Length height = au::meters(300.0); ///< the height above the floor's top at which w is read

    /// @brief Gives the mean vertical speed over one field at the read height.
    /// @param fields the interval's fields
    /// @param warm true for the warm field, false for the cool one
    /// @return the mean of w over the field's cells of the level that holds the height
    static si::Speed field_mean(const AtmosphereFields& fields, bool warm) {
        const AtmosphereGrid& grid = fields.grid();
        const std::uint32_t nx = grid.nx();
        const std::uint32_t ny = grid.ny();
        const std::uint32_t border = TwoFields::border(nx);
        const std::uint32_t from = warm ? 0u : border;
        const std::uint32_t end = warm ? border : nx;
        const double levels_up = au::as_raw_number(height / grid.cell());
        const std::uint32_t z = grid.levels().first_fluid() + static_cast<std::uint32_t>(levels_up);
        si::Speed sum{ au::ZERO };
        for(std::uint32_t y = 0u; y < ny; y++) {
            for(std::uint32_t x = from; x < end; x++) {
                const ulong n = fields.index(x, y, z);
                sum += fields.w(n);
            }
        }
        const double cells = static_cast<double>(end - from) * static_cast<double>(ny);
        const si::Speed mean = sum / cells;
        return mean;
    }

    si::Speed warm_sum_{ au::ZERO }; ///< the sum of the intervals' means over the warm field
    si::Speed cool_sum_{ au::ZERO }; ///< the sum of the intervals' means over the cool field
};

} // namespace

/// @brief The example's entry point, called by the core's main(): builds the two fields and runs them.
///
/// This is the program's boundary: an error of the set-up ends the program with print_error() and its message.
void main_setup() { // extensions: VOLUME_FORCE TEMPERATURE SUBGRID THERMAL_DIFFUSIVITY_FIX LEVEL_FORCING SCALAR_FV HEAT_MAP
    try {
        const CblDescription box = TwoFields::box();
        const HeatFluxMap map = TwoFields::flux_map(box.grid());
        const std::string map_text = map.describe();
        std::printf("SETUP %s\n", map_text.c_str());
        const SurfaceForcing forcing = SurfaceForcing::from_map(map);
        ConvectiveBoundaryLayer run(box.with_surface(forcing));
        FieldContrast contrast{};
        run.observe(contrast);
        run.run();
    } catch(const std::exception& error) { // the program's boundary: report the cause and end
        const std::string message = std::string("warm_and_cool_ground: ") + error.what();
        print_error(message);
    }
}
