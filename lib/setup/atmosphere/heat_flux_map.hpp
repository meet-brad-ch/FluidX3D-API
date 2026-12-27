#pragma once

#include "setup/units/units.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

/// @file heat_flux_map.hpp
/// @brief A heat flux for each floor cell: HeatFluxMap.

/// @brief The floor's kinematic heat flux, one value per floor cell (for example a warm field beside a cool one).
///
/// The rows go from south to north. In a row, the cells go from west to east. So the cell (x, y) is the value
/// x + y nx. The map has the floor's cells at one cell size: make it from CblDescription::grid(). A flux can be 0 or
/// negative (a floor that cools the air). SurfaceForcing::from_map() gives the map to a CblDescription, and
/// HeatSourceBuilder::flux_map() applies it. Both need HEAT_MAP in the EXTENSIONS.
/// @code
/// using namespace si::symbols;
/// std::vector<si::KinematicHeatFlux> fluxes(nx * ny, 0.1 * K * m / s);
/// fluxes[x + y * nx] = 0.4 * K * m / s; // one warm cell
/// const HeatFluxMap map = HeatFluxMap::of(nx, ny, fluxes);
/// @endcode
class HeatFluxMap {
public:
    /// @brief Makes a map from its values.
    /// @param nx the number of floor cells along x, at least 1
    /// @param ny the number of floor cells along y, at least 1
    /// @param fluxes the fluxes, nx ny values: x varies fastest, then y
    /// @return the map
    /// @throws SetupError when nx or ny is 0, the number of values is not nx ny, or a value is not finite
    static HeatFluxMap of(std::uint32_t nx, std::uint32_t ny, std::vector<si::KinematicHeatFlux> fluxes);

    /// @return the number of floor cells along x
    std::uint32_t nx() const { return nx_; }
    /// @return the number of floor cells along y
    std::uint32_t ny() const { return ny_; }
    /// @brief Gives the flux of one floor cell.
    /// @param x the cell's index along x, from 0 at the west edge
    /// @param y the cell's index along y, from 0 at the south edge
    /// @return the cell's flux
    /// @throws SetupError when the cell is outside the map
    si::KinematicHeatFlux at(std::uint32_t x, std::uint32_t y) const;
    /// @return the mean flux over the floor
    si::KinematicHeatFlux mean() const { return mean_; }
    /// @brief Checks that the map has the size of a floor.
    /// @param nx the floor's cells along x
    /// @param ny the floor's cells along y
    /// @throws SetupError with both sizes when they differ
    void require_size(std::uint32_t nx, std::uint32_t ny) const;
    /// @brief Describes the map for the run's log.
    /// @return its size and its smallest, largest and mean flux in K m/s
    /// @throws SetupError when the text does not fit its buffer
    std::string describe() const;

private:
    /// @brief Makes the map. Use of(), which checks the values.
    /// @param nx the number of floor cells along x
    /// @param ny the number of floor cells along y
    /// @param fluxes the fluxes, nx ny values: x varies fastest, then y
    HeatFluxMap(std::uint32_t nx, std::uint32_t ny, std::vector<si::KinematicHeatFlux> fluxes);

    std::uint32_t nx_{};                             ///< the number of floor cells along x
    std::uint32_t ny_{};                             ///< the number of floor cells along y
    std::vector<si::KinematicHeatFlux> fluxes_{};    ///< the fluxes: x varies fastest, then y
    si::KinematicHeatFlux smallest_{ au::ZERO };     ///< the smallest flux
    si::KinematicHeatFlux largest_{ au::ZERO };      ///< the largest flux
    si::KinematicHeatFlux mean_{ au::ZERO };         ///< the mean flux
};
