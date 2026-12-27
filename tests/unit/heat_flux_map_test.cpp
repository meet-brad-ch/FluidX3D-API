#include "setup/atmosphere/heat_flux_map.hpp"
#include "setup/core/setup_error.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <string>
#include <vector>

namespace {

using namespace si::symbols;

/// @brief Makes a map of 3 x 2 cells whose values name their cells: 0.1, 0.2, 0.3 in the south row, 0.4, 0.5, 0.6 in the
/// north row (K m/s).
/// @return the map
HeatFluxMap numbered() {
    std::vector<si::KinematicHeatFlux> fluxes{};
    for(const double value : { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6 }) {
        const si::KinematicHeatFlux flux = value * K * m / s;
        fluxes.push_back(flux);
    }
    const HeatFluxMap map = HeatFluxMap::of(3u, 2u, fluxes);
    return map;
}

/// @brief Expects that a map of the given size and values is refused with a message that names a part.
/// @param nx the cells along x
/// @param ny the cells along y
/// @param fluxes the values
/// @param part the text the message holds
void expect_refused(std::uint32_t nx, std::uint32_t ny, const std::vector<si::KinematicHeatFlux>& fluxes, const std::string& part) {
    try {
        const HeatFluxMap map = HeatFluxMap::of(nx, ny, fluxes);
        ADD_FAILURE() << "no error, expected: " << part;
    } catch(const SetupError& e) {
        const std::string message = e.what();
        const std::size_t at = message.find(part);
        EXPECT_NE(at, std::string::npos) << message;
    }
}

// x varies fastest, then y: the second row starts after nx values
TEST(HeatFluxMap, RowsGoFromSouthToNorth) {
    const HeatFluxMap map = numbered();
    EXPECT_EQ(map.nx(), 3u);
    EXPECT_EQ(map.ny(), 2u);
    const double south_east = map.at(2u, 0u).in(K * m / s);
    EXPECT_EQ(south_east, 0.3);
    const double north_west = map.at(0u, 1u).in(K * m / s);
    EXPECT_EQ(north_west, 0.4);
    const double north_east = map.at(2u, 1u).in(K * m / s);
    EXPECT_EQ(north_east, 0.6);
}

// the mean by hand: 2.1 / 6 = 0.35; a floor that cools the air counts with its sign
TEST(HeatFluxMap, MeanCountsEachCellWithItsSign) {
    const double mean = numbered().mean().in(K * m / s);
    EXPECT_DOUBLE_EQ(mean, 0.35);
    const std::vector<si::KinematicHeatFlux> fluxes{ 0.3 * K * m / s, -0.1 * K * m / s };
    const double mixed_mean = HeatFluxMap::of(2u, 1u, fluxes).mean().in(K * m / s);
    EXPECT_DOUBLE_EQ(mixed_mean, 0.1);
}

TEST(HeatFluxMap, DescribeGivesSizeAndRange) {
    const std::string text = numbered().describe();
    EXPECT_EQ(text, "heat flux map 3 x 2 cells, 0.100 to 0.600 K m/s, mean 0.350 K m/s");
    const std::vector<si::KinematicHeatFlux> huge{ 1.0E300 * K * m / s }; // 301 digits do not fit the text's buffer
    const HeatFluxMap huge_map = HeatFluxMap::of(1u, 1u, huge);
    EXPECT_THROW(huge_map.describe(), SetupError);
}

TEST(HeatFluxMap, RefusesBadValues) {
    const si::KinematicHeatFlux flux = 0.2 * K * m / s;
    const std::vector<si::KinematicHeatFlux> none{};
    expect_refused(0u, 2u, none, "at least 1 x 1");
    expect_refused(2u, 0u, none, "at least 1 x 1");
    const std::vector<si::KinematicHeatFlux> three{ flux, flux, flux };
    expect_refused(2u, 2u, three, "3 values for 2 x 2 cells");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<si::KinematicHeatFlux> not_a_number{ flux, nan * K * m / s };
    expect_refused(2u, 1u, not_a_number, "the value 1 is not finite");
    const double infinity = std::numeric_limits<double>::infinity();
    const std::vector<si::KinematicHeatFlux> infinite{ infinity * K * m / s };
    expect_refused(1u, 1u, infinite, "the value 0 is not finite");
}

TEST(HeatFluxMap, RefusesACellOrAFloorOfAnotherSize) {
    const HeatFluxMap map = numbered();
    EXPECT_THROW(map.at(3u, 0u), SetupError);
    EXPECT_THROW(map.at(0u, 2u), SetupError);
    EXPECT_NO_THROW(map.require_size(3u, 2u));
    EXPECT_THROW(map.require_size(2u, 3u), SetupError); // the same number of cells, turned
}

} // namespace
