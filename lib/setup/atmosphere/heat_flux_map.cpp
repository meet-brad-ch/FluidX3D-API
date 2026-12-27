#include "setup/atmosphere/heat_flux_map.hpp"
#include "setup/core/setup_error.hpp"

#include <cmath>
#include <cstdio>
#include <utility>

HeatFluxMap HeatFluxMap::of(std::uint32_t nx, std::uint32_t ny, std::vector<si::KinematicHeatFlux> fluxes) {
    const std::string size_text{ std::to_string(nx) + " x " + std::to_string(ny) };
    if(nx == 0u || ny == 0u) {
        throw SetupError("HeatFluxMap: the map needs at least 1 x 1 cells (it is " + size_text + ")");
    }
    const std::size_t cells{ static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) };
    const std::size_t values{ fluxes.size() };
    if(values != cells) {
        throw SetupError("HeatFluxMap: " + std::to_string(values) + " values for " + size_text + " cells");
    }
    for(std::size_t i = 0u; i < values; i++) {
        const double flux{ fluxes[i].in(au::kelvins * au::meters / au::second) };
        if(!std::isfinite(flux)) {
            throw SetupError("HeatFluxMap: the value " + std::to_string(i) + " is not finite");
        }
    }
    HeatFluxMap map(nx, ny, std::move(fluxes));
    return map;
}

HeatFluxMap::HeatFluxMap(std::uint32_t nx, std::uint32_t ny, std::vector<si::KinematicHeatFlux> fluxes)
    : nx_(nx), ny_(ny), fluxes_(std::move(fluxes)), smallest_(fluxes_.front()), largest_(fluxes_.front()) {
    si::KinematicHeatFlux sum{ au::ZERO };
    for(const si::KinematicHeatFlux flux : fluxes_) {
        smallest_ = au::min(smallest_, flux);
        largest_ = au::max(largest_, flux);
        sum += flux;
    }
    const double cells{ static_cast<double>(fluxes_.size()) };
    mean_ = sum / cells;
}

si::KinematicHeatFlux HeatFluxMap::at(std::uint32_t x, std::uint32_t y) const {
    if(x >= nx_ || y >= ny_) {
        const std::string cell_text{ std::to_string(x) + ", " + std::to_string(y) };
        const std::string size_text{ std::to_string(nx_) + " x " + std::to_string(ny_) };
        throw SetupError("HeatFluxMap: the cell (" + cell_text + ") is outside the map of " + size_text + " cells");
    }
    const std::size_t row_start{ static_cast<std::size_t>(y) * static_cast<std::size_t>(nx_) };
    const std::size_t index{ row_start + static_cast<std::size_t>(x) };
    const si::KinematicHeatFlux flux{ fluxes_[index] };
    return flux;
}

void HeatFluxMap::require_size(std::uint32_t nx, std::uint32_t ny) const {
    const bool same_size{ nx == nx_ && ny == ny_ };
    if(!same_size) {
        const std::string map_text{ std::to_string(nx_) + " x " + std::to_string(ny_) };
        const std::string floor_text{ std::to_string(nx) + " x " + std::to_string(ny) };
        throw SetupError("HeatFluxMap: the map has " + map_text + " cells, the floor has " + floor_text);
    }
}

std::string HeatFluxMap::describe() const {
    const auto flux_unit = au::kelvins * au::meters / au::second;
    const double smallest{ smallest_.in(flux_unit) };
    const double largest{ largest_.in(flux_unit) };
    const double mean_flux{ mean_.in(flux_unit) };
    constexpr std::size_t text_capacity{ 160u };
    char text[text_capacity]{};
    const int length{ std::snprintf(text, sizeof(text), "heat flux map %u x %u cells, %.3f to %.3f K m/s, mean %.3f K m/s", nx_, ny_, smallest, largest, mean_flux) };
    const bool cut{ length < 0 || static_cast<std::size_t>(length) >= text_capacity };
    if(cut) {
        throw SetupError("HeatFluxMap::describe(): the text does not fit its buffer");
    }
    const std::string description{ text };
    return description;
}
