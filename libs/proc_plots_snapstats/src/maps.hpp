#pragma once
// Region outlines, city coordinates, name matching and projections for the map procedures.

#include "st/core/types.hpp"
#include "st/engine/output.hpp"
#include "st/engine/procedure.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace st::proc::maps {

// ---- Compiled-in data (map_data.cpp, written by tools/generate_map_data.py) ----
struct MapRingData {
    std::int32_t first, count;  // points
};
struct MapRegionData {
    const char* ids;      // the identifiers of the map, separated by '|'
    const char* aliases;  // further names that are recognised
    double label_lon, label_lat;
    std::int32_t first_ring, ring_count;
};
struct MapData {
    std::span<const MapRegionData> regions;
    std::span<const MapRingData> rings;
    std::span<const std::int32_t> points;  // longitude, latitude in 1e-4 degrees
};
struct CityData {
    const char* names;    // separated by '|'
    const char* admin;    // U.S. state code, or name of the first-level division
    const char* country;  // first identifier in the world map
    double lon, lat;
    int unique;  // may stand without state or country: 0 no, 1 on maps of its own country group only, 2 everywhere
    int population;  // in thousands: city proper in the U.S., urban area elsewhere; only to compare namesakes
};
struct LetterFold {
    std::uint32_t letter;
    const char* base;
};
[[nodiscard]] MapData us_states_data();
[[nodiscard]] MapData world_data();
[[nodiscard]] MapData france_data();
[[nodiscard]] std::span<const CityData> city_data();
[[nodiscard]] std::span<const LetterFold> letter_folds();  // sorted by letter

// ---- Names ----
// Comparison key: capital letters without accents, punctuation and "the"; Saint = St, Fort = Ft, Mount = Mt.
[[nodiscard]] std::string normalized_name(std::string_view name);

// ---- Boundary maps ----
enum class MapKind { UsStates, World, France, File };

struct Region {
    std::vector<std::string> ids;
    double label_x{0.0}, label_y{0.0};
    std::vector<std::vector<double>> rings;  // x0, y0, x1, y1, ...; not repeated at the end
};

struct BoundaryMap {
    static constexpr int kUnknown = -1, kAmbiguous = -2;

    MapKind kind{MapKind::UsStates};
    std::string name;
    std::vector<Region> regions;
    bool geographic{true};  // coordinates are longitude and latitude
    std::unordered_map<std::string, int> index;

    // Region with this identifier, kUnknown, or kAmbiguous when several regions carry it.
    [[nodiscard]] int find(std::string_view id) const;
    void add_name(std::string_view id, int region);
};

[[nodiscard]] const BoundaryMap& builtin_map(MapKind kind);
// Atlas boundary file (.bna) or shapefile (.shp with its .dbf).
[[nodiscard]] st::core::Result<BoundaryMap> read_boundary_file(const std::string& path);

// ---- Cities ----
struct CityMatch {
    const CityData* city{nullptr};
    bool ambiguous{false};  // the name exists more than once: it needs a state or country
};
// "Portland, OR", "Portland, Oregon", "Paris, France", or a bare name that exists only once.
// `largest`: the largest of several namesakes is returned as well, still marked as ambiguous.
[[nodiscard]] CityMatch find_city(std::string_view name, MapKind kind, bool largest = false);

// ---- Projections ----
// Formulas of the reference documentation (Demographic Map Visualizer, Locations); degrees in, degree-sized units out.
class Projection {
public:
    enum class Type { None, Equirectangular, Mercator, Gall, Albers, Lambert };
    struct Parameters {
        double ref_lon{0.0}, ref_lat{0.0}, parallel1{0.0}, parallel2{0.0};
    };

    Projection() = default;
    [[nodiscard]] static st::core::Result<Projection> make(Type type, const Parameters& p);
    [[nodiscard]] std::pair<double, double> operator()(double lon, double lat) const;
    [[nodiscard]] bool conic() const noexcept { return type_ == Type::Albers || type_ == Type::Lambert; }
    [[nodiscard]] Type type() const noexcept { return type_; }

private:
    Type type_{Type::None};
    double ref_lon_{0.0}, n_{0.0}, c_{0.0}, rho0_{0.0};
};

// A map drawn with a projection. On the U.S. map Alaska and Hawaii are moved below the other states.
class MapView {
public:
    // Reads the options of map_options().
    [[nodiscard]] static st::core::Result<MapView> make(const BoundaryMap& map, const st::engine::ProcedureRequest& req);
    [[nodiscard]] std::pair<double, double> place(double lon, double lat) const;

    // Outlines with the given fills (one per region, "" = not filled) and tooltips, and the plot settings.
    // `known` tells which regions have data. Labels follow the options.
    void draw(st::engine::PlotSpec& plot, const std::vector<std::string>& fills, const std::vector<std::string>& tips,
              const std::vector<bool>& known) const;
    // The same for one frame of a sequence whose plot is drawn with draw(): fills, tooltips and labels per region.
    void fill_frame(st::engine::PlotFrame& frame, const std::vector<std::string>& fills, const std::vector<std::string>& tips,
                    const std::vector<bool>& known) const;

private:
    [[nodiscard]] std::string tooltip(std::size_t region, const std::vector<std::string>& tips) const;
    [[nodiscard]] std::string label(std::size_t region, const std::vector<bool>& known) const;
    struct Inset {
        Projection projection;
        double x{0.0}, y{0.0}, scale{1.0}, from_x{0.0}, from_y{0.0};
        [[nodiscard]] std::pair<double, double> operator()(double lon, double lat) const;
    };
    [[nodiscard]] std::pair<double, double> project(double lon, double lat, int inset) const;
    [[nodiscard]] std::vector<double> project_ring(const std::vector<double>& ring, int inset) const;
    [[nodiscard]] int region_inset(const Region& r) const;

    const BoundaryMap* map_{nullptr};
    Projection projection_;
    std::vector<Inset> insets_;  // Alaska, Hawaii
    int label_id_{0};            // 1-based identifier, 0 = no labels
    bool label_missing_{false};
    double width_{100.0}, height_{100.0};
};

[[nodiscard]] std::vector<st::engine::OptionSpec> map_options();

}  // namespace st::proc::maps
