// Demographic map procedures: USMAP, STATLETUSMAP (brushing), STATLETVISUALIZEUS (regions over time) and
// STATLETVISUALIZEUS2 (locations over time).
#include "maps.hpp"
#include "plots_helpers.hpp"

#include "st/core/number.hpp"
#include "st/engine/registry.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace st::proc {
namespace {

using namespace st::engine;
using namespace st::proc::ps;
using namespace st::proc::maps;
using st::core::ErrorCode;
using st::core::make_error;

constexpr std::size_t kMaxClasses = 100;

// Blue, cyan, green, yellow, red: the palette of the reference documentation.
std::string gradient(double t) {
    static constexpr int kStops[5][3] = {{0, 0, 255}, {0, 255, 255}, {0, 255, 0}, {255, 255, 0}, {255, 0, 0}};
    t = std::isnan(t) ? 0.0 : 4.0 * std::clamp(t, 0.0, 1.0);
    const int i = std::min(3, static_cast<int>(t));
    std::string out = "#";
    for (int c = 0; c < 3; ++c) {
        static constexpr char kHex[] = "0123456789ABCDEF";
        const int v = static_cast<int>(std::lround(kStops[i][c] + (t - i) * (kStops[i + 1][c] - kStops[i][c])));
        out += kHex[v / 16];
        out += kHex[v % 16];
    }
    return out;
}

// (v - from) / (to - from) for to > from, also for ranges that overflow and for neighbouring tiny numbers
double share(double v, double from, double to) {
    return std::isfinite(to - from) ? (v - from) / (to - from) : (0.5 * v - 0.5 * from) / (0.5 * to - 0.5 * from);
}

double nice_step(double range, int parts) {
    const double raw = range / parts, base = std::pow(10.0, std::floor(std::log10(raw)));
    for (const double m : {1.0, 2.0, 2.5, 5.0}) if (raw <= m * base * (1.0 + 1e-9)) return m * base;
    return 10.0 * base;
}

// ---- Names that cannot be placed ----------------------------------------------------------------------------
class Unplaced {
public:
    void add(const std::string& name, const char* reason) {
        auto& e = entries_[name];
        ++e.rows;
        e.reason = reason;
    }
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
    void report(ProcedureOutput& out, const std::string& map_name) const {
        out.scalars["unmatched"] = static_cast<double>(entries_.size());
        if (entries_.empty()) return;
        constexpr std::size_t kShown = 1000;
        std::string names;
        TableOutput t;
        t.key = "unmatched";
        t.title = "Names not placed on the map";
        t.headers = {"Name", "Rows", "Reason"};
        std::size_t k = 0;
        for (const auto& [name, e] : entries_) {
            if (k < 5) names += (k ? ", " : "") + name;
            if (++k <= kShown) t.rows.push_back({name, e.rows, e.reason});
        }
        if (k > kShown) t.footnotes.push_back("First " + std::to_string(kShown) + " of " + std::to_string(k) + " names.");
        out.warnings.push_back(std::to_string(k) + " name(s) not placed on the map (" + map_name + "): " + names + (k > 5 ? " and others." : "."));
        out.tables.push_back(std::move(t));
    }

private:
    struct Entry {
        std::int64_t rows{0};
        std::string reason;
    };
    std::map<std::string, Entry> entries_;
};

constexpr const char* kNotFound = "Not found in the map";
constexpr const char* kSeveral = "Exists more than once: add the state or country";

// ---- Choice of the map --------------------------------------------------------------------------------------
struct ChosenMap {
    const BoundaryMap* map{nullptr};
    std::shared_ptr<BoundaryMap> own;  // from a file
};

st::core::Result<ChosenMap> choose_map(const ProcedureRequest& req, const std::set<std::string>& names, bool cities,
                                       const std::vector<std::pair<double, double>>& points = {}) {
    if (const std::string file = req.option_str("boundary_file", ""); !file.empty()) {
        auto m = read_boundary_file(file);
        if (!m) return m.error();
        auto own = std::make_shared<BoundaryMap>(std::move(*m));
        return ChosenMap{own.get(), own};
    }
    const std::string name = to_lower_ascii(req.option_str("map", "auto"));
    if (name == "us states") return ChosenMap{&builtin_map(MapKind::UsStates), {}};
    if (name == "world") return ChosenMap{&builtin_map(MapKind::World), {}};
    if (name == "france") return ChosenMap{&builtin_map(MapKind::France), {}};
    if (name != "auto") return make_error(ErrorCode::InvalidArgument, "Unknown map: " + name);
    if (!points.empty()) {
        const auto all_in = [&](auto&& inside) { return std::all_of(points.begin(), points.end(), inside); };
        // Extents of the built-in outlines
        if (all_in([](const auto& p) {
                const auto [x, y] = p;
                return (x > -125.0 && x < -66.5 && y > 24.0 && y < 49.6) || (x < -129.0 && y > 51.0 && y < 71.6) || (x > 172.0 && y > 51.0 && y < 54.0) ||
                       (x > -160.6 && x < -154.5 && y > 18.5 && y < 22.6);
            })) {
            return ChosenMap{&builtin_map(MapKind::UsStates), {}};
        }
        if (all_in([](const auto& p) { return p.first > -5.3 && p.first < 9.7 && p.second > 41.3 && p.second < 51.2; })) {
            return ChosenMap{&builtin_map(MapKind::France), {}};
        }
        return ChosenMap{&builtin_map(MapKind::World), {}};
    }
    MapKind best = MapKind::UsStates;
    std::size_t most = 0;
    for (const MapKind kind : {MapKind::UsStates, MapKind::World, MapKind::France}) {
        const auto& m = builtin_map(kind);
        std::size_t hits = 0, looked_at = 0;
        for (const auto& n : names) {
            if (++looked_at > 5000) break;
            if (m.find(n) >= 0 || (cities && find_city(n, kind).city)) ++hits;
        }
        if (hits > most) {
            most = hits;
            best = kind;
        }
    }
    return ChosenMap{&builtin_map(best), {}};
}

void add_map_options(std::vector<OptionSpec>& options) {
    for (auto& o : map_options()) options.push_back(std::move(o));
}

void name_map(ProcedureOutput& out, const BoundaryMap& map) {
    std::string note = "Map: " + map.name + ".";
    if (map.kind == MapKind::UsStates) note += " Outlines: U.S. Census Bureau; Alaska and Hawaii are moved and not to scale.";
    else if (map.kind != MapKind::File) note += " Outlines: Natural Earth (de facto boundaries).";
    out.analysis_summary += " " + note;
    for (auto& t : out.tables) if (t.key == "table" || t.key == "identifiers") t.footnotes.push_back(note);
}

CellValue region_name(const Region& r) { return r.ids.size() > 1 && !r.ids[1].empty() ? r.ids[1] : r.ids[0]; }

// Frames hold a few texts per item (region or location); longer sequences would make plots of hundreds of megabytes.
bool fits_in_frames(std::size_t frames, std::size_t items) { return static_cast<double>(frames) * static_cast<double>(items) <= 4e5; }

// ---- One value per region -----------------------------------------------------------------------------------
struct RegionRows {
    ChosenMap chosen;
    std::vector<std::size_t> row_of;  // per region
    std::vector<bool> known;
    std::size_t matched{0}, missing{0};
    std::string repeated;
    Unplaced unplaced;
};

st::core::Result<RegionRows> match_regions(const ProcedureRequest& req, const st::model::Column& regions, const st::model::Column& values) {
    const std::size_t n = std::min(regions.size(), values.size());
    std::set<std::string> names;
    for (std::size_t r = 0; r < n; ++r) if (!req.is_row_excluded(r) && !regions.is_missing(r)) names.insert(regions.as_string(r));
    auto chosen = choose_map(req, names, false);
    if (!chosen) return chosen.error();
    RegionRows out;
    out.chosen = std::move(*chosen);
    const auto& map = *out.chosen.map;
    out.row_of.assign(map.regions.size(), 0);
    out.known.assign(map.regions.size(), false);
    std::set<int> repeated;
    for (std::size_t r = 0; r < n; ++r) {
        if (req.is_row_excluded(r)) continue;
        const bool numeric = values.type != st::model::ColumnType::Text;
        if (regions.is_missing(r) || values.is_missing(r) || (numeric && !st::core::is_finite_data(values.as_double(r)))) {
            ++out.missing;
            continue;
        }
        const std::string name = regions.as_string(r);
        const int at = map.find(name);
        if (at < 0) {
            out.unplaced.add(name, at == BoundaryMap::kAmbiguous ? "Belongs to several regions of the map" : kNotFound);
            continue;
        }
        const auto k = static_cast<std::size_t>(at);
        if (out.known[k]) {
            if (repeated.insert(at).second) out.repeated += (out.repeated.empty() ? "" : ", ") + map.regions[k].ids[0];
            continue;
        }
        out.known[k] = true;
        out.row_of[k] = r;
        ++out.matched;
    }
    if (out.matched == 0) {
        return make_error(ErrorCode::InsufficientData, "No recognized region names or codes found (map: " + map.name + ").");
    }
    return out;
}

void report_rows(ProcedureOutput& out, const RegionRows& rows) {
    note_dropped(out, rows.missing);
    if (!rows.repeated.empty()) out.warnings.push_back("Regions listed more than once; only their first row is used: " + rows.repeated + ".");
    rows.unplaced.report(out, rows.chosen.map->name);
}

// ============================================================================
// USMAP: Demographic Map
// ============================================================================
class UsMapProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("USMAP", "Demographic Map", "Statlets/Mapping/Demographic Map", "Statlets",
                         "Colours US states, countries, French departments or the regions of a boundary file by category or value.",
                         {"map", "us", "choropleth", "geo"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Region", "State / Region", InputKind::AnyColumn, false, "Region names or codes; empty: plain outlines and their identifiers", {}},
            {"Value", "Data Value", InputKind::AnyColumn, false, "Value or category that colours the regions", {}},
            {"Weights", "Weights", InputKind::NumericColumn, false, "Summed over the regions of each category", {}},
            {"Labels", "Category Labels", InputKind::AnyColumn, false, "First entry for the first category, second entry for the second, ...", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        std::vector<OptionSpec> o = {
            {"data_type", "Data Type", OptionKind::Enum, "auto", 0, 0, false, {"auto", "categorical", "discrete", "continuous"},
             "auto: categorical for text, discrete for integers within a narrow range, otherwise continuous"},
            {"class_from", "Classes From", OptionKind::Double, nullptr, 0, 0, false, {}, "Smallest value of the classes"},
            {"class_to", "Classes To", OptionKind::Double, nullptr, 0, 0, false, {}, "Largest value of the classes"},
            {"class_by", "Classes By", OptionKind::Double, nullptr, 0, 0, false, {}, "Class width of continuous data"},
            {"use_color_gradient", "Use Color Gradient", OptionKind::Bool, false, 0, 0, false, {}, "Shades from blue to red instead of separate colours"}
        };
        add_map_options(o);
        return o;
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"frequencies", "Frequency Tabulation", OutputKind::Table, true, {}},
            {"table", "Mapped Regions", OutputKind::Table, true, {}},
            {"plot", "Demographic Map", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db, const ProcedureRequest& req, st::core::JobContext&) const override {
        const auto rc = resolve_optional(db, req, {"Region", "State", "Location"});
        if (!rc) return rc.error();
        const auto vc = resolve_optional(db, req, {"Value", "Data", "Count"});
        if (!vc) return vc.error();
        if (!*rc && !*vc) return outlines_only(req);
        if (!*rc || !*vc) return make_error(ErrorCode::InvalidArgument, "Give both the regions and the values, or neither for a plain map.");
        const auto wc = resolve_optional(db, req, {"Weights"});
        if (!wc) return wc.error();
        const auto lc = resolve_optional(db, req, {"Labels"});
        if (!lc) return lc.error();
        const auto& values = **vc;

        auto rows = match_regions(req, **rc, values);
        if (!rows) return rows.error();
        const auto& map = *rows->chosen.map;
        const auto view = MapView::make(map, req);
        if (!view) return view.error();

        std::vector<std::size_t> used;  // regions with data
        for (std::size_t i = 0; i < map.regions.size(); ++i) if (rows->known[i]) used.push_back(i);
        const auto classes = classify(req, values, *rows, used);
        if (!classes) return classes.error();
        auto labels = classes->labels;
        if (*lc) {
            std::size_t k = 0;
            for (std::size_t r = 0; r < (*lc)->size() && k < labels.size(); ++r) {
                if (!(*lc)->is_missing(r) && !(*lc)->as_string(r).empty()) labels[k++] = (*lc)->as_string(r);
            }
        }
        const bool shaded = req.option_bool("use_color_gradient", false) || labels.size() > 12;
        const auto color = [&](std::size_t c) {
            return shaded ? gradient(labels.size() > 1 ? static_cast<double>(c) / static_cast<double>(labels.size() - 1) : 0.0) : std::string(palette_color(c));
        };

        std::vector<std::int64_t> counts(labels.size(), 0);
        std::vector<double> weights(labels.size(), 0.0);
        std::int64_t outside = 0, no_weight = 0;
        std::vector<std::string> fills(map.regions.size()), tips(map.regions.size());
        TableOutput data;
        data.key = "table";
        data.title = "Mapped Values";
        data.headers = {"Region", "Code", "Lon", "Lat", "Value", "Category"};
        std::vector<double> numbers;
        for (std::size_t u = 0; u < used.size(); ++u) {
            const auto& region = map.regions[used[u]];
            const std::size_t r = rows->row_of[used[u]];
            const int c = classes->of[u];
            const std::string text = values.as_string(r);
            CellValue v = text;
            if (values.type != st::model::ColumnType::Text) {
                numbers.push_back(values.as_double(r));
                v = numbers.back();
            }
            tips[used[u]] = text;
            CellValue category;
            if (c >= 0) {
                const auto k = static_cast<std::size_t>(c);
                fills[used[u]] = color(k);
                category = labels[k];
                if (labels[k] != text) tips[used[u]] += " (" + labels[k] + ")";
                ++counts[k];
                if (*wc) {
                    if (r < (*wc)->size() && st::core::is_finite_data((*wc)->as_double(r))) weights[k] += (*wc)->as_double(r);
                    else ++no_weight;
                }
            } else {
                ++outside;
            }
            data.rows.push_back({region_name(region), region.ids[0], region.label_x, region.label_y, v, category});
        }

        ProcedureOutput out;
        out.procedure_id = "USMAP";
        out.title = "Demographic Map: " + values.name;
        report_rows(out, *rows);
        if (outside > 0) out.warnings.push_back(std::to_string(outside) + " region(s) have values outside the classes and are not coloured.");
        if (no_weight > 0) out.warnings.push_back(std::to_string(no_weight) + " region(s) have no weight.");
        TableOutput freq;
        freq.key = "frequencies";
        freq.title = "Frequency Tabulation";
        freq.headers = {values.name, "Number of Regions"};
        if (*wc) freq.headers.push_back((*wc)->name);
        PlotSpec p;
        p.key = "plot";
        p.title = out.title;
        p.legend.push_back({values.name, ""});
        for (std::size_t k = 0; k < labels.size(); ++k) {
            freq.rows.push_back({labels[k], counts[k]});
            if (*wc) freq.rows.back().push_back(weights[k]);
            p.legend.push_back({labels[k], color(k)});
        }
        if (classes->continuous) freq.footnotes.push_back("Classes contain their upper limit; the first one also its lower limit.");
        view->draw(p, fills, tips, rows->known);
        out.scalars["matched_states"] = static_cast<double>(rows->matched);
        out.scalars["categories"] = static_cast<double>(labels.size());
        if (!numbers.empty()) out.scalars["mean"] = st::math::compute_summary_stats(numbers).mean;
        out.tables.insert(out.tables.begin(), {std::move(freq), std::move(data)});
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Demographic map of " + values.name + ": " + std::to_string(rows->matched) + " region(s) in " +
                               std::to_string(labels.size()) + " categories.";
        name_map(out, map);
        return out;
    }

private:
    struct Classes {
        std::vector<std::string> labels;
        std::vector<int> of;  // per used region; -1 = outside
        bool continuous{false};
    };

    static st::core::Result<Classes> classify(const ProcedureRequest& req, const st::model::Column& values, const RegionRows& rows,
                                              const std::vector<std::size_t>& used) {
        const bool text = values.type == st::model::ColumnType::Text;
        std::string type = to_lower_ascii(req.option_str("data_type", "auto"));
        std::vector<double> v;
        if (!text) for (const auto i : used) v.push_back(values.as_double(rows.row_of[i]));
        double lo = 0.0, hi = 0.0;
        if (!v.empty()) std::tie(lo, hi) = std::pair{*std::min_element(v.begin(), v.end()), *std::max_element(v.begin(), v.end())};
        const bool whole = std::all_of(v.begin(), v.end(), [](double x) { return x == std::floor(x); });
        if (type == "auto") type = text ? "categorical" : (whole && hi - lo < 12.0 ? "discrete" : "continuous");
        if (text && type != "categorical") return make_error(ErrorCode::InvalidArgument, "Text values can only be categorical.");
        const auto too_many = [] { return make_error(ErrorCode::InvalidArgument, "More than 100 categories; use continuous classes or a larger class width."); };

        Classes c;
        if (type == "categorical") {
            std::map<std::pair<double, std::string>, int> seen;  // numbers in numerical, text in alphabetical order
            const auto key = [&](std::size_t u) { return std::pair{text ? 0.0 : v[u], values.as_string(rows.row_of[used[u]])}; };
            for (std::size_t u = 0; u < used.size(); ++u) seen.emplace(key(u), 0);
            if (seen.size() > kMaxClasses) return too_many();
            for (auto& [k, index] : seen) {
                index = static_cast<int>(c.labels.size());
                c.labels.push_back(k.second);
            }
            for (std::size_t u = 0; u < used.size(); ++u) c.of.push_back(seen.at(key(u)));
            return c;
        }
        const bool discrete = type == "discrete";
        double from = lo, to = hi, by = 1.0;
        if (!discrete) {
            const double range = hi - lo;
            by = req.option_double("class_by", range > 0.0 ? nice_step(range, 6) : (lo != 0.0 ? 0.1 * std::abs(lo) : 1.0));
            if (!(by > 0.0) || !std::isfinite(by)) return make_error(ErrorCode::InvalidArgument, "The class width must be positive.");
            from = by * std::floor(lo / by + 1e-9);
            to = std::max(from + by, by * std::ceil(hi / by - 1e-9));
        }
        from = req.option_double("class_from", from);
        to = req.option_double("class_to", to);
        if (!(discrete ? to >= from : to > from)) return make_error(ErrorCode::InvalidArgument, "The end of the classes must be larger than their start.");
        if (discrete && (from != std::floor(from) || to != std::floor(to))) {
            return make_error(ErrorCode::InvalidArgument, "Discrete classes need whole numbers in From and To.");
        }
        const double count = discrete ? to - from + 1.0 : std::max(1.0, std::ceil((to - from) / by - 1e-9));
        if (!(count <= static_cast<double>(kMaxClasses))) return too_many();
        c.continuous = !discrete;
        for (int k = 0; k < static_cast<int>(count); ++k) {
            const double a = from + k * by;
            c.labels.push_back(discrete ? fmt_num(a, 10) : fmt_num(a) + " to " + fmt_num(std::min(to, a + by)));
        }
        for (const double x : v) {
            int k = -1;
            if (discrete) {
                if (x >= from && x <= to && x == std::floor(x)) k = static_cast<int>(x - from);
            } else if (x >= from && x <= to) {
                k = std::clamp(static_cast<int>(std::ceil((x - from) / by - 1e-9)) - 1, 0, static_cast<int>(count) - 1);
            }
            c.of.push_back(k);
        }
        return c;
    }

    static st::core::Result<ProcedureOutput> outlines_only(const ProcedureRequest& req) {
        const auto chosen = choose_map(req, {}, false);
        if (!chosen) return chosen.error();
        const auto& map = *chosen->map;
        auto shown = req;
        if (to_lower_ascii(req.option_str("region_labels", "none")) == "none") shown.options["region_labels"] = "identifier 1";
        shown.options["label_missing_regions"] = true;
        const auto view = MapView::make(map, shown);
        if (!view) return view.error();
        ProcedureOutput out;
        out.procedure_id = "USMAP";
        out.title = "Demographic Map: " + map.name;
        TableOutput t;
        t.key = "identifiers";
        t.title = "Identifiers in the Map";
        std::size_t width = 1;
        for (const auto& r : map.regions) width = std::max(width, r.ids.size());
        for (std::size_t k = 1; k <= width; ++k) t.headers.push_back("Identifier #" + std::to_string(k));
        for (const auto& r : map.regions) {
            std::vector<CellValue> row(r.ids.begin(), r.ids.end());
            row.resize(width);
            t.rows.push_back(std::move(row));
        }
        PlotSpec p;
        p.key = "plot";
        p.title = out.title;
        view->draw(p, {}, {}, {});
        out.scalars["regions"] = static_cast<double>(map.regions.size());
        out.tables.push_back(std::move(t));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Map without data: " + std::to_string(map.regions.size()) + " regions.";
        name_map(out, map);
        return out;
    }
};

// ============================================================================
// STATLETUSMAP: Demographic Map Brushing
// ============================================================================
class MapBrushingProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETUSMAP", "Demographic Map Brushing", "Statlets/Mapping/Demographic Map Brushing", "Statlets",
                         "Colours regions blue up to a cutoff and red above it.", {"statlet", "map", "us", "geo"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Region", "State / Region", InputKind::AnyColumn, true, "Region names or codes", {}},
            {"Value", "Brushing Variable", InputKind::NumericColumn, true, "Value compared with the cutoff", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        std::vector<OptionSpec> o = {{"cutoff", "Cutoff", OptionKind::Double, nullptr, 0, 0, false, {},
                                      "Regions up to this value are blue; empty: midway between minimum and maximum"}};
        add_map_options(o);
        return o;
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"counts", "Regions by Colour", OutputKind::Table, true, {}},
            {"table", "Mapped Values", OutputKind::Table, true, {}},
            {"plot", "Demographic Map Brushing", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db, const ProcedureRequest& req, st::core::JobContext&) const override {
        const auto* rc = db.resolve_column(pick_input(req, {"Region", "State", "Location"}));
        const auto* vc = db.resolve_column(pick_input(req, {"Value", "Data"}));
        if (!rc || !vc) return make_error(ErrorCode::InvalidArgument, "Missing Region or Value column.");
        if (vc->type == st::model::ColumnType::Text) return make_error(ErrorCode::InvalidArgument, "The brushing variable must be numeric.");
        auto rows = match_regions(req, *rc, *vc);
        if (!rows) return rows.error();
        const auto& map = *rows->chosen.map;
        const auto view = MapView::make(map, req);
        if (!view) return view.error();
        std::vector<double> vals;
        for (std::size_t i = 0; i < map.regions.size(); ++i) if (rows->known[i]) vals.push_back(vc->as_double(rows->row_of[i]));
        const auto sv = st::math::compute_summary_stats(vals);
        const double cutoff = req.option_double("cutoff", 0.5 * sv.minimum + 0.5 * sv.maximum);
        PlotSpec p;
        // The slider stops at every value of the data: between two of them the map does not change.
        std::set<double> cutoffs(vals.begin(), vals.end());
        cutoffs.insert(cutoff);
        if (cutoffs.size() > 1 && fits_in_frames(cutoffs.size(), map.regions.size())) {
            for (const double c : cutoffs) {
                std::vector<std::string> colours(map.regions.size()), texts(map.regions.size());
                std::int64_t up_to = 0;
                for (std::size_t i = 0; i < map.regions.size(); ++i) {
                    if (!rows->known[i]) continue;
                    const double v = vc->as_double(rows->row_of[i]);
                    up_to += v <= c;
                    colours[i] = v <= c ? kBlue : kRed;
                    texts[i] = fmt_num(v);
                }
                PlotFrame f;
                f.label = fmt_num(c);
                f.subtitle = counts_text(vc->name, c, up_to, static_cast<std::int64_t>(vals.size()) - up_to);
                view->fill_frame(f, colours, texts, rows->known);
                p.frames.push_back(std::move(f));
            }
            p.frame = static_cast<std::size_t>(std::distance(cutoffs.begin(), cutoffs.find(cutoff)));
            p.frame_name = "Cutoff";
            p.frame_playback = false;
        }

        std::vector<std::string> fills(map.regions.size()), tips(map.regions.size());
        TableOutput data;
        data.key = "table";
        data.title = "Mapped Values";
        data.headers = {"Region", "Lon", "Lat", "Value", "Colour"};
        std::int64_t blue = 0, red = 0;
        for (std::size_t i = 0; i < map.regions.size(); ++i) {
            if (!rows->known[i]) continue;
            const double v = vc->as_double(rows->row_of[i]);
            const bool low = v <= cutoff;
            ++(low ? blue : red);
            fills[i] = low ? kBlue : kRed;
            tips[i] = fmt_num(v);
            const auto& r = map.regions[i];
            data.rows.push_back({region_name(r), r.label_x, r.label_y, v, std::string(low ? "blue" : "red")});
        }
        const std::string at = fmt_num(cutoff);
        const std::string low = vc->name + " <= " + at, high = vc->name + " > " + at;
        TableOutput t;
        t.key = "counts";
        t.title = "Regions by Colour";
        t.headers = {"Colour", "Condition", "Regions"};
        t.rows = {{std::string("blue"), low, blue}, {std::string("red"), high, red}};
        p.key = "plot";
        p.title = "Demographic Map Brushing: " + vc->name;
        p.subtitle = counts_text(vc->name, cutoff, blue, red);
        view->draw(p, fills, tips, rows->known);

        ProcedureOutput out;
        out.procedure_id = "STATLETUSMAP";
        out.title = p.title;
        report_rows(out, *rows);
        out.scalars["matched"] = static_cast<double>(rows->matched);
        out.scalars["mean"] = sv.mean;
        out.scalars["cutoff"] = cutoff;
        out.scalars["blue_regions"] = static_cast<double>(blue);
        out.scalars["red_regions"] = static_cast<double>(red);
        out.tables.insert(out.tables.begin(), {std::move(t), std::move(data)});
        out.analysis_summary = p.subtitle + ".";
        out.plots.push_back(std::move(p));
        name_map(out, map);
        return out;
    }

private:
    static std::string counts_text(const std::string& name, double cutoff, std::int64_t blue, std::int64_t red) {
        const std::string at = fmt_num(cutoff);
        return "Blue regions (" + name + " <= " + at + "): " + std::to_string(blue) + "   Red regions (" + name + " > " + at + "): " + std::to_string(red);
    }
    static constexpr const char* kBlue = "#2563EB";
    static constexpr const char* kRed = "#DC2626";
};

// ============================================================================
// Data by sample (region or location) and time slice
// ============================================================================
struct Panel {
    std::string data_name, slice_name;
    std::vector<std::string> samples;
    std::vector<std::vector<double>> y;  // [sample][slice]
    std::vector<double> at;              // slice values
    std::vector<std::string> slices;     // slice labels; one empty label without a slicer
    std::vector<std::pair<double, double>> where;  // per sample, NaN = not given; empty without coordinate columns
    std::size_t missing{0}, repeated{0};
};

std::vector<OptionSpec> panel_options() {
    return {
        {"slice", "Slice", OptionKind::String, "", 0, 0, false, {}, "Value of the slicer (or name of the column) to display; empty: the first one"},
        {"missing_values", "Missing Values", OptionKind::Enum, "no replacement", 0, 0, false, {"no replacement", "same as previous", "interpolation"},
         "Replacement within each time series"},
        {"seasonality", "Seasonality", OptionKind::Int, 1, 1, 1000, true, {}, "Length of the season used by the interpolation"},
        {"smoothing", "Smoothing", OptionKind::Enum, "none", 0, 0, false, {"none", "running means", "running lines", "lowess", "robust lowess"},
         "Smoother applied to each time series"},
        {"smoother_width", "Smoother Width", OptionKind::Int, 3, 1, 1000, true, {}, "Number of neighbouring slices used by the smoother"},
        {"hold_scaling_constant", "Hold Scaling Constant", OptionKind::Bool, true, 0, 0, false, {},
         "One scale for all slices, so that they can be compared; otherwise each slice has its own"}
    };
}

std::vector<InputFieldSpec> panel_inputs(const char* sample) {
    const std::string what = sample;
    return {
        {"Region", what, InputKind::AnyColumn, false, "Names or codes; not used when each " + to_lower_ascii(what) + " has its own column", {}},
        {"Value", "Value", InputKind::NumericColumn, false, "Mapped value, all in one column", {}},
        {"Slicer", "Slicer", InputKind::NumericColumn, false, "Time or another variable that selects what is shown", {}},
        {"Columns", "Data Columns", InputKind::NumericColumnList, false,
         "Instead of Value: one column per time slice (with names above) or, together with a slicer, one column per " + to_lower_ascii(what), {}}
    };
}

// Replacement values of the reference documentation (Missing Values). In formulas (3) and (5) the last term is
// printed with t+s, the very value that is missing or already used; t+2s reproduces a quadratic trend as stated there.
double interpolated(double a2, double a1, double b1, double b2) {  // t-2s, t-s, t+s, t+2s
    const bool A2 = !std::isnan(a2), A1 = !std::isnan(a1), B1 = !std::isnan(b1), B2 = !std::isnan(b2);
    if (A2 && A1 && B1 && B2) return (-3.0 * a2 + 12.0 * a1 + 12.0 * b1 - 3.0 * b2) / 18.0;
    if (A2 && A1 && B1) return (-a2 + 3.0 * a1 + b1) / 3.0;
    if (A2 && A1 && B2) return (-3.0 * a2 + 8.0 * a1 + b2) / 6.0;
    if (A2 && B1 && B2) return (a2 + 8.0 * b1 - 3.0 * b2) / 6.0;
    if (A1 && B1 && B2) return (a1 + 3.0 * b1 - b2) / 3.0;
    if (A2 && A1) return -a2 + 2.0 * a1;
    if (A2 && B1) return (a2 + 2.0 * b1) / 3.0;
    if (A2 && B2) return 0.5 * (a2 + b2);
    if (A1 && B1) return 0.5 * (a1 + b1);
    if (A1 && B2) return (2.0 * a1 + b2) / 3.0;
    if (B1 && B2) return 2.0 * b1 - b2;
    return kNaN;
}

// Smoothers of "Graphics Options": q nearest neighbours in x, the point itself included. Missing values stay missing.
std::vector<double> smoothed(const std::vector<double>& x_all, const std::vector<double>& y_all, const std::string& method, std::size_t q) {
    std::vector<double> x, y;
    for (std::size_t i = 0; i < y_all.size(); ++i) {
        if (std::isnan(y_all[i])) continue;
        x.push_back(x_all[i]);
        y.push_back(y_all[i]);
    }
    const std::size_t n = x.size();
    q = std::min(q, n);
    if (n == 0) return y_all;
    const bool weighted = method == "lowess" || method == "robust lowess", line = method != "running means";
    const auto pass = [&](const std::vector<double>& robust) {
        std::vector<double> fit(n);
        std::size_t first = 0;  // window [first, first + q) of the sorted x
        for (std::size_t i = 0; i < n; ++i) {
            while (first + q < n && x[first + q] - x[i] < x[i] - x[first]) ++first;
            const double d = std::max(x[i] - x[first], x[first + q - 1] - x[i]);
            double sw = 0.0, sx = 0.0, sy = 0.0;
            std::vector<double> w(q);
            for (std::size_t k = 0; k < q; ++k) {
                const std::size_t j = first + k;
                const double u = d > 0.0 ? std::abs(x[i] - x[j]) / d : 0.0;
                w[k] = (weighted ? (u < 1.0 ? std::pow(1.0 - u * u * u, 3) : 0.0) : 1.0) * robust[j];
                sw += w[k];
                sx += w[k] * (x[j] - x[i]);
                sy += w[k] * y[j];
            }
            if (!(sw > 0.0)) {
                fit[i] = y[i];
                continue;
            }
            const double mx = sx / sw, my = sy / sw;
            double sxx = 0.0, sxy = 0.0;
            for (std::size_t k = 0; k < q; ++k) {
                const double dx = x[first + k] - x[i] - mx;
                sxx += w[k] * dx * dx;
                sxy += w[k] * dx * (y[first + k] - my);
            }
            fit[i] = line && sxx > 1e-20 * sw * d * d && d > 0.0 ? my - mx * sxy / sxx : my;
        }
        return fit;
    };
    std::vector<double> fit = pass(std::vector<double>(n, 1.0));
    if (method == "robust lowess") {
        std::vector<double> e(n);
        for (std::size_t i = 0; i < n; ++i) e[i] = std::abs(y[i] - fit[i]);
        auto sorted = e;
        std::sort(sorted.begin(), sorted.end());
        const double m = 0.5 * (sorted[(n - 1) / 2] + sorted[n / 2]);
        if (m > 0.0) {
            std::vector<double> robust(n);
            for (std::size_t i = 0; i < n; ++i) {
                const double u = e[i] / (6.0 * m);
                robust[i] = u < 1.0 ? (1.0 - u * u) * (1.0 - u * u) : 0.0;
            }
            fit = pass(robust);
        }
    }
    std::vector<double> out(y_all.size(), kNaN);
    for (std::size_t i = 0, k = 0; i < y_all.size(); ++i) if (!std::isnan(y_all[i])) out[i] = fit[k++];
    return out;
}

st::core::Result<Panel> read_panel(const st::model::DataBook& db, const ProcedureRequest& req, st::core::JobContext& job, bool coordinates) {
    auto bad = [](const std::string& msg) { return make_error(ErrorCode::InvalidArgument, msg); };
    const auto rc = resolve_optional(db, req, {"Region", "State", "Location"});
    if (!rc) return rc.error();
    const auto vc = resolve_optional(db, req, {"Value", "Data"});
    if (!vc) return vc.error();
    const auto sc = resolve_optional(db, req, {"Slicer"});
    if (!sc) return sc.error();
    std::vector<const st::model::Column*> cols;
    for (const auto& name : pick_input_list(req, {"Columns"})) {
        const auto* c = db.resolve_column(name);
        if (!c) return bad("Column not found: " + name);
        cols.push_back(c);
    }
    if (*vc && !cols.empty()) return bad("Give either Value or Data Columns, not both.");
    if (!*vc && cols.empty()) return bad("Give the values: one column (Value) or several (Data Columns).");
    for (const auto* c : cols) if (c->type == st::model::ColumnType::Text) return bad("Data columns must be numeric: " + c->name);
    if (*vc && (*vc)->type == st::model::ColumnType::Text) return bad("The value column must be numeric.");
    if (*sc && (*sc)->type == st::model::ColumnType::Text) return bad("The slicer must be numeric.");

    const st::model::Column *lon = nullptr, *lat = nullptr, *names = nullptr;
    if (coordinates) {
        const auto x = resolve_optional(db, req, {"Longitude"});
        if (!x) return x.error();
        const auto y = resolve_optional(db, req, {"Latitude"});
        if (!y) return y.error();
        const auto id = resolve_optional(db, req, {"LocationNames"});
        if (!id) return id.error();
        std::tie(lon, lat, names) = std::tuple{*x, *y, *id};
        if ((lon == nullptr) != (lat == nullptr)) return bad("Give both Longitude and Latitude, or neither.");
        if (names && !lon) return bad("Location Names need the Longitude and Latitude columns.");
    }

    Panel p;
    constexpr double kMaxCells = 5e6;
    std::map<double, std::size_t> slice_at;
    const auto set_slices = [&] {
        for (auto& [v, k] : slice_at) {
            k = p.at.size();
            p.at.push_back(v);
            p.slices.push_back(fmt_num(v, 12));
        }
    };
    if (*sc) {
        p.slice_name = (*sc)->name;
        for (std::size_t r = 0; r < (*sc)->size(); ++r) {
            if (const double v = (*sc)->as_double(r); !req.is_row_excluded(r) && st::core::is_finite_data(v)) slice_at.emplace(v, 0);
        }
        set_slices();
        if (p.at.empty()) return make_error(ErrorCode::InsufficientData, "The slicer has no values.");
    }
    const auto put = [&](std::size_t sample, std::size_t slice, double v) {
        double& cell = p.y[sample][slice];
        if (std::isnan(cell)) cell = v;
        else ++p.repeated;
    };
    std::vector<std::size_t> first_row;  // per sample, for coordinates on the data rows

    if (!cols.empty() && *sc) {  // structure 2: one column per sample
        if (*rc) return bad("With a slicer, Data Columns hold one column per region or location; leave the names empty.");
        if (static_cast<double>(cols.size()) * static_cast<double>(p.at.size()) > kMaxCells) return bad("Too many samples and time slices.");
        p.data_name = "Data";
        for (const auto* c : cols) {
            p.samples.push_back(c->name);
            p.y.emplace_back(p.at.size(), kNaN);
            for (std::size_t r = 0; r < std::min(c->size(), (*sc)->size()); ++r) {
                const double v = c->as_double(r), s = (*sc)->as_double(r);
                if (req.is_row_excluded(r) || !st::core::is_finite_data(s) || !st::core::is_finite_data(v)) continue;
                put(p.samples.size() - 1, slice_at.at(s), v);
            }
        }
        if (lon && !names) return bad("With one column per location, give the coordinates together with Location Names.");
    } else {
        if (!*rc) return bad("Give the column with the region or location names.");
        const bool by_column = !cols.empty();  // structure 3
        if (by_column) {
            p.data_name = "Data";
            bool numeric = true;
            for (const auto* c : cols) {
                double v = 0.0;
                const auto res = st::core::from_chars(c->name.data(), c->name.data() + c->name.size(), v);
                numeric = numeric && res.ec == std::errc() && res.ptr == c->name.data() + c->name.size() && (p.at.empty() || v > p.at.back());
                p.at.push_back(v);
                p.slices.push_back(c->name);
            }
            if (!numeric) std::iota(p.at.begin(), p.at.end(), 1.0);
        } else {
            p.data_name = (*vc)->name;
            if (!*sc) {
                p.at = {0.0};
                p.slices = {""};
            }
        }
        // Rows with their own coordinates are separate locations when there is no time axis.
        const bool separate = lon && !names && !*sc;
        const std::size_t n = by_column ? (*rc)->size() : std::min((*rc)->size(), (*vc)->size());
        std::unordered_map<std::string, std::size_t> sample_at;
        for (std::size_t r = 0; r < n; ++r) {
            if (r % 4096 == 0) job.throw_if_cancelled();
            if (req.is_row_excluded(r)) continue;
            const double s = *sc && r < (*sc)->size() ? (*sc)->as_double(r) : 0.0;
            const double v = by_column ? 0.0 : (*vc)->as_double(r);
            if ((*rc)->is_missing(r) || !st::core::is_finite_data(s) || (*sc && r >= (*sc)->size()) || (!*sc && !st::core::is_finite_data(v))) {
                ++p.missing;
                continue;
            }
            const std::string name = (*rc)->as_string(r);
            std::size_t at = p.samples.size();
            if (!separate) at = sample_at.try_emplace(name, at).first->second;
            if (at == p.samples.size()) {
                if (static_cast<double>(at + 1) * static_cast<double>(p.at.size()) > kMaxCells) return bad("Too many samples and time slices.");
                p.samples.push_back(name);
                p.y.emplace_back(p.at.size(), kNaN);
                first_row.push_back(r);
            }
            if (by_column) {
                for (std::size_t k = 0; k < cols.size(); ++k) {
                    const double c = r < cols[k]->size() ? cols[k]->as_double(r) : kNaN;
                    if (st::core::is_finite_data(c)) put(at, k, c);
                }
            } else if (st::core::is_finite_data(v)) {
                put(at, *sc ? slice_at.at(s) : 0, v);
            }
        }
    }
    if (p.samples.empty()) return make_error(ErrorCode::InsufficientData, "There are no rows with a name and a value.");

    if (lon) {
        const auto at_row = [&](std::size_t r) {
            const double x = r < lon->size() ? lon->as_double(r) : kNaN, y = r < lat->size() ? lat->as_double(r) : kNaN;
            return st::core::is_finite_data(x) && st::core::is_finite_data(y) ? std::pair{x, y} : std::pair{kNaN, kNaN};
        };
        if (names) {
            std::unordered_map<std::string, std::pair<double, double>> table;
            for (std::size_t r = 0; r < names->size(); ++r) {
                if (!names->is_missing(r) && !std::isnan(at_row(r).first)) table.try_emplace(normalized_name(names->as_string(r)), at_row(r));
            }
            for (const auto& s : p.samples) {
                const auto it = table.find(normalized_name(s));
                p.where.push_back(it == table.end() ? std::pair{kNaN, kNaN} : it->second);
            }
        } else {
            for (const auto r : first_row) p.where.push_back(at_row(r));
        }
    }

    // Missing values, then smoothing
    const std::string fill = to_lower_ascii(req.option_str("missing_values", "no replacement"));
    const std::string smoother = to_lower_ascii(req.option_str("smoothing", "none"));
    const auto season = bounded_int(req, "seasonality", 1, 1, 1000);
    if (!season) return season.error();
    const auto width = bounded_int(req, "smoother_width", 3, 1, 1000);
    if (!width) return width.error();
    for (std::size_t j = 0; j < p.y.size(); ++j) {
        if (j % 256 == 0) job.throw_if_cancelled();
        auto& y = p.y[j];
        if (fill == "same as previous") {
            for (std::size_t k = 1; k < y.size(); ++k) if (std::isnan(y[k])) y[k] = y[k - 1];
        } else if (fill == "interpolation") {
            const auto old = y;
            const auto s = static_cast<std::ptrdiff_t>(*season), size = static_cast<std::ptrdiff_t>(old.size());
            const auto get = [&](std::ptrdiff_t k) { return k >= 0 && k < size ? old[static_cast<std::size_t>(k)] : kNaN; };
            for (std::ptrdiff_t k = 0; k < size; ++k) {
                if (std::isnan(get(k))) y[static_cast<std::size_t>(k)] = interpolated(get(k - 2 * s), get(k - s), get(k + s), get(k + 2 * s));
            }
        }
        if (smoother != "none") y = smoothed(p.at, y, smoother, static_cast<std::size_t>(*width));
    }
    return p;
}

st::core::Result<std::size_t> chosen_slice(const Panel& p, const ProcedureRequest& req) {
    const std::string want = req.option_str("slice", "");
    if (want.empty()) return std::size_t{0};
    for (std::size_t k = 0; k < p.slices.size(); ++k) if (!p.slices[k].empty() && p.slices[k] == want) return k;
    double v = 0.0;
    const auto r = st::core::from_chars(want.data(), want.data() + want.size(), v);
    if (r.ec == std::errc() && r.ptr == want.data() + want.size()) {
        for (std::size_t k = 0; k < p.at.size(); ++k) if (!p.slices[k].empty() && p.at[k] == v) return k;
    }
    return make_error(ErrorCode::InvalidArgument,
                      p.slices.front().empty() ? "There is only one slice; clear the Slice option or give a slicer."
                                               : "There is no slice '" + want + "'; the slices run from " + p.slices.front() + " to " + p.slices.back() + ".");
}

std::pair<double, double> range_of(const std::vector<std::vector<double>>& y) {
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    for (const auto& row : y) for (const double v : row) if (!std::isnan(v)) lo = std::min(lo, v), hi = std::max(hi, v);
    return {lo, hi};
}

std::vector<double> at_slice(const std::vector<std::vector<double>>& y, std::size_t slice) {
    std::vector<double> v;
    for (const auto& row : y) v.push_back(row[slice]);
    return v;
}

std::string slice_title(const std::string& name, const std::string& slice) { return slice.empty() || name.empty() ? slice : name + " = " + slice; }

// Whether the plot gets a frame for each slice.
bool wants_frames(const Panel& p, std::size_t items, ProcedureOutput& out) {
    if (p.slices.size() < 2) return false;
    if (fits_in_frames(p.slices.size(), items)) return true;
    out.warnings.push_back("Too many slices and places for the slice slider; the plot shows only the chosen slice.");
    return false;
}

void report_panel(ProcedureOutput& out, const Panel& p) {
    note_dropped(out, p.missing);
    if (p.repeated > 0) {
        out.warnings.push_back(std::to_string(p.repeated) + " value(s) repeat a name" + (p.slices.size() > 1 ? " and time slice" : "") +
                               " and are ignored; the first one is used" + (p.slices.front().empty() ? " (give a slicer for data over time)." : "."));
    }
    out.scalars["slices"] = static_cast<double>(p.slices.size());
}

// ============================================================================
// STATLETVISUALIZEUS: Demographic Map Visualizer (Regions)
// ============================================================================
class RegionVisualizerProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETVISUALIZEUS", "Demographic Map Visualizer (Regions)", "Statlets/Mapping/Demographic Map Visualizer (Regions)",
                         "Statlets", "Colours regions by a value that may change over time; shows one time slice.", {"statlet", "map", "us", "geo"});
    }
    std::vector<InputFieldSpec> inputs() const override { return panel_inputs("Region"); }
    std::vector<OptionSpec> options() const override {
        auto o = panel_options();
        o.push_back({"color_treatment", "Color Treatment", OptionKind::Enum, "continuous", 0, 0, false, {"continuous", "discrete"},
                     "Shades from blue to red, or one colour for each value"});
        o.push_back({"color_from", "Colors From", OptionKind::Double, nullptr, 0, 0, false, {}, "Value drawn blue; empty: smallest value"});
        o.push_back({"color_to", "Colors To", OptionKind::Double, nullptr, 0, 0, false, {}, "Value drawn red; empty: largest value"});
        o.push_back({"color_by", "Colors By", OptionKind::Double, nullptr, 0, 0, false, {}, "Step of the colour key"});
        add_map_options(o);
        return o;
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Mapped Summary", OutputKind::Table, true, {}},
            {"plot", "Demographic Map Visualizer (Regions)", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db, const ProcedureRequest& req, st::core::JobContext& job) const override {
        auto panel = read_panel(db, req, job, false);
        if (!panel) return panel.error();
        const auto slice = chosen_slice(*panel, req);
        if (!slice) return slice.error();
        const auto chosen = choose_map(req, {panel->samples.begin(), panel->samples.end()}, false);
        if (!chosen) return chosen.error();
        const auto& map = *chosen->map;
        const auto view = MapView::make(map, req);
        if (!view) return view.error();

        Unplaced unplaced;
        std::vector<std::vector<double>> value(map.regions.size(), std::vector<double>(panel->slices.size(), kNaN));
        std::vector<bool> matched(map.regions.size(), false);
        for (std::size_t j = 0; j < panel->samples.size(); ++j) {
            const int at = map.find(panel->samples[j]);
            if (at < 0) {
                unplaced.add(panel->samples[j], at == BoundaryMap::kAmbiguous ? "Belongs to several regions of the map" : kNotFound);
                continue;
            }
            const auto k = static_cast<std::size_t>(at);
            for (std::size_t s = 0; s < panel->slices.size(); ++s) {
                const double v = panel->y[j][s];
                if (std::isnan(value[k][s])) value[k][s] = v;
                else if (!std::isnan(v) && s == *slice) ++panel->repeated;  // the same region under two names
            }
            matched[k] = true;
        }
        const auto [lo, hi] = range_of(value);
        if (lo > hi) {
            return make_error(ErrorCode::InsufficientData, "No recognized region names or codes with data found (map: " + map.name + ").");
        }

        PlotSpec p;
        p.key = "plot";
        p.title = "Demographic Map Visualizer: " + panel->data_name;
        p.subtitle = slice_title(panel->slice_name, panel->slices[*slice]);
        const bool constant = req.option_bool("hold_scaling_constant", true);
        // A slice without data keeps the common scale.
        const auto scale_at = [&](std::size_t s) {
            const auto v = at_slice(value, s);
            const bool own = !constant && std::any_of(v.begin(), v.end(), [](double x) { return !std::isnan(x); });
            return make_scale(req, panel->data_name, own ? std::vector<std::vector<double>>{v} : value);
        };
        const auto scale = scale_at(*slice);
        if (!scale) return scale.error();
        p.legend = scale->legend;

        struct Look {
            std::vector<std::string> fills, tips;
            std::vector<bool> known;
        };
        const auto look = [&](std::size_t s, const Scale& colours) {
            Look l{std::vector<std::string>(map.regions.size()), std::vector<std::string>(map.regions.size()), std::vector<bool>(map.regions.size(), false)};
            for (std::size_t i = 0; i < map.regions.size(); ++i) {
                if (!matched[i]) continue;
                const double v = value[i][s];
                l.known[i] = !std::isnan(v);
                l.tips[i] = l.known[i] ? fmt_num(v) : "no data";
                if (l.known[i]) l.fills[i] = colours.color(v);
            }
            return l;
        };
        ProcedureOutput out;
        if (wants_frames(*panel, map.regions.size(), out)) {
            for (std::size_t s = 0; s < panel->slices.size(); ++s) {
                job.throw_if_cancelled();
                const auto own = constant ? scale : scale_at(s);
                if (!own && !scale->levels.empty()) return own.error();  // discrete colours of another slice do not fit
                const Scale& used = own ? *own : *scale;  // e.g. the whole slice lies below a given "Colors From"
                const auto l = look(s, used);
                PlotFrame f;
                f.label = panel->slices[s];
                f.subtitle = slice_title(panel->slice_name, panel->slices[s]);
                if (!constant) f.legend = used.legend;
                view->fill_frame(f, l.fills, l.tips, l.known);
                p.frames.push_back(std::move(f));
            }
            p.frame = *slice;
            p.frame_name = panel->slice_name.empty() ? "Slice" : panel->slice_name;
        }

        std::vector<double> shown;
        TableOutput t;
        t.key = "table";
        t.title = "Mapped Values" + (p.subtitle.empty() ? std::string() : " (" + p.subtitle + ")");
        t.headers = {"Region", "Lon", "Lat", "Value"};
        for (std::size_t i = 0; i < map.regions.size(); ++i) {
            if (!matched[i]) continue;
            const auto& r = map.regions[i];
            t.rows.push_back({region_name(r), r.label_x, r.label_y, value[i][*slice]});
            if (!std::isnan(value[i][*slice])) shown.push_back(value[i][*slice]);
        }
        const auto now = look(*slice, *scale);
        view->draw(p, now.fills, now.tips, now.known);

        out.procedure_id = "STATLETVISUALIZEUS";
        out.title = "Demographic Map Visualizer (Regions)";
        report_panel(out, *panel);
        out.tables.push_back(std::move(t));
        unplaced.report(out, map.name);
        out.scalars["matched"] = static_cast<double>(shown.size());
        if (!shown.empty()) out.scalars["mean"] = st::math::compute_summary_stats(shown).mean;
        else out.warnings.push_back("No region has data in this slice.");
        out.analysis_summary = std::to_string(shown.size()) + " region(s) with " + panel->data_name + (p.subtitle.empty() ? "" : ", " + p.subtitle) + ".";
        out.plots.push_back(std::move(p));
        name_map(out, map);
        return out;
    }

private:
    struct Scale {
        std::map<double, std::string> levels;  // discrete colours
        double from{0.0}, to{0.0};
        std::vector<PlotLegendEntry> legend;

        [[nodiscard]] std::string color(double v) const {
            return levels.empty() ? gradient(to > from ? share(v, from, to) : 0.0) : levels.at(v);
        }
    };

    static st::core::Result<Scale> make_scale(const ProcedureRequest& req, const std::string& name, const std::vector<std::vector<double>>& y) {
        Scale s;
        s.legend.push_back({name, ""});
        if (to_lower_ascii(req.option_str("color_treatment", "continuous")) == "discrete") {
            for (const auto& row : y) for (const double v : row) if (!std::isnan(v)) s.levels.emplace(v, "");
            if (s.levels.size() > kMaxClasses) return make_error(ErrorCode::InvalidArgument, "More than 100 different values; use the continuous colour treatment.");
            std::size_t k = 0;
            for (auto& [v, c] : s.levels) {
                c = s.levels.size() <= 12 ? std::string(palette_color(k)) : gradient(static_cast<double>(k) / static_cast<double>(s.levels.size() - 1));
                s.legend.push_back({fmt_num(v), c});
                ++k;
            }
            return s;
        }
        const auto [lo, hi] = range_of(y);
        s.from = req.option_double("color_from", lo);
        s.to = req.option_double("color_to", hi);
        if (s.from > s.to || (s.from == s.to && lo != hi)) return make_error(ErrorCode::InvalidArgument, "Colors To must be larger than Colors From.");
        const double half = 0.5 * s.to - 0.5 * s.from;
        const double by = req.option_double("color_by", 0.5 * half);
        const double steps = half > 0.0 ? 2.0 * (half / by) : 0.0;
        if (half > 0.0 && !(by > 0.0 && steps <= static_cast<double>(kMaxClasses))) {
            return make_error(ErrorCode::InvalidArgument, "Colors By must be positive and give at most 100 steps.");
        }
        for (int k = 0; k <= static_cast<int>(steps + 1e-9); ++k) {
            const double v = (s.from + 0.5 * k * by) + 0.5 * k * by;  // k * by alone can overflow
            s.legend.push_back({fmt_num(v), s.color(v)});
        }
        return s;
    }
};

// ============================================================================
// STATLETVISUALIZEUS2: Demographic Map Visualizer (Locations)
// ============================================================================
class LocationVisualizerProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETVISUALIZEUS2", "Demographic Map Visualizer (Locations)", "Statlets/Mapping/Demographic Map Visualizer (Locations)",
                         "Statlets", "Bubbles at cities, regions or given coordinates, sized by a value that may change over time.",
                         {"statlet", "map", "us", "geo", "city"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        auto f = panel_inputs("Location");
        f[0].description = "Cities such as 'Portland, OR' or 'Lyon, France', or region names; other places need coordinates";
        f.push_back({"Longitude", "Longitude", InputKind::NumericColumn, false, "Degrees, west negative; x coordinate for a boundary file", {}});
        f.push_back({"Latitude", "Latitude", InputKind::NumericColumn, false, "Degrees; y coordinate for a boundary file", {}});
        f.push_back({"LocationNames", "Location Names", InputKind::AnyColumn, false,
                     "Names that go with Longitude and Latitude when these are a separate list, not on the data rows", {}});
        return f;
    }
    std::vector<OptionSpec> options() const override {
        auto o = panel_options();
        const std::vector<OptionSpec> more = {
            {"ambiguous_cities", "Cities with Namesakes", OptionKind::Enum, "leave out", 0, 0, false, {"leave out", "use largest city"},
             "A bare name such as Paris that several cities carry: listed as not placed, or placed at the largest of them and reported"},
            {"omit_incomplete", "Omit Incomplete Samples", OptionKind::Bool, false, 0, 0, false, {}, "Show only locations with data in every slice"},
            {"slice_label", "Slice Label", OptionKind::String, "", 0, 0, false, {}, "Text before the slice in the title; empty: name of the slicer"},
            {"bubble_min", "Minimum Bubble Size", OptionKind::Double, 3.0, 1.0, 100.0, true, {}, "Radius in pixels of the smallest value"},
            {"bubble_max", "Maximum Bubble Size", OptionKind::Double, 15.0, 1.0, 100.0, true, {}, "Radius in pixels of the largest value"},
            {"bubble_labels", "Labels", OptionKind::Enum, "none", 0, 0, false, {"none", "all", "highlighted", "selected"}, "Bubbles that carry their name"},
            {"selected", "Selected Identifiers", OptionKind::String, "", 0, 0, false, {}, "Names separated by semicolons, for labels and highlighting"},
            {"highlight", "Highlight", OptionKind::Enum, "all", 0, 0, false, {"all", "increases", "decreases", "increases and decreases", "selected"},
             "Bubbles drawn in full colour; changes are measured from the previous slice"},
            {"highlight_increase", "Increase of at Least", OptionKind::Double, 10.0, 0.0, 1e12, true, {}, "Change that counts as an increase"},
            {"highlight_decrease", "Decrease of at Least", OptionKind::Double, 10.0, 0.0, 1e12, true, {}, "Change that counts as a decrease"},
            {"highlight_percent", "Changes in Percent", OptionKind::Bool, true, 0, 0, false, {}, "Relative to the previous slice"}
        };
        o.insert(o.end(), more.begin(), more.end());
        add_map_options(o);
        return o;
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Mapped Summary", OutputKind::Table, true, {}},
            {"plot", "Demographic Map Visualizer (Locations)", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db, const ProcedureRequest& req, st::core::JobContext& job) const override {
        auto panel = read_panel(db, req, job, true);
        if (!panel) return panel.error();
        const auto slice = chosen_slice(*panel, req);
        if (!slice) return slice.error();
        const std::size_t now = *slice;
        const double r_min = req.option_double("bubble_min", 3.0), r_max = req.option_double("bubble_max", 15.0);
        if (!(r_max >= r_min && r_min > 0.0)) return make_error(ErrorCode::InvalidArgument, "The maximum bubble size must not be below the minimum.");

        const bool given = !panel->where.empty();
        std::vector<std::pair<double, double>> points;
        for (const auto& w : panel->where) if (std::abs(w.first) <= 180.0 && std::abs(w.second) <= 90.0) points.push_back(w);
        const auto chosen = choose_map(req, {panel->samples.begin(), panel->samples.end()}, true, points);
        if (!chosen) return chosen.error();
        const auto& map = *chosen->map;
        const auto view = MapView::make(map, req);
        if (!view) return view.error();

        struct Spot {
            std::size_t sample;
            std::string label;
            double lon, lat;
        };
        std::vector<Spot> spots;
        Unplaced unplaced;
        std::set<std::pair<double, double>> taken;
        std::string both, chosen_cities;
        std::size_t choices = 0;
        const bool largest = to_lower_ascii(req.option_str("ambiguous_cities", "leave out")) == "use largest city";
        std::size_t incomplete = 0, repeated = 0;
        const bool complete_only = req.option_bool("omit_incomplete", false);
        for (std::size_t j = 0; j < panel->samples.size(); ++j) {
            if (j % 1024 == 0) job.throw_if_cancelled();
            const std::string& name = panel->samples[j];
            Spot s{j, name, kNaN, kNaN};
            if (given) {
                std::tie(s.lon, s.lat) = panel->where[j];
                if (std::isnan(s.lon) || (map.geographic && !(std::abs(s.lon) <= 180.0 && std::abs(s.lat) <= 90.0))) {
                    unplaced.add(name, "No usable coordinates");
                    continue;
                }
            } else {
                const int region = map.find(name);
                const auto city = find_city(name, map.kind, largest);
                if (region >= 0) {
                    const auto& r = map.regions[static_cast<std::size_t>(region)];
                    s.label = r.ids[0];
                    std::tie(s.lon, s.lat) = std::pair{r.label_x, r.label_y};
                    if ((city.city || city.ambiguous) && normalized_name(name).size() > 3) both += (both.empty() ? "" : ", ") + name;
                } else if (city.city) {
                    std::tie(s.lon, s.lat) = std::pair{city.city->lon, city.city->lat};
                    if (city.ambiguous && ++choices <= 20) {
                        chosen_cities += (choices > 1 ? "; " : "") + name + " = " + city.city->admin + ", " + city.city->country;
                    }
                } else {
                    unplaced.add(name, city.ambiguous || region == BoundaryMap::kAmbiguous ? kSeveral : kNotFound);
                    continue;
                }
                if (!taken.insert({s.lon, s.lat}).second) {
                    ++repeated;
                    continue;
                }
            }
            if (complete_only && std::any_of(panel->y[j].begin(), panel->y[j].end(), [](double v) { return std::isnan(v); })) {
                ++incomplete;
                continue;
            }
            spots.push_back(std::move(s));
        }
        if (spots.empty()) {
            return make_error(ErrorCode::InsufficientData,
                              incomplete > 0 ? "No location has data in every slice."
                                             : "No location could be placed (map: " + map.name + "). Write cities with their state or country, or give Longitude and Latitude.");
        }

        std::vector<std::vector<double>> used;
        for (const auto& s : spots) used.push_back(panel->y[s.sample]);
        const bool constant = req.option_bool("hold_scaling_constant", true);
        const auto common = range_of(used);
        const auto range_at = [&](std::size_t at) {
            if (constant) return common;
            const auto own = range_of({at_slice(used, at)});
            return own.first > own.second ? common : own;
        };

        std::set<std::string> selected;
        for (std::string rest = req.option_str("selected", ""); !rest.empty();) {
            const auto end = std::min(rest.find(';'), rest.size());
            if (const auto key = normalized_name(std::string_view(rest).substr(0, end)); !key.empty()) selected.insert(key);
            rest.erase(0, std::min(end + 1, rest.size()));
        }
        const std::string highlight = to_lower_ascii(req.option_str("highlight", "all"));
        const std::string labels = to_lower_ascii(req.option_str("bubble_labels", "none"));
        const double up = req.option_double("highlight_increase", 10.0), down = req.option_double("highlight_decrease", 10.0);
        const bool percent = req.option_bool("highlight_percent", true);
        const auto is_selected = [&](const Spot& s) { return selected.contains(normalized_name(panel->samples[s.sample])); };
        const auto stands_out = [&](const Spot& s, std::size_t at) {
            if (highlight == "all") return true;
            if (highlight == "selected") return is_selected(s);
            if (at == 0) return false;
            const double before = panel->y[s.sample][at - 1];
            double change = panel->y[s.sample][at] - before;
            if (percent) change = 100.0 * change / std::abs(before);
            return (highlight != "decreases" && change > 0.0 && change >= up) || (highlight != "increases" && change < 0.0 && -change >= down);
        };

        PlotSpec p;
        p.key = "plot";
        p.title = "Demographic Map Visualizer: " + panel->data_name;
        const std::string prefix = req.option_str("slice_label", "").empty() ? panel->slice_name : req.option_str("slice_label", "");
        p.subtitle = slice_title(prefix, panel->slices[now]);

        // Bubbles of one slice, the largest first so that it does not cover the others
        const auto order_at = [&](std::size_t at) {
            std::vector<std::size_t> order;
            for (std::size_t k = 0; k < spots.size(); ++k) if (!std::isnan(used[k][at])) order.push_back(k);
            std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return used[a][at] > used[b][at]; });
            return order;
        };
        std::vector<std::pair<double, double>> places;
        for (const auto& s : spots) places.push_back(view->place(s.lon, s.lat));
        const auto bubbles_at = [&](std::size_t at) {
            PlotSeries bright, pale;
            bright.name = panel->data_name;
            bright.color = "#DC2626";
            pale.name = "Not highlighted";
            pale.color = "#CBD5E1";
            bright.kind = pale.kind = PlotKind::Bubble;
            const auto [lo, hi] = range_at(at);
            for (const auto k : order_at(at)) {
                const double v = used[k][at];
                auto& to = stands_out(spots[k], at) ? bright : pale;
                to.x.push_back(places[k].first);
                to.y.push_back(places[k].second);
                to.z.push_back(v);
                to.size.push_back(hi > lo ? r_min + (r_max - r_min) * share(v, lo, hi) : 0.5 * (r_min + r_max));
                to.labels.push_back(spots[k].label);
            }
            std::vector<PlotSeries> out;
            if (!pale.x.empty()) out.push_back(std::move(pale));
            out.push_back(std::move(bright));
            return out;
        };
        const auto notes_at = [&](std::size_t at) {
            const auto [lo, hi] = range_at(at);
            std::vector<std::string> notes;
            if (hi > lo) notes.push_back("Bubble radius: " + fmt_num(r_min) + " px = " + fmt_num(lo) + ", " + fmt_num(r_max) + " px = " + fmt_num(hi));
            else if (hi == lo) notes.push_back("Bubble radius: " + fmt_num(0.5 * (r_min + r_max)) + " px = " + fmt_num(lo));
            return notes;
        };
        const auto labelled = [&](std::size_t k, std::size_t at) {
            return !std::isnan(used[k][at]) &&
                   (labels == "all" || (labels == "highlighted" && stands_out(spots[k], at)) || (labels == "selected" && is_selected(spots[k])));
        };

        ProcedureOutput out;
        std::vector<std::size_t> with_text;  // spots that carry their name in some slice
        const bool moving = wants_frames(*panel, spots.size() + map.regions.size(), out);
        for (const auto k : order_at(now)) if (labelled(k, now)) with_text.push_back(k);
        if (moving) {
            for (std::size_t k = 0; k < spots.size(); ++k) {
                bool later = false;
                for (std::size_t at = 0; at < panel->slices.size() && !later; ++at) later = labelled(k, at);
                if (later && !labelled(k, now)) with_text.push_back(k);
            }
            for (std::size_t at = 0; at < panel->slices.size(); ++at) {
                job.throw_if_cancelled();
                PlotFrame f;
                f.label = panel->slices[at];
                f.subtitle = slice_title(prefix, panel->slices[at]);
                f.series = bubbles_at(at);
                if (!constant) f.annotations = notes_at(at);
                if (!with_text.empty()) {
                    view->fill_frame(f, {}, {}, {});
                    f.names.clear();  // the same in all frames
                    f.labels.resize(map.regions.size());
                    for (const auto k : with_text) f.labels.push_back(labelled(k, at) ? panel->samples[spots[k].sample] : "");
                }
                p.frames.push_back(std::move(f));
            }
            p.frame = now;
            p.frame_name = prefix.empty() ? "Slice" : prefix;
        }

        TableOutput t;
        t.key = "table";
        t.title = "Mapped Values" + (p.subtitle.empty() ? std::string() : " (" + p.subtitle + ")");
        t.headers = {"Region", "Lon", "Lat", "Value"};
        std::vector<double> shown;
        for (const auto k : order_at(now)) {
            const double v = used[k][now];
            shown.push_back(v);
            t.rows.push_back({panel->samples[spots[k].sample], spots[k].lon, spots[k].lat, v});
        }
        p.series = bubbles_at(now);
        const auto on_map = p.series.back().x.size();
        p.show_legend = p.series.size() > 1 || std::any_of(p.frames.begin(), p.frames.end(), [](const auto& f) { return f.series.size() > 1; });
        view->draw(p, {}, {}, {});
        for (const auto k : with_text) {
            PlotShape text;
            text.name = panel->samples[spots[k].sample];
            text.label = labelled(k, now) ? text.name : "";
            std::tie(text.label_x, text.label_y) = places[k];
            p.shapes.push_back(std::move(text));
        }
        p.annotations = notes_at(now);

        out.procedure_id = "STATLETVISUALIZEUS2";
        out.title = "Demographic Map Visualizer (Locations)";
        report_panel(out, *panel);
        if (repeated > 0) out.warnings.push_back(std::to_string(repeated) + " name(s) denote a place that is already on the map and are ignored.");
        if (!both.empty()) out.warnings.push_back("Read as regions, although cities of the same name exist (write 'New York, NY' for the city): " + both + ".");
        if (choices > 0) {
            out.warnings.push_back(std::to_string(choices) + " name(s) belong to several cities; the largest one is used: " + chosen_cities + (choices > 20 ? "; and others." : "."));
        }
        if (incomplete > 0) out.warnings.push_back(std::to_string(incomplete) + " location(s) without data in every slice omitted.");
        out.tables.push_back(std::move(t));
        unplaced.report(out, map.name);
        out.scalars["matched"] = static_cast<double>(shown.size());
        out.scalars["highlighted"] = static_cast<double>(on_map);
        if (!shown.empty()) out.scalars["mean"] = st::math::compute_summary_stats(shown).mean;
        else out.warnings.push_back("No location has data in this slice.");
        out.analysis_summary = std::to_string(shown.size()) + " location(s) with " + panel->data_name + (p.subtitle.empty() ? "" : ", " + p.subtitle) + ".";
        out.plots.push_back(std::move(p));
        name_map(out, map);
        return out;
    }
};

}  // namespace

void register_map_procedures(st::engine::ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<UsMapProc>());
    registry.register_procedure(std::make_shared<MapBrushingProc>());
    registry.register_procedure(std::make_shared<RegionVisualizerProc>());
    registry.register_procedure(std::make_shared<LocationVisualizerProc>());
}

}  // namespace st::proc
