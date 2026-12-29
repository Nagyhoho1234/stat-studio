#include "maps.hpp"
#include "plots_helpers.hpp"
#include "process_runner.hpp"

#include "st/core/number.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>

namespace st::proc::maps {

using st::core::ErrorCode;
using st::core::make_error;

namespace {

constexpr double kDegree = ps::kPi / 180.0;

std::vector<std::string> split(std::string_view s, char sep) {
    std::vector<std::string> out;
    while (!s.empty()) {
        const auto end = std::min(s.find(sep), s.size());
        if (end > 0) out.emplace_back(s.substr(0, end));
        s.remove_prefix(std::min(end + 1, s.size()));
    }
    return out;
}

// Next code point of valid UTF-8; an invalid byte is returned as is.
std::uint32_t next_letter(std::string_view s, std::size_t& i) {
    const auto b = static_cast<unsigned char>(s[i]);
    const int extra = b >= 0xF0 ? 3 : (b >= 0xE0 ? 2 : (b >= 0xC0 ? 1 : 0));
    std::uint32_t cp = extra == 0 ? b : b & (0x3Fu >> extra);
    ++i;
    for (int k = 0; k < extra && i < s.size(); ++k, ++i) cp = (cp << 6) | (static_cast<unsigned char>(s[i]) & 0x3Fu);
    return cp;
}

double ring_area(const std::vector<double>& r) {
    double a = 0.0;
    for (std::size_t i = 0, j = r.size() - 2; i + 1 < r.size(); j = i, i += 2) a += r[j] * r[i + 1] - r[i] * r[j + 1];
    return 0.5 * a;
}

// A label position inside the largest ring: the middle of its widest part at the height of the centre.
void set_label_point(Region& region) {
    const std::vector<double>* big = nullptr;
    double largest = -1.0;
    for (const auto& r : region.rings) {
        if (const double a = std::abs(ring_area(r)); a > largest) {
            largest = a;
            big = &r;
        }
    }
    if (!big) return;
    const auto& r = *big;
    double lo = r[1], hi = r[1];
    for (std::size_t i = 0; i < r.size(); i += 2) {
        lo = std::min(lo, r[i + 1]);
        hi = std::max(hi, r[i + 1]);
    }
    region.label_x = r[0];
    region.label_y = 0.5 * (lo + hi);
    double widest = -1.0;
    for (int step = 0; step < 9; ++step) {
        const double y = lo + (hi - lo) * (0.5 + (step % 2 ? 0.05 : -0.05) * ((step + 1) / 2));
        std::vector<double> cuts;
        for (std::size_t i = 0, j = r.size() - 2; i < r.size(); j = i, i += 2) {
            if ((r[i + 1] > y) != (r[j + 1] > y)) cuts.push_back(r[i] + (y - r[i + 1]) * (r[j] - r[i]) / (r[j + 1] - r[i + 1]));
        }
        std::sort(cuts.begin(), cuts.end());
        for (std::size_t i = 0; i + 1 < cuts.size(); i += 2) {
            if (cuts[i + 1] - cuts[i] > widest * 1.05) {
                widest = cuts[i + 1] - cuts[i];
                region.label_x = 0.5 * (cuts[i] + cuts[i + 1]);
                region.label_y = y;
            }
        }
    }
}

BoundaryMap build(MapKind kind, const char* name, const MapData& d) {
    BoundaryMap m;
    m.kind = kind;
    m.name = name;
    for (const auto& src : d.regions) {
        Region r;
        r.ids = split(src.ids, '|');
        r.label_x = src.label_lon;
        r.label_y = src.label_lat;
        for (int k = 0; k < src.ring_count; ++k) {
            const auto& ring = d.rings[static_cast<std::size_t>(src.first_ring + k)];
            std::vector<double> xy;
            xy.reserve(2 * static_cast<std::size_t>(ring.count));
            for (int i = 2 * ring.first; i < 2 * (ring.first + ring.count); ++i) {
                xy.push_back(1e-4 * d.points[static_cast<std::size_t>(i)]);
            }
            r.rings.push_back(std::move(xy));
        }
        const int at = static_cast<int>(m.regions.size());
        for (const auto& id : r.ids) m.add_name(id, at);
        for (const auto& id : split(src.aliases, '|')) m.add_name(id, at);
        m.regions.push_back(std::move(r));
    }
    return m;
}

// ---- Boundary files. They are untrusted: every count is checked against the file size. ----
constexpr std::uintmax_t kMaxFileBytes = 64u * 1024u * 1024u;

st::core::Result<std::string> read_file(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return make_error(ErrorCode::IoError, "Boundary file not found: " + utf8_native(path));
    const auto bytes = std::filesystem::file_size(path, ec);
    if (ec || bytes > kMaxFileBytes) return make_error(ErrorCode::IoError, "The boundary file cannot be read or is larger than 64 MB: " + utf8_native(path));
    std::ifstream in(path, std::ios::binary);
    return std::string{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

bool is_utf8(const std::string& s) { return utf8_clean(s) == s; }

std::string to_utf8(const std::string& s) {  // Latin-1 when it is not UTF-8
    if (is_utf8(s)) return s;
    std::string out;
    for (const char ch : s) {
        const auto b = static_cast<unsigned char>(ch);
        if (b < 0x80) {
            out += ch;
        } else {
            out += static_cast<char>(0xC0 | (b >> 6));
            out += static_cast<char>(0x80 | (b & 0x3F));
        }
    }
    return out;
}

void add_record(BoundaryMap& m, std::unordered_map<std::string, std::size_t>& known, std::vector<std::string> ids,
                std::vector<std::vector<double>> rings) {
    std::string key;
    for (const auto& id : ids) key += id + '\n';
    const bool named = std::any_of(ids.begin(), ids.end(), [](const auto& id) { return !id.empty(); });
    // Islands are often separate records with the same identifiers.
    const auto [it, fresh] = named ? known.try_emplace(key, m.regions.size()) : std::pair{known.end(), true};
    if (fresh) {
        m.regions.push_back({std::move(ids), 0.0, 0.0, std::move(rings)});
    } else {
        auto& to = m.regions[it->second].rings;
        to.insert(to.end(), std::make_move_iterator(rings.begin()), std::make_move_iterator(rings.end()));
    }
}

// Closed parts of one BNA polygon: islands and lakes follow the first part, each returning to its own first
// point and then to the first point of the polygon.
std::vector<std::vector<double>> split_rings(const std::vector<double>& xy) {
    std::vector<std::vector<double>> rings;
    std::vector<double> ring;
    for (std::size_t i = 0; i < xy.size(); i += 2) {
        if (ring.empty() && !rings.empty() && xy[i] == xy[0] && xy[i + 1] == xy[1]) continue;
        if (ring.size() >= 6 && xy[i] == ring[0] && xy[i + 1] == ring[1]) {
            rings.push_back(std::move(ring));
            ring.clear();
            continue;
        }
        ring.push_back(xy[i]);
        ring.push_back(xy[i + 1]);
    }
    if (ring.size() >= 6) rings.push_back(std::move(ring));
    return rings;
}

st::core::Result<BoundaryMap> parse_bna(const std::string& text) {
    BoundaryMap m;
    std::unordered_map<std::string, std::size_t> known;
    std::size_t p = text.starts_with("\xEF\xBB\xBF") ? 3 : 0, record = 0;
    auto skip = [&] {
        while (p < text.size() && (text[p] == ',' || static_cast<unsigned char>(text[p]) <= ' ')) ++p;
    };
    auto bad = [&](const char* what) {
        return make_error(ErrorCode::InvalidArgument, "The boundary file is damaged: " + std::string(what) + " in record " + std::to_string(record) + ".");
    };
    auto number = [&](double& v) {
        skip();
        if (p < text.size() && text[p] == '+') ++p;
        const auto r = st::core::from_chars(text.data() + p, text.data() + text.size(), v);
        if (r.ec != std::errc() || !std::isfinite(v)) return false;
        p = static_cast<std::size_t>(r.ptr - text.data());
        return true;
    };
    for (skip(); p < text.size(); skip()) {
        ++record;
        std::vector<std::string> ids;
        while (p < text.size() && text[p] == '"') {
            std::string id;
            for (++p; p < text.size(); ++p) {
                if (text[p] == '"') {
                    if (p + 1 < text.size() && text[p + 1] == '"') ++p;
                    else break;
                }
                id += text[p];
            }
            if (p >= text.size()) return bad("an identifier has no closing quote");
            ++p;
            if (ids.size() < 10) ids.push_back(to_utf8(id));
            skip();
        }
        if (ids.empty()) return bad("no quoted identifier");
        double count = 0.0;
        if (!number(count) || count != std::floor(count) || std::abs(count) < 1.0 || 2.0 * std::abs(count) > static_cast<double>(text.size())) {
            return bad("the number of points is missing or impossible");
        }
        std::vector<double> xy(2 * static_cast<std::size_t>(std::abs(count)));
        for (double& v : xy) {
            if (!number(v)) return bad("a coordinate is missing");
        }
        if (count < 3.0) continue;  // lines, points and ellipses are not regions
        auto rings = split_rings(xy);
        if (!rings.empty()) add_record(m, known, std::move(ids), std::move(rings));
    }
    return m;
}

template <class T>
T little(const std::string& s, std::size_t at) {  // all supported platforms are little-endian
    T v{};
    std::memcpy(&v, s.data() + at, sizeof(T));
    return v;
}
std::uint32_t big32(const std::string& s, std::size_t at) {
    std::uint32_t v = 0;
    for (std::size_t i = 0; i < 4; ++i) v = (v << 8) | static_cast<unsigned char>(s[at + i]);
    return v;
}

// Up to 10 text columns of the table that goes with a shapefile. An identifier must tell the regions apart.
std::vector<std::vector<std::string>> parse_dbf(const std::string& s) {
    if (s.size() < 33) return {};
    const std::size_t rows = little<std::uint32_t>(s, 4), header = little<std::uint16_t>(s, 8), size = little<std::uint16_t>(s, 10);
    if (size < 2 || header > s.size() || rows > (s.size() - header) / size) return {};
    std::vector<std::vector<std::string>> out;
    std::size_t offset = 1, used = 0;
    for (std::size_t f = 32; f + 32 <= header && s[f] != '\r' && used < 10; f += 32) {
        const std::size_t width = static_cast<unsigned char>(s[f + 16]);
        if (offset + width > size) return {};
        if (s[f + 11] == 'C' && width > 0) {
            std::vector<std::string> values(rows);
            std::unordered_map<std::string, int> seen;
            for (std::size_t r = 0; r < rows; ++r) {
                std::string v = s.substr(header + r * size + offset, width);
                v = v.substr(0, v.find('\0'));
                v.erase(v.find_last_not_of(' ') + 1);
                v.erase(0, v.find_first_not_of(' '));
                ++seen[v];
                values[r] = to_utf8(v);
            }
            if (rows == 1 || 2 * seen.size() > rows) {
                out.resize(rows);
                for (std::size_t r = 0; r < rows; ++r) out[r].push_back(std::move(values[r]));
                ++used;
            }
        }
        offset += width;
    }
    return out;
}

st::core::Result<BoundaryMap> parse_shp(const std::string& s, const std::vector<std::vector<std::string>>& names) {
    const auto bad = [] { return make_error(ErrorCode::InvalidArgument, "The shapefile is damaged."); };
    if (s.size() < 100 || big32(s, 0) != 9994) return make_error(ErrorCode::InvalidArgument, "This is not a shapefile.");
    BoundaryMap m;
    std::unordered_map<std::string, std::size_t> known;
    std::size_t record = 0;
    for (std::size_t p = 100; p < s.size(); ++record) {
        if (s.size() - p < 12) return bad();
        const std::size_t length = 2 * static_cast<std::size_t>(big32(s, p + 4)), at = p + 8;
        if (length < 4 || length > s.size() - at) return bad();
        p = at + length;
        const auto type = little<std::int32_t>(s, at);
        if (type == 0) continue;
        if (type != 5 && type != 15 && type != 25) return make_error(ErrorCode::InvalidArgument, "The shapefile holds no polygons.");
        if (length < 44) return bad();
        const std::size_t parts = little<std::uint32_t>(s, at + 36), points = little<std::uint32_t>(s, at + 40);
        if (parts > length / 4 || points > length / 16 || 44 + 4 * parts + 16 * points > length) return bad();
        const std::size_t xy = at + 44 + 4 * parts;
        std::vector<std::vector<double>> rings;
        for (std::size_t k = 0; k < parts; ++k) {
            const std::size_t first = little<std::uint32_t>(s, at + 44 + 4 * k);
            const std::size_t last = k + 1 < parts ? little<std::uint32_t>(s, at + 48 + 4 * k) : points;
            if (first > last || last > points) return bad();
            std::vector<double> ring;
            for (std::size_t i = first; i < last; ++i) {
                const double x = little<double>(s, xy + 16 * i), y = little<double>(s, xy + 16 * i + 8);
                if (!std::isfinite(x) || !std::isfinite(y)) return bad();
                ring.push_back(x);
                ring.push_back(y);
            }
            while (ring.size() >= 4 && ring[0] == ring[ring.size() - 2] && ring[1] == ring.back()) ring.resize(ring.size() - 2);
            if (ring.size() >= 6) rings.push_back(std::move(ring));
        }
        std::vector<std::string> ids = record < names.size() ? names[record] : std::vector<std::string>{std::to_string(record + 1)};
        if (!rings.empty()) add_record(m, known, std::move(ids), std::move(rings));
    }
    return m;
}

}  // namespace

std::string normalized_name(std::string_view name) {
    const auto folds = letter_folds();
    std::vector<std::string> words(1);
    for (std::size_t i = 0; i < name.size();) {
        const std::size_t from = i;
        const std::uint32_t cp = next_letter(name, i);
        auto& w = words.back();
        if (cp < 0x80) {
            const char ch = static_cast<char>(cp);
            if ((ch >= '0' && ch <= '9') || (ch >= 'A' && ch <= 'Z')) w += ch;
            else if (ch >= 'a' && ch <= 'z') w += static_cast<char>(ch - 'a' + 'A');
            else if (ch == '&') words.insert(words.end(), {"AND", ""});
            else if (ch != '\'' && ch != '.' && !w.empty()) words.emplace_back();
            continue;
        }
        if (cp == 0x2019 || cp == 0x02BB || cp == 0x02BC || (cp >= 0x0300 && cp < 0x0370)) continue;  // apostrophes, accents
        if (cp == 0xA0 || (cp >= 0x2000 && cp < 0x2070) || cp == 0x3000) {  // spaces and dashes
            if (!w.empty()) words.emplace_back();
            continue;
        }
        const auto it = std::lower_bound(folds.begin(), folds.end(), cp, [](const LetterFold& f, std::uint32_t v) { return f.letter < v; });
        if (it != folds.end() && it->letter == cp) w += it->base;
        else w += name.substr(from, i - from);
    }
    std::erase(words, std::string());
    if (words.size() > 1 && words.front() == "THE") words.erase(words.begin());
    if (words.size() > 1 && words.back() == "THE") words.pop_back();  // "Bahamas, The"
    std::string out;
    for (const auto& w : words) {
        static constexpr std::array<std::pair<std::string_view, std::string_view>, 4> kShort = {
            {{"SAINT", "ST"}, {"SAINTE", "STE"}, {"FORT", "FT"}, {"MOUNT", "MT"}}};
        const auto it = std::find_if(kShort.begin(), kShort.end(), [&](const auto& s) { return s.first == w; });
        if (!out.empty()) out += ' ';
        out += it != kShort.end() ? it->second : std::string_view(w);
    }
    return out;
}

void BoundaryMap::add_name(std::string_view id, int region) {
    const std::string key = normalized_name(id);
    if (key.empty()) return;
    const auto [it, fresh] = index.try_emplace(key, region);
    if (!fresh && it->second != region) it->second = kAmbiguous;
}

int BoundaryMap::find(std::string_view id) const {
    const std::string key = normalized_name(id);
    auto it = index.find(key);
    // A numeric column cannot hold the leading zero of department 01.
    if (it == index.end() && kind == MapKind::France && key.size() == 1) it = index.find("0" + key);
    return it == index.end() ? kUnknown : it->second;
}

const BoundaryMap& builtin_map(MapKind kind) {
    static const BoundaryMap us = build(MapKind::UsStates, "US states", us_states_data());
    static const BoundaryMap world = build(MapKind::World, "World countries", world_data());
    static const BoundaryMap france = build(MapKind::France, "French departments", france_data());
    return kind == MapKind::World ? world : (kind == MapKind::France ? france : us);
}

st::core::Result<BoundaryMap> read_boundary_file(const std::string& path) {
    namespace fs = std::filesystem;
    // Opening a project must not contact a server chosen by whoever wrote it.
    if (path.size() >= 2 && (path[0] == '/' || path[0] == '\\') && (path[1] == '/' || path[1] == '\\')) {
        return make_error(ErrorCode::InvalidArgument, "Boundary files on network paths are not read. Map the share to a drive or copy the file.");
    }
    const fs::path file(std::u8string(path.begin(), path.end()));
    const std::string ext = ps::to_lower_ascii(utf8_native(file.extension()));
    if (ext == ".sgd") {
        return make_error(ErrorCode::InvalidArgument,
                          "Statgraphics data files (.sgd) are not supported. Choose the .shp or .bna file with the outlines; the identifiers of a shapefile are read from "
                          "the .dbf file of the same name next to it.");
    }
    if (ext != ".bna" && ext != ".shp") return make_error(ErrorCode::InvalidArgument, "A boundary file must end with .bna or .shp.");
    const auto text = read_file(file);
    if (!text) return text.error();
    std::vector<std::vector<std::string>> names;
    if (ext == ".shp") {
        auto table = file;
        if (const auto dbf = read_file(table.replace_extension(".dbf"))) names = parse_dbf(*dbf);
    }
    auto m = ext == ".bna" ? parse_bna(*text) : parse_shp(*text, names);
    if (!m) return m;
    if (m->regions.empty()) return make_error(ErrorCode::InvalidArgument, "The boundary file contains no polygons.");
    m->kind = MapKind::File;
    m->name = utf8_native(file.filename());
    for (std::size_t i = 0; i < m->regions.size(); ++i) {
        auto& r = m->regions[i];
        set_label_point(r);
        for (const auto& id : r.ids) m->add_name(id, static_cast<int>(i));
        for (const auto& ring : r.rings) {
            for (std::size_t k = 0; k < ring.size(); k += 2) {
                if (std::abs(ring[k]) > 360.0 || std::abs(ring[k + 1]) > 90.0) m->geographic = false;
            }
        }
    }
    return m;
}

CityMatch find_city(std::string_view name, MapKind kind, bool largest) {
    if (kind == MapKind::File) return {};
    static const std::unordered_multimap<std::string, const CityData*> index = [] {
        std::unordered_multimap<std::string, const CityData*> m;
        for (const auto& c : city_data()) {
            std::vector<std::string> keys;
            for (const auto& n : split(c.names, '|')) keys.push_back(normalized_name(n));
            std::sort(keys.begin(), keys.end());
            keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
            for (auto& k : keys) m.emplace(std::move(k), &c);
        }
        return m;
    }();

    // The city is followed by its state, country or both: "Paris, TX", "Paris (Texas)", "Paris, Texas, USA".
    std::vector<std::string> parts;
    std::string part;
    for (const char ch : name) {
        if (ch == ',' || ch == ';' || ch == '(' || ch == ')') {
            parts.push_back(normalized_name(part));
            part.clear();
        } else {
            part += ch;
        }
    }
    parts.push_back(normalized_name(part));
    std::erase(parts, std::string());
    if (parts.empty()) return {};
    const auto& us = builtin_map(MapKind::UsStates);
    const auto& world = builtin_map(MapKind::World);

    const auto search = [&](const std::string& city, std::span<const std::string> where) {
        CityMatch match;
        for (auto [it, end] = index.equal_range(city); it != end; ++it) {
            const CityData& c = *it->second;
            const bool american = std::string_view(c.country) == "USA";
            if ((kind == MapKind::UsStates && !american) || (kind == MapKind::France && std::string_view(c.country) != "FRA")) continue;
            const bool fits = std::all_of(where.begin(), where.end(), [&](const std::string& w) {
                if (w == normalized_name(c.admin)) return true;
                if (american) {
                    if (const int s = us.find(w); s >= 0 && us.regions[static_cast<std::size_t>(s)].ids[0] == c.admin) return true;
                }
                const int country = world.find(w);
                return country >= 0 && world.regions[static_cast<std::size_t>(country)].ids[0] == c.country;
            });
            if (!fits) continue;
            if (match.city) match.ambiguous = true;
            if (!match.city || c.population > match.city->population) match.city = &c;
            if (where.empty() && c.unique < (kind == MapKind::World ? 2 : 1)) match.ambiguous = true;
        }
        if (match.ambiguous && !largest) match.city = nullptr;
        return match;
    };
    CityMatch match = search(parts[0], std::span(parts).subspan(1));
    if (!match.city && !match.ambiguous && parts.size() == 1) {  // "Portland OR"
        const auto blank = parts[0].rfind(' ');
        if (blank != std::string::npos && parts[0].size() - blank == 3 && us.find(parts[0].substr(blank + 1)) >= 0) {
            const std::vector<std::string> state = {parts[0].substr(blank + 1)};
            match = search(parts[0].substr(0, blank), state);
        }
    }
    return match;
}

// ---- Projections --------------------------------------------------------------------------------------------
st::core::Result<Projection> Projection::make(Type type, const Parameters& p) {
    Projection r;
    r.type_ = type;
    if (!r.conic()) return r;
    auto bad = [](const char* msg) { return make_error(ErrorCode::InvalidArgument, msg); };
    if (!(std::abs(p.ref_lat) < 90.0 && std::abs(p.parallel1) < 90.0 && std::abs(p.parallel2) < 90.0)) {
        return bad("The reference and standard latitudes must lie between -90 and 90 degrees.");
    }
    const double f1 = p.parallel1 * kDegree, f2 = p.parallel2 * kDegree, f0 = p.ref_lat * kDegree;
    const auto cot = [](double f) { return 1.0 / std::tan(0.25 * ps::kPi + 0.5 * f); };
    r.ref_lon_ = p.ref_lon;
    if (type == Type::Albers) {
        r.n_ = 0.5 * (std::sin(f1) + std::sin(f2));
        r.c_ = std::cos(f1) * std::cos(f1) + 2.0 * r.n_ * std::sin(f1);
        const double inside = r.c_ - 2.0 * r.n_ * std::sin(f0);
        r.rho0_ = std::sqrt(std::max(0.0, inside)) / r.n_;
    } else {
        r.n_ = std::abs(f1 - f2) < 1e-9 ? std::sin(f1)  // the limit of the formula for equal parallels
                                        : std::log(std::cos(f1) / std::cos(f2)) / std::log(cot(f1) / cot(f2));
        r.c_ = std::cos(f1) / (std::pow(cot(f1), r.n_) * r.n_);
        r.rho0_ = r.c_ * std::pow(cot(f0), r.n_);
    }
    if (!(std::abs(r.n_) > 1e-6) || !std::isfinite(r.rho0_)) return bad("The two standard latitudes must not be symmetric about the equator.");
    return r;
}

std::pair<double, double> Projection::operator()(double lon, double lat) const {
    switch (type_) {
        case Type::None:
        case Type::Equirectangular:
            return {lon, lat};
        case Type::Mercator: {
            const double f = std::clamp(lat, -85.0, 85.0) * kDegree;  // the poles lie at infinity
            return {lon, std::log(std::tan(0.25 * ps::kPi + 0.5 * f)) / kDegree};
        }
        case Type::Gall:
            // Stereographic projection onto a cylinder that cuts the globe at 45 degrees, scaled to x = longitude.
            // (The printed formula y = ln tan(latitude / 2) is undefined from the equator southwards.) This is the
            // "gall" projection of PROJ, x = longitude / sqrt 2, y = (1 + sqrt 2 / 2) tan(latitude / 2), times sqrt 2.
            return {lon, (1.0 + std::sqrt(2.0)) * std::tan(0.5 * lat * kDegree) / kDegree};
        case Type::Albers: {
            const double rho = std::sqrt(std::max(0.0, c_ - 2.0 * n_ * std::sin(lat * kDegree))) / n_;
            const double t = n_ * (lon - ref_lon_) * kDegree;
            return {rho * std::sin(t) / kDegree, (rho0_ - rho * std::cos(t)) / kDegree};
        }
        case Type::Lambert: {
            const double f = (n_ > 0.0 ? std::max(lat, -60.0) : std::min(lat, 60.0)) * kDegree;  // the far pole lies at infinity
            const double rho = c_ * std::pow(1.0 / std::tan(0.25 * ps::kPi + 0.5 * f), n_);
            const double t = n_ * (lon - ref_lon_) * kDegree;
            return {rho * std::sin(t) / kDegree, (rho0_ - rho * std::cos(t)) / kDegree};
        }
    }
    return {lon, lat};
}

// ---- View ---------------------------------------------------------------------------------------------------
std::vector<st::engine::OptionSpec> map_options() {
    using st::engine::OptionKind;
    std::vector<std::string> labels = {"none"};
    for (int i = 1; i <= 10; ++i) labels.push_back("identifier " + std::to_string(i));
    return {
        {"map", "Map", OptionKind::Enum, "auto", 0, 0, false, {"auto", "US states", "World", "France"},
         "Built-in outlines; auto takes the map that recognises most of the names"},
        {"boundary_file", "Boundary File", OptionKind::String, "", 0, 0, false, {},
         "Atlas boundary file (.bna) or shapefile (.shp) to use instead of a built-in map"},
        {"projection", "Projection", OptionKind::Enum, "auto", 0, 0, false,
         {"auto", "equirectangular", "mercator", "gall stereographic", "albers conic", "lambert conformal conic"},
         "auto: Albers conic for the US, France and boundary files, equirectangular for the world"},
        {"reference_longitude", "Reference Longitude", OptionKind::Double, nullptr, -360.0, 360.0, true, {}, "Conic projections; centre of the map when empty"},
        {"reference_latitude", "Reference Latitude", OptionKind::Double, nullptr, -89.0, 89.0, true, {}, "Conic projections; centre of the map when empty"},
        {"standard_latitude1", "Standard Latitude 1", OptionKind::Double, nullptr, -89.0, 89.0, true, {}, "Conic projections; southern end of the map when empty"},
        {"standard_latitude2", "Standard Latitude 2", OptionKind::Double, nullptr, -89.0, 89.0, true, {}, "Conic projections; northern end of the map when empty"},
        {"region_labels", "Region Labels", OptionKind::Enum, "none", 0, 0, false, labels, "Identifier written on each region"},
        {"label_missing_regions", "Label Missing Regions", OptionKind::Bool, false, 0, 0, false, {}, "Also label regions without data"},
        {"map_width", "Map Width (%)", OptionKind::Double, 100.0, 10.0, 100.0, true, {}, "Relative to the plotting area"},
        {"map_height", "Map Height (%)", OptionKind::Double, 100.0, 10.0, 100.0, true, {}, "Relative to the plotting area"}
    };
}

std::pair<double, double> MapView::Inset::operator()(double lon, double lat) const {
    const auto [px, py] = projection(lon, lat);
    return {x + scale * (px - from_x), y + scale * (py - from_y)};
}

int MapView::region_inset(const Region& r) const {
    if (insets_.empty()) return -1;
    return r.ids[0] == "AK" ? 0 : (r.ids[0] == "HI" ? 1 : -1);
}

std::pair<double, double> MapView::project(double lon, double lat, int inset) const {
    return inset >= 0 ? insets_[static_cast<std::size_t>(inset)](lon, lat) : projection_(lon, lat);
}

std::pair<double, double> MapView::place(double lon, double lat) const {
    int inset = -1;
    if (!insets_.empty()) {
        if (lon > 170.0) lon -= 360.0;  // western Aleutian Islands
        if (lat > 50.0 && lon < -129.0) inset = 0;
        else if (lat > 15.0 && lat < 30.0 && lon < -150.0) inset = 1;
    }
    return project(lon, lat, inset);
}

std::vector<double> MapView::project_ring(const std::vector<double>& ring, int inset) const {
    std::vector<double> out;
    const std::size_t n = ring.size();
    constexpr std::size_t kMostPoints = 200000;  // a ring of many long edges is only drawn as it is
    for (std::size_t i = 0; i < n; i += 2) {
        const double x0 = ring[i], y0 = ring[i + 1], x1 = ring[(i + 2) % n], y1 = ring[(i + 3) % n];
        // Long straight borders such as the 49th parallel are curves in a conic projection.
        const int steps = projection_.conic() && out.size() < 2 * kMostPoints ? static_cast<int>(std::clamp(std::ceil(std::max(std::abs(x1 - x0), std::abs(y1 - y0))), 1.0, 360.0)) : 1;
        for (int k = 0; k < steps; ++k) {
            const double t = static_cast<double>(k) / steps;
            const auto [x, y] = project(x0 + t * (x1 - x0), y0 + t * (y1 - y0), inset);
            out.push_back(x);
            out.push_back(y);
        }
    }
    return out;
}

st::core::Result<MapView> MapView::make(const BoundaryMap& map, const st::engine::ProcedureRequest& req) {
    using Type = Projection::Type;
    MapView v;
    v.map_ = &map;
    const std::string label = ps::to_lower_ascii(req.option_str("region_labels", "none"));
    if (label.starts_with("identifier ")) std::from_chars(label.data() + 11, label.data() + label.size(), v.label_id_);
    v.label_missing_ = req.option_bool("label_missing_regions", false);
    v.width_ = req.option_double("map_width", 100.0);
    v.height_ = req.option_double("map_height", 100.0);
    if (!(v.width_ > 0.0 && v.height_ > 0.0)) return make_error(ErrorCode::InvalidArgument, "Map width and height must be positive.");

    const std::string name = ps::to_lower_ascii(req.option_str("projection", "auto"));
    Type type = Type::Equirectangular;
    if (name == "auto") type = map.kind == MapKind::World ? Type::Equirectangular : Type::Albers;
    else if (name == "mercator") type = Type::Mercator;
    else if (name == "gall stereographic") type = Type::Gall;
    else if (name == "albers conic") type = Type::Albers;
    else if (name == "lambert conformal conic") type = Type::Lambert;
    if (!map.geographic) {
        if (name != "auto") return make_error(ErrorCode::InvalidArgument, "This boundary file does not hold longitudes and latitudes; it can only be drawn as it is (projection auto).");
        type = Type::None;
    }

    struct Box {
        double x0{1e300}, y0{1e300}, x1{-1e300}, y1{-1e300};
        void add(double x, double y) {
            x0 = std::min(x0, x);
            y0 = std::min(y0, y);
            x1 = std::max(x1, x);
            y1 = std::max(y1, y);
        }
    };
    const bool us = map.kind == MapKind::UsStates;
    const auto each_point = [&](auto&& wanted, auto&& fn) {
        for (const auto& r : map.regions) {
            if (!wanted(r)) continue;
            for (const auto& ring : r.rings) for (std::size_t i = 0; i < ring.size(); i += 2) fn(ring[i], ring[i + 1]);
        }
    };
    const auto mainland = [us](const Region& r) { return !us || (r.ids[0] != "AK" && r.ids[0] != "HI"); };
    Projection::Parameters par;
    if (us) {
        par = {-98.1888, 36.0858, 22.8018, 49.3697};  // shown in the reference documentation for the U.S. map
    } else {
        Box b;
        each_point(mainland, [&](double x, double y) { b.add(x, y); });
        par = {0.5 * (b.x0 + b.x1), 0.5 * (b.y0 + b.y1), std::clamp(b.y0, -89.0, 89.0), std::clamp(b.y1, -89.0, 89.0)};
    }
    par.ref_lon = req.option_double("reference_longitude", par.ref_lon);
    par.ref_lat = req.option_double("reference_latitude", par.ref_lat);
    par.parallel1 = req.option_double("standard_latitude1", par.parallel1);
    par.parallel2 = req.option_double("standard_latitude2", par.parallel2);
    auto projection = Projection::make(type, par);
    if (!projection && type == Type::Albers && name == "auto") projection = Projection::make(Type::Equirectangular, par);  // map around the equator
    if (!projection) return projection.error();
    v.projection_ = *projection;

    if (us) {
        Box all;
        each_point(mainland, [&](double x, double y) {
            const auto [px, py] = v.projection_(x, y);
            all.add(px, py);
        });
        const double w = all.x1 - all.x0, h = all.y1 - all.y0;
        // Alaska with the parallels of the Alaska Albers projection (EPSG:3338), Hawaii between 18 and 23 degrees.
        const std::array<std::pair<const char*, Projection::Parameters>, 2> parts = {
            {{"AK", {-154.0, 63.0, 55.0, 65.0}}, {"HI", {-157.5, 20.5, 19.0, 22.0}}}};
        // Left, right and top edge as fractions of the other states' extent, measured from their lower left corner.
        constexpr double kPlace[2][3] = {{-0.02, 0.21, 0.24}, {0.24, 0.36, 0.10}};
        for (std::size_t k = 0; k < 2; ++k) {
            const auto own = Projection::make(type, parts[k].second);
            if (!own) return own.error();
            Box b;
            each_point([&](const Region& r) { return r.ids[0] == parts[k].first; }, [&](double x, double y) {
                const auto [px, py] = (*own)(x, y);
                b.add(px, py);
            });
            Inset in;
            in.projection = *own;
            in.scale = (kPlace[k][1] - kPlace[k][0]) * w / (b.x1 - b.x0);
            in.from_x = b.x0;
            in.from_y = b.y1;
            in.x = all.x0 + kPlace[k][0] * w;
            in.y = all.y0 + kPlace[k][2] * h;
            v.insets_.push_back(in);
        }
    }
    return v;
}

std::string MapView::tooltip(std::size_t i, const std::vector<std::string>& tips) const {
    const auto& ids = map_->regions[i].ids;
    const std::string& title = ids.size() > 1 && !ids[1].empty() ? ids[1] : ids[0];
    return i < tips.size() && !tips[i].empty() ? title + ": " + tips[i] : title;
}

std::string MapView::label(std::size_t i, const std::vector<bool>& known) const {
    const auto& ids = map_->regions[i].ids;
    const bool wanted = label_id_ > 0 && static_cast<std::size_t>(label_id_) <= ids.size() && (label_missing_ || (i < known.size() && known[i]));
    return wanted ? ids[static_cast<std::size_t>(label_id_ - 1)] : std::string();
}

void MapView::fill_frame(st::engine::PlotFrame& frame, const std::vector<std::string>& fills, const std::vector<std::string>& tips,
                         const std::vector<bool>& known) const {
    frame.fills = fills;
    for (std::size_t i = 0; i < map_->regions.size(); ++i) {
        frame.names.push_back(tooltip(i, tips));
        if (label_id_ > 0) frame.labels.push_back(label(i, known));
    }
}

void MapView::draw(st::engine::PlotSpec& plot, const std::vector<std::string>& fills, const std::vector<std::string>& tips,
                   const std::vector<bool>& known) const {
    plot.kind = st::engine::PlotKind::GeoMap;
    plot.show_axes = false;
    double x0 = 1e300, y0 = 1e300, x1 = -1e300, y1 = -1e300;
    for (std::size_t i = 0; i < map_->regions.size(); ++i) {
        const auto& r = map_->regions[i];
        st::engine::PlotShape s;
        const int inset = region_inset(r);
        for (const auto& ring : r.rings) s.rings.push_back(project_ring(ring, inset));
        for (const auto& ring : s.rings) {
            for (std::size_t k = 0; k < ring.size(); k += 2) {
                x0 = std::min(x0, ring[k]);
                x1 = std::max(x1, ring[k]);
                y0 = std::min(y0, ring[k + 1]);
                y1 = std::max(y1, ring[k + 1]);
            }
        }
        s.name = tooltip(i, tips);
        s.fill = i < fills.size() ? fills[i] : "";
        // In a sequence a region may be filled later on; its outline must not change with that.
        s.line_color = s.fill.empty() && (plot.frames.empty() || fills.empty()) ? "#94A3B8" : "#64748B";
        s.line_width = 0.7;
        std::tie(s.label_x, s.label_y) = project(r.label_x, r.label_y, inset);
        s.label = label(i, known);
        plot.shapes.push_back(std::move(s));
    }
    // Points outside the outlines, e.g. islands that the map leaves out, stay visible.
    const auto include = [&](const std::vector<st::engine::PlotSeries>& series) {
        for (const auto& s : series) {
            for (std::size_t k = 0; k < std::min(s.x.size(), s.y.size()); ++k) {
                x0 = std::min(x0, s.x[k]);
                x1 = std::max(x1, s.x[k]);
                y0 = std::min(y0, s.y[k]);
                y1 = std::max(y1, s.y[k]);
            }
        }
    };
    include(plot.series);
    for (const auto& f : plot.frames) include(f.series);  // the view stays the same during playback
    const double fx = 100.0 / width_, fy = 100.0 / height_;
    const double cx = 0.5 * (x0 + x1), cy = 0.5 * (y0 + y1), hx = 0.51 * (x1 - x0) * fx, hy = 0.51 * (y1 - y0) * fy;
    plot.has_x_bounds = plot.has_y_bounds = true;
    plot.x_min = cx - hx;
    plot.x_max = cx + hx;
    plot.y_min = cy - hy;
    plot.y_max = cy + hy;
    plot.aspect = fx / fy;
}

}  // namespace st::proc::maps
