#include "st/gw_bridge/gw_bridge.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace st::gw_bridge {

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using st::core::ErrorCode;
using st::core::make_error;
using st::core::Result;
using st::model::Column;
using st::model::ColumnRole;
using st::model::ColumnType;
using st::model::Datasheet;
using st::model::TransformTable;
using st::model::WeightSet;

constexpr std::size_t kGwcolAlign = 8;
constexpr std::size_t kGwcolPrefixMin = 16;  // 8-byte magic + 8-byte uint64 LE header length
constexpr int kDatasetSchemaVersion = 1;
constexpr int kTransformSchemaVersion = 1;
constexpr std::int64_t kDefaultSeedNext = 69071;
constexpr std::string_view kMagicBase{"GWCOL\x00", 6};
constexpr std::string_view kAppName = "stat-studio";

// ---- UTF-8 path helpers -------------------------------------------------------------

[[nodiscard]] std::string path_to_utf8(const fs::path& p) {
    const std::u8string u8 = p.generic_u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

[[nodiscard]] fs::path path_from_utf8(std::string_view s) {
    std::u8string u8;
    u8.reserve(s.size());
    for (char ch : s) {
        u8.push_back(static_cast<char8_t>(static_cast<unsigned char>(ch)));
    }
    return fs::path(u8);
}

[[nodiscard]] std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

[[nodiscard]] bool is_valid_uuid_chars(std::string_view s) noexcept {
    if (s.size() != 36) return false;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (i == 8 || i == 13 || i == 18 || i == 23) {
            if (c != '-') return false;
        } else {
            const bool is_hex = (c >= '0' && c <= '9') ||
                                (c >= 'a' && c <= 'f') ||
                                (c >= 'A' && c <= 'F');
            if (!is_hex) return false;
        }
    }
    return true;
}

// ---- deterministic UUID v4 generator (lower-case 8-4-4-4-12) ------------------------

[[nodiscard]] std::uint64_t fnv1a_64(std::string_view data, std::uint64_t seed) noexcept {
    std::uint64_t h = seed;
    for (char c : data) {
        h ^= static_cast<std::uint64_t>(static_cast<unsigned char>(c));
        h *= 1099511628211ULL;
    }
    return h;
}

[[nodiscard]] std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

[[nodiscard]] std::string make_deterministic_uuid_v4(std::string_view tag) {
    const std::uint64_t h0 = fnv1a_64(tag, 14695981039346656037ULL);
    const std::uint64_t h1 = splitmix64(h0);
    const std::uint64_t h2 = splitmix64(h1 ^ 0x517cc1b727220a95ULL);

    std::array<std::uint8_t, 16> bytes{};
    for (std::size_t i = 0; i < 8; ++i) {
        bytes[i] = static_cast<std::uint8_t>((h1 >> (i * 8U)) & 0xFFU);
        bytes[i + 8] = static_cast<std::uint8_t>((h2 >> (i * 8U)) & 0xFFU);
    }
    // RFC 4122 version 4 and variant 10xx.
    bytes[6] = static_cast<std::uint8_t>((bytes[6] & 0x0FU) | 0x40U);
    bytes[8] = static_cast<std::uint8_t>((bytes[8] & 0x3FU) | 0x80U);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(36);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) out.push_back('-');
        out.push_back(kHex[(bytes[i] >> 4U) & 0x0FU]);
        out.push_back(kHex[bytes[i] & 0x0FU]);
    }
    return out;
}

[[nodiscard]] st::model::ObjectId uuid_to_object_id(std::string_view uuid) noexcept {
    const std::uint64_t h = splitmix64(fnv1a_64(uuid, 14695981039346656037ULL));
    return h == st::model::kNullObjectId ? 1ULL : h;
}

// ---- explicit little-endian serialization (no UB) -----------------------------------

void append_u64_le(std::vector<std::byte>& out, std::uint64_t v) {
    for (unsigned i = 0; i < 8; ++i) {
        out.push_back(static_cast<std::byte>((v >> (i * 8U)) & 0xFFU));
    }
}

[[nodiscard]] std::uint64_t read_u64_le(const std::byte* p) noexcept {
    std::uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) {
        v |= static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(p[i])) << (i * 8U);
    }
    return v;
}

void write_f64_le(std::byte* p, double d) noexcept {
    const std::uint64_t bits = std::bit_cast<std::uint64_t>(d);
    for (unsigned i = 0; i < 8; ++i) {
        p[i] = static_cast<std::byte>((bits >> (i * 8U)) & 0xFFU);
    }
}

[[nodiscard]] double read_f64_le(const std::byte* p) noexcept {
    const std::uint64_t bits = read_u64_le(p);
    return std::bit_cast<double>(bits);
}

[[nodiscard]] std::optional<std::uint64_t> checked_mul(std::uint64_t a, std::uint64_t b) noexcept {
    if (a != 0 && b > (std::numeric_limits<std::uint64_t>::max)() / a) {
        return std::nullopt;
    }
    return a * b;
}

// ---- file I/O helpers ---------------------------------------------------------------

[[nodiscard]] Result<std::vector<std::byte>> read_all_bytes(const fs::path& path) {
    std::error_code ec;
    if (!fs::exists(path, ec) || ec) {
        return make_error(ErrorCode::FileNotFound, "File not found: " + path_to_utf8(path));
    }
    if (!fs::is_regular_file(path, ec) || ec) {
        return make_error(ErrorCode::IoError, "Not a regular file: " + path_to_utf8(path));
    }
    const std::uintmax_t raw_size = fs::file_size(path, ec);
    if (ec) {
        return make_error(ErrorCode::IoError, "Cannot determine file size: " + path_to_utf8(path),
                          ec.message());
    }
    if (raw_size > static_cast<std::uintmax_t>((std::numeric_limits<std::size_t>::max)())) {
        return make_error(ErrorCode::OutOfMemory, "File too large to read: " + path_to_utf8(path));
    }

    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return make_error(ErrorCode::IoError, "Cannot open file for reading: " + path_to_utf8(path));
    }

    const auto n = static_cast<std::size_t>(raw_size);
    std::vector<std::byte> buf(n);
    if (n > 0) {
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n));
        if (!in || static_cast<std::size_t>(in.gcount()) != n) {
            return make_error(ErrorCode::IoError, "Short read from file: " + path_to_utf8(path));
        }
    }
    return buf;
}

[[nodiscard]] Result<void> write_bytes_atomic(const fs::path& path,
                                              std::span<const std::byte> bytes) {
    std::error_code ec;
    const fs::path parent = path.parent_path();
    if (!parent.empty()) {
        fs::create_directories(parent, ec);
        if (ec) {
            return make_error(ErrorCode::IoError,
                              "Cannot create directory: " + path_to_utf8(parent), ec.message());
        }
    }

    fs::path tmp = path;
    tmp += ".tmp";

    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            return make_error(ErrorCode::IoError,
                              "Cannot create temporary file: " + path_to_utf8(tmp));
        }
        if (!bytes.empty()) {
            out.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
        }
        out.flush();
        if (!out) {
            out.close();
            fs::remove(tmp, ec);
            return make_error(ErrorCode::IoError,
                              "Failed writing temporary file: " + path_to_utf8(tmp));
        }
        out.close();
        if (!out) {
            fs::remove(tmp, ec);
            return make_error(ErrorCode::IoError,
                              "Failed closing temporary file: " + path_to_utf8(tmp));
        }
    }

    fs::rename(tmp, path, ec);
    if (ec) {
        std::error_code rm_ec;
        fs::remove(tmp, rm_ec);
        return make_error(ErrorCode::IoError,
                          "Failed renaming temporary file into place: " + path_to_utf8(path),
                          ec.message());
    }
    return {};
}

// json::dump throws on text that is not UTF-8.
[[nodiscard]] Result<std::string> dump_json(const json& j, int indent = -1) {
    try {
        return j.dump(indent);
    } catch (const json::exception& e) {
        return make_error(ErrorCode::InvalidArgument,
                          "A name in the datasheet is not valid UTF-8 text", e.what());
    }
}

[[nodiscard]] Result<void> write_json_atomic(const fs::path& path, const json& j) {
    auto dumped = dump_json(j, 2);
    if (!dumped) return dumped.error();
    const std::string text = *dumped + "\n";
    return write_bytes_atomic(path, std::as_bytes(std::span<const char>(text.data(), text.size())));
}

[[nodiscard]] Result<json> read_json_file(const fs::path& path) {
    auto bytes = read_all_bytes(path);
    if (!bytes) return bytes.error();
    const auto* begin = reinterpret_cast<const char*>(bytes->data());
    const auto* end = begin + bytes->size();
    json j = json::parse(begin, end, /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (j.is_discarded()) {
        return make_error(ErrorCode::ParseError, "Invalid JSON in file: " + path_to_utf8(path));
    }
    return j;
}

[[nodiscard]] Result<fs::path> resolve_safe_relative(const fs::path& root,
                                                     std::string_view rel_utf8) {
    if (rel_utf8.empty()) {
        return make_error(ErrorCode::ParseError, "Empty relative path in project metadata");
    }
    const fs::path rel = path_from_utf8(rel_utf8);
    if (rel.empty() || rel.is_absolute() || rel.has_root_name() || rel.has_root_directory()) {
        return make_error(ErrorCode::ParseError,
                          "Unsafe absolute path in project metadata: " + std::string(rel_utf8));
    }
    for (const auto& part : rel) {
        if (part == "..") {
            return make_error(ErrorCode::ParseError,
                              "Unsafe parent traversal in project metadata: " + std::string(rel_utf8));
        }
    }
    return root / rel;
}

// ---- JSON scalar helpers ------------------------------------------------------------

[[nodiscard]] json encode_number(double v) {
    return std::isfinite(v) ? json(v) : json(nullptr);
}

[[nodiscard]] Result<double> decode_number(const json& j, std::string_view ctx) {
    if (j.is_null()) return std::numeric_limits<double>::quiet_NaN();
    if (!j.is_number()) {
        return make_error(ErrorCode::ParseError,
                          "Expected finite number or null for " + std::string(ctx));
    }
    return j.get<double>();
}

// Integer that does not wrap: values beyond the int64 range saturate.
[[nodiscard]] std::int64_t to_int64(const json& j) {
    if (j.is_number_unsigned()) {
        constexpr auto top = static_cast<std::uint64_t>((std::numeric_limits<std::int64_t>::max)());
        return static_cast<std::int64_t>((std::min)(j.get<std::uint64_t>(), top));
    }
    return j.get<std::int64_t>();
}

[[nodiscard]] std::optional<ColumnRole> role_from_name(std::string_view name) noexcept {
    const std::string low = to_lower_ascii(name);
    if (low == "x") return ColumnRole::X;
    if (low == "y") return ColumnRole::Y;
    if (low == "z") return ColumnRole::Z;
    if (low == "variable") return ColumnRole::Variable;
    if (low == "weight") return ColumnRole::Weight;
    if (low == "secondary") return ColumnRole::Secondary;
    if (low == "other") return ColumnRole::Other;
    return std::nullopt;
}

[[nodiscard]] std::string_view role_to_gwproj_name(ColumnRole role) noexcept {
    switch (role) {
        case ColumnRole::X:         return "x";
        case ColumnRole::Y:         return "y";
        case ColumnRole::Z:         return "z";
        case ColumnRole::Variable:  return "variable";
        case ColumnRole::Weight:    return "weight";
        case ColumnRole::Secondary: return "secondary";
        case ColumnRole::Other:
        case ColumnRole::Time:
        case ColumnRole::Group:     return "other";
    }
    return "other";
}

[[nodiscard]] std::string_view transform_kind_to_name(TransformTable::Kind k) noexcept {
    switch (k) {
        case TransformTable::Kind::NormalScore: return "normal_score";
        case TransformTable::Kind::Log:         return "log";
        case TransformTable::Kind::BoxCox:      return "box_cox";
    }
    return "normal_score";
}

[[nodiscard]] std::optional<TransformTable::Kind> transform_kind_from_name(
    std::string_view name) noexcept {
    const std::string low = to_lower_ascii(name);
    if (low == "normal_score") return TransformTable::Kind::NormalScore;
    if (low == "log") return TransformTable::Kind::Log;
    if (low == "box_cox") return TransformTable::Kind::BoxCox;
    return std::nullopt;
}

// ---- project.json header helper -----------------------------------------------------

struct ParsedHeader {
    std::string name;
    int version{0};
    std::string app;
    std::vector<std::string> objects;
};

[[nodiscard]] Result<ParsedHeader> load_project_header(const fs::path& gwproj_dir) {
    const fs::path proj_path = gwproj_dir / "project.json";
    auto jres = read_json_file(proj_path);
    if (!jres) return jres.error();
    const json& j = *jres;
    if (!j.is_object()) {
        return make_error(ErrorCode::ParseError, "project.json root is not a JSON object");
    }

    const auto fmt_it = j.find("format");
    if (fmt_it == j.end() || !fmt_it->is_string() ||
        fmt_it->get<std::string>() != kGwprojFormat) {
        return make_error(ErrorCode::UnsupportedFormat,
                          "project.json is not a gwproj file (missing or invalid 'format')",
                          "gw.persist.not_a_project");
    }

    const auto ver_it = j.find("version");
    if (ver_it == j.end() || !ver_it->is_number_integer()) {
        return make_error(ErrorCode::ParseError,
                          "project.json missing integer 'version' field");
    }
    const std::int64_t ver = to_int64(*ver_it);
    if (ver < 1) {
        return make_error(ErrorCode::ParseError,
                          "project.json format version must be >= 1");
    }
    if (ver > kGwprojFormatVersion) {
        return make_error(ErrorCode::UnsupportedFormat,
                          "project.json format version " + std::to_string(ver) +
                              " is newer than supported (" +
                              std::to_string(kGwprojFormatVersion) + ")",
                          "gw.persist.newer_format");
    }

    ParsedHeader h;
    h.version = static_cast<int>(ver);  // 1 <= ver <= kGwprojFormatVersion
    if (auto it = j.find("name"); it != j.end() && it->is_string()) {
        h.name = it->get<std::string>();
    }
    if (auto it = j.find("app"); it != j.end() && it->is_string()) {
        h.app = it->get<std::string>();
    }
    if (auto it = j.find("objects"); it != j.end()) {
        if (!it->is_array()) {
            return make_error(ErrorCode::ParseError, "project.json 'objects' is not an array");
        }
        h.objects.reserve(it->size());
        for (const auto& entry : *it) {
            if (!entry.is_string()) {
                return make_error(ErrorCode::ParseError,
                                  "project.json 'objects' entry is not a string");
            }
            const std::string id = entry.get<std::string>();
            if (!is_valid_uuid_chars(id)) {
                return make_error(ErrorCode::ParseError,
                                  "Malformed object UUID in project.json: " + id);
            }
            h.objects.push_back(id);
        }
    }
    return h;
}

// ---- TransformTable encode/decode ---------------------------------------------------

[[nodiscard]] json encode_transform_payload(const TransformTable& t) {
    json tbl = json::array();
    for (const auto& [z, y] : t.table) {
        tbl.push_back(json::array({encode_number(z), encode_number(y)}));
    }
    json p{
        {"kind", std::string(transform_kind_to_name(t.kind))},
        {"source_variable", t.source_variable},
        {"weight_set", t.weight_set ? json(*t.weight_set) : json(nullptr)},
        {"table", std::move(tbl)},
        {"lower", json{{"option", t.lower.option}, {"param", encode_number(t.lower.param)}}},
        {"upper", json{{"option", t.upper.option}, {"param", encode_number(t.upper.param)}}},
        {"zmin", encode_number(t.zmin)},
        {"zmax", encode_number(t.zmax)}
    };
    if (t.kind == TransformTable::Kind::BoxCox) {
        p["lambda"] = encode_number(t.lambda);
    }
    return p;
}

[[nodiscard]] Result<TransformTable> decode_transform_payload(const json& p) {
    if (!p.is_object()) {
        return make_error(ErrorCode::ParseError, "transform_table payload is not an object");
    }
    TransformTable t;
    if (auto it = p.find("kind"); it != p.end() && it->is_string()) {
        const std::string kname = it->get<std::string>();
        auto kind = transform_kind_from_name(kname);
        if (!kind) {
            return make_error(ErrorCode::ParseError,
                              "Unknown transform_table kind: " + kname);
        }
        t.kind = *kind;
    }
    if (auto it = p.find("source_variable"); it != p.end() && it->is_string()) {
        t.source_variable = it->get<std::string>();
    }
    if (auto it = p.find("weight_set"); it != p.end() && !it->is_null()) {
        if (!it->is_string()) {
            return make_error(ErrorCode::ParseError,
                              "transform_table 'weight_set' must be string or null");
        }
        t.weight_set = it->get<std::string>();
    }
    if (auto it = p.find("table"); it != p.end() && !it->is_null()) {
        if (!it->is_array()) {
            return make_error(ErrorCode::ParseError, "transform_table 'table' is not an array");
        }
        t.table.reserve(it->size());
        for (const auto& pair : *it) {
            if (!pair.is_array() || pair.size() != 2) {
                return make_error(ErrorCode::ParseError,
                                  "transform_table entry must be a 2-element array");
            }
            auto z = decode_number(pair[0], "transform table z");
            if (!z) return z.error();
            auto y = decode_number(pair[1], "transform table y");
            if (!y) return y.error();
            t.table.emplace_back(*z, *y);
        }
    }
    auto read_tail = [&](const char* key, TransformTable::Tail& tail) -> Result<void> {
        auto it = p.find(key);
        if (it == p.end() || it->is_null()) return {};
        if (!it->is_object()) {
            return make_error(ErrorCode::ParseError,
                              std::string("transform_table '") + key + "' is not an object");
        }
        if (auto opt_it = it->find("option"); opt_it != it->end() && !opt_it->is_null()) {
            if (!opt_it->is_number_integer()) {
                return make_error(ErrorCode::ParseError,
                                  std::string("transform_table '") + key + ".option' is not an integer");
            }
            const std::int64_t option = to_int64(*opt_it);
            if (option < (std::numeric_limits<int>::min)() || option > (std::numeric_limits<int>::max)()) {
                return make_error(ErrorCode::ParseError,
                                  std::string("transform_table '") + key + ".option' is out of range");
            }
            tail.option = static_cast<int>(option);
        }
        if (auto prm_it = it->find("param"); prm_it != it->end()) {
            auto prm = decode_number(*prm_it, std::string(key) + ".param");
            if (!prm) return prm.error();
            tail.param = *prm;
        }
        return {};
    };
    if (auto r = read_tail("lower", t.lower); !r) return r.error();
    if (auto r = read_tail("upper", t.upper); !r) return r.error();

    if (auto it = p.find("zmin"); it != p.end()) {
        auto v = decode_number(*it, "transform_table.zmin");
        if (!v) return v.error();
        t.zmin = *v;
    }
    if (auto it = p.find("zmax"); it != p.end()) {
        auto v = decode_number(*it, "transform_table.zmax");
        if (!v) return v.error();
        t.zmax = *v;
    }
    if (auto it = p.find("lambda"); it != p.end()) {
        auto v = decode_number(*it, "transform_table.lambda");
        if (!v) return v.error();
        t.lambda = *v;
    }
    return t;
}

// ---- Dataset metadata decoding ------------------------------------------------------

[[nodiscard]] Result<void> apply_dataset_roles(const json& roles_json, Datasheet& sheet) {
    if (!roles_json.is_object()) {
        return make_error(ErrorCode::ParseError, "dataset 'roles' is not an object");
    }
    for (auto it = roles_json.begin(); it != roles_json.end(); ++it) {
        const auto role_opt = role_from_name(it.key());
        if (!role_opt) {
            continue;  // Ignore unknown future role names gracefully.
        }
        const ColumnRole role = *role_opt;
        const json& val = it.value();

        auto assign_index = [&](std::size_t idx) -> Result<void> {
            if (idx >= sheet.columns.size()) {
                return make_error(ErrorCode::ParseError,
                                  "dataset role index " + std::to_string(idx) +
                                      " out of range for column count " +
                                      std::to_string(sheet.columns.size()));
            }
            sheet.columns[idx].role = role;
            return {};
        };

        auto assign_name = [&](std::string_view col_name) -> Result<void> {
            auto idx = sheet.column_index(col_name);
            if (!idx) {
                return make_error(ErrorCode::ParseError,
                                  "dataset role references unknown column: " +
                                      std::string(col_name));
            }
            sheet.columns[*idx].role = role;
            return {};
        };

        if (val.is_array()) {
            for (const auto& item : val) {
                if (item.is_number_unsigned()) {
                    if (auto r = assign_index(item.get<std::size_t>()); !r) return r;
                } else if (item.is_number_integer()) {
                    const auto signed_idx = item.get<std::int64_t>();
                    if (signed_idx < 0) {
                        return make_error(ErrorCode::ParseError,
                                          "dataset role index must be non-negative");
                    }
                    if (auto r = assign_index(static_cast<std::size_t>(signed_idx)); !r) return r;
                } else if (item.is_string()) {
                    if (auto r = assign_name(item.get<std::string>()); !r) return r;
                } else {
                    return make_error(ErrorCode::ParseError,
                                      "dataset role entry must be an integer index or column name");
                }
            }
        } else if (val.is_number_unsigned()) {
            if (auto r = assign_index(val.get<std::size_t>()); !r) return r;
        } else if (val.is_number_integer()) {
            const auto signed_idx = val.get<std::int64_t>();
            if (signed_idx < 0) {
                return make_error(ErrorCode::ParseError,
                                  "dataset role index must be non-negative");
            }
            if (auto r = assign_index(static_cast<std::size_t>(signed_idx)); !r) return r;
        } else if (val.is_string()) {
            if (auto r = assign_name(val.get<std::string>()); !r) return r;
        } else if (!val.is_null()) {
            return make_error(ErrorCode::ParseError,
                              "dataset role value must be an array, integer, string, or null");
        }
    }
    return {};
}

[[nodiscard]] Result<void> apply_dataset_meta(
    const json& payload,
    const std::unordered_map<std::string, json>& objects_by_id,
    Datasheet& sheet) {
    if (!payload.is_object()) {
        return make_error(ErrorCode::ParseError, "dataset payload is not an object");
    }

    if (auto it = payload.find("name"); it != payload.end() && it->is_string()) {
        const std::string ds_name = it->get<std::string>();
        if (!ds_name.empty()) {
            sheet.name = ds_name;
        }
    }

    if (auto it = payload.find("roles"); it != payload.end() && !it->is_null()) {
        if (auto r = apply_dataset_roles(*it, sheet); !r) return r;
    }

    sheet.weights.clear();
    if (auto it = payload.find("weights"); it != payload.end() && !it->is_null()) {
        if (!it->is_array()) {
            return make_error(ErrorCode::ParseError, "dataset 'weights' is not an array");
        }
        const std::size_t nrow = sheet.row_count();
        for (const auto& wj : *it) {
            if (!wj.is_object()) {
                return make_error(ErrorCode::ParseError,
                                  "dataset weight set entry is not an object");
            }
            WeightSet ws;
            if (auto name_it = wj.find("name"); name_it != wj.end() && name_it->is_string()) {
                ws.name = name_it->get<std::string>();
            }
            if (auto arr_it = wj.find("w"); arr_it != wj.end() && !arr_it->is_null()) {
                if (!arr_it->is_array()) {
                    return make_error(ErrorCode::ParseError,
                                      "weight set '" + ws.name + "' field 'w' is not an array");
                }
                ws.w.reserve(arr_it->size());
                for (const auto& elem : *arr_it) {
                    auto num = decode_number(elem, "weight value");
                    if (!num) return num.error();
                    ws.w.push_back(*num);
                }
            }
            if (ws.w.size() != nrow) {
                return make_error(ErrorCode::ParseError,
                                  "weight set '" + ws.name + "' length (" +
                                      std::to_string(ws.w.size()) +
                                      ") differs from row count (" + std::to_string(nrow) + ")");
            }
            if (auto p_it = wj.find("producer"); p_it != wj.end() && p_it->is_string()) {
                const std::string prod = p_it->get<std::string>();
                if (!prod.empty()) {
                    ws.producer = uuid_to_object_id(prod);
                }
            }
            sheet.weights.push_back(std::move(ws));
        }
    }

    sheet.origin_shift.reset();
    if (auto it = payload.find("origin_shift"); it != payload.end() && !it->is_null()) {
        if (!it->is_array() || it->size() != 3) {
            return make_error(ErrorCode::ParseError,
                              "dataset 'origin_shift' must be an array of 3 numbers");
        }
        auto dx = decode_number((*it)[0], "origin_shift[0]");
        if (!dx) return dx.error();
        auto dy = decode_number((*it)[1], "origin_shift[1]");
        if (!dy) return dy.error();
        auto dz = decode_number((*it)[2], "origin_shift[2]");
        if (!dz) return dz.error();
        sheet.origin_shift = std::array<double, 3>{*dx, *dy, *dz};
    }

    sheet.transforms.clear();
    if (auto it = payload.find("transforms"); it != payload.end() && !it->is_null()) {
        if (!it->is_array()) {
            return make_error(ErrorCode::ParseError, "dataset 'transforms' is not an array");
        }
        for (const auto& entry : *it) {
            if (entry.is_string()) {
                const std::string tid = entry.get<std::string>();
                auto obj_it = objects_by_id.find(tid);
                if (obj_it == objects_by_id.end()) {
                    return make_error(ErrorCode::FileNotFound,
                                      "Referenced transform_table object not found: " + tid,
                                      "gw.persist.missing_file");
                }
                const json& tobj = obj_it->second;
                if (auto sv_it = tobj.find("schema_version");
                    sv_it != tobj.end() && sv_it->is_number_integer()) {
                    if (to_int64(*sv_it) > kTransformSchemaVersion) {
                        return make_error(ErrorCode::UnsupportedFormat,
                                          "transform_table schema version is newer than supported",
                                          "gw.persist.newer_object_schema");
                    }
                }
                const auto pl_it = tobj.find("payload");
                if (pl_it == tobj.end()) {
                    return make_error(ErrorCode::ParseError,
                                      "transform_table object missing 'payload': " + tid);
                }
                auto t = decode_transform_payload(*pl_it);
                if (!t) return t.error();
                sheet.transforms.push_back(std::move(*t));
            } else if (entry.is_object()) {
                auto t = decode_transform_payload(entry);
                if (!t) return t.error();
                sheet.transforms.push_back(std::move(*t));
            } else {
                return make_error(ErrorCode::ParseError,
                                  "dataset 'transforms' entry must be a UUID string or object");
            }
        }
    }

    return {};
}

// project.json is rewritten from scratch and the workbench deletes files of objects that
// are no longer listed, so an export may only replace a project that holds nothing but the
// same exported datasheet.
[[nodiscard]] Result<void> check_export_target(const fs::path& gwproj_dir,
                                               const std::string& dataset_uuid,
                                               const std::vector<std::string>& transform_uuids) {
    std::error_code ec;
    if (!fs::exists(gwproj_dir / "project.json", ec) && !ec) return {};
    const auto refuse = [&](const std::string& why) {
        return make_error(ErrorCode::InvalidArgument,
                          "The project folder already exists and " + why +
                              ". Export to a new folder instead: " + path_to_utf8(gwproj_dir));
    };
    const auto existing = load_project_header(gwproj_dir);
    if (!existing) return refuse("its project.json cannot be read (" + existing.error().message + ")");
    if (existing->app != kAppName) return refuse("was not created by StatStudio");
    for (const auto& id : existing->objects) {
        if (id != dataset_uuid &&
            std::find(transform_uuids.begin(), transform_uuids.end(), id) == transform_uuids.end()) {
            return refuse("contains other objects, which the export would remove");
        }
    }
    return {};
}

// ---- .gwcol reader ------------------------------------------------------------------

struct GwcolContent {
    Datasheet sheet;
    json header;
};

[[nodiscard]] Result<GwcolContent> read_gwcol_content(const fs::path& path) {
    auto bytes_res = read_all_bytes(path);
    if (!bytes_res) return bytes_res.error();
    const auto& bytes = *bytes_res;

    if (bytes.size() < kGwcolPrefixMin) {
        return make_error(ErrorCode::ParseError,
                          "Truncated .gwcol file (< 16 bytes): " + path_to_utf8(path),
                          "gw.persist.corrupt");
    }

    const std::string_view magic(reinterpret_cast<const char*>(bytes.data()), 8);
    if (magic != kGwcolMagic) {
        if (magic.substr(0, 6) == kMagicBase) {
            const auto fmt_ver = static_cast<std::uint8_t>(magic[6]);
            if (fmt_ver > 1) {
                return make_error(ErrorCode::UnsupportedFormat,
                                  "Unsupported .gwcol format version " +
                                      std::to_string(fmt_ver) + " in " + path_to_utf8(path),
                                  "gw.persist.newer_format");
            }
        }
        return make_error(ErrorCode::ParseError,
                          "Invalid .gwcol magic in " + path_to_utf8(path),
                          "gw.persist.corrupt");
    }

    const std::uint64_t header_len = read_u64_le(bytes.data() + 8);
    const auto file_size = static_cast<std::uint64_t>(bytes.size());
    if (header_len > file_size - kGwcolPrefixMin) {
        return make_error(ErrorCode::ParseError,
                          "Truncated .gwcol header in " + path_to_utf8(path),
                          "gw.persist.corrupt");
    }

    const std::uint64_t header_end = kGwcolPrefixMin + header_len;
    const std::uint64_t rem = header_end % kGwcolAlign;
    const std::uint64_t pad = (rem == 0) ? 0 : (kGwcolAlign - rem);
    if (pad > file_size - header_end) {
        return make_error(ErrorCode::ParseError,
                          "Truncated .gwcol header padding in " + path_to_utf8(path),
                          "gw.persist.corrupt");
    }
    const std::uint64_t data_offset = header_end + pad;

    const char* json_begin = reinterpret_cast<const char*>(bytes.data() + kGwcolPrefixMin);
    const char* json_end = json_begin + static_cast<std::size_t>(header_len);
    json header = json::parse(json_begin, json_end, /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (header.is_discarded() || !header.is_object()) {
        return make_error(ErrorCode::ParseError,
                          "Invalid JSON header in .gwcol file: " + path_to_utf8(path),
                          "gw.persist.corrupt");
    }

    const auto dtype_it = header.find("dtype");
    if (dtype_it == header.end() || !dtype_it->is_string() ||
        dtype_it->get<std::string>() != "f64le") {
        return make_error(ErrorCode::UnsupportedFormat,
                          "Unsupported .gwcol dtype (expected 'f64le') in " + path_to_utf8(path),
                          "gw.persist.corrupt");
    }

    const auto rows_it = header.find("rows");
    if (rows_it == header.end() || (!rows_it->is_number_unsigned() && !rows_it->is_number_integer())) {
        return make_error(ErrorCode::ParseError,
                          "Missing or invalid 'rows' in .gwcol header: " + path_to_utf8(path),
                          "gw.persist.corrupt");
    }
    std::uint64_t rows = 0;
    if (rows_it->is_number_unsigned()) {
        rows = rows_it->get<std::uint64_t>();
    } else {
        const auto srows = rows_it->get<std::int64_t>();
        if (srows < 0) {
            return make_error(ErrorCode::ParseError,
                              "Negative 'rows' in .gwcol header: " + path_to_utf8(path),
                              "gw.persist.corrupt");
        }
        rows = static_cast<std::uint64_t>(srows);
    }

    const auto cols_it = header.find("columns");
    if (cols_it == header.end() || !cols_it->is_array()) {
        return make_error(ErrorCode::ParseError,
                          "Missing or invalid 'columns' array in .gwcol header: " +
                              path_to_utf8(path),
                          "gw.persist.corrupt");
    }

    const auto ncol = static_cast<std::uint64_t>(cols_it->size());
    const auto cells = checked_mul(rows, ncol);
    if (!cells) {
        return make_error(ErrorCode::ParseError,
                          "Overflow computing .gwcol payload size: " + path_to_utf8(path),
                          "gw.persist.corrupt");
    }
    const auto expected_bytes = checked_mul(*cells, sizeof(double));
    if (!expected_bytes) {
        return make_error(ErrorCode::ParseError,
                          "Overflow computing .gwcol byte size: " + path_to_utf8(path),
                          "gw.persist.corrupt");
    }
    if (file_size - data_offset != *expected_bytes) {
        return make_error(ErrorCode::ParseError,
                          ".gwcol payload size mismatch in " + path_to_utf8(path),
                          "gw.persist.corrupt");
    }
    if (rows > static_cast<std::uint64_t>((std::numeric_limits<std::size_t>::max)())) {
        return make_error(ErrorCode::OutOfMemory,
                          ".gwcol row count exceeds addressable memory: " + path_to_utf8(path));
    }

    Datasheet sheet(path_to_utf8(path.stem()));
    sheet.source_path = path_to_utf8(path);
    sheet.columns.reserve(static_cast<std::size_t>(ncol));

    const auto row_count = static_cast<std::size_t>(rows);
    const std::byte* cursor = bytes.data() + static_cast<std::size_t>(data_offset);

    for (const auto& col_meta : *cols_it) {
        std::string col_name;
        if (col_meta.is_object()) {
            if (auto nit = col_meta.find("name"); nit != col_meta.end() && nit->is_string()) {
                col_name = nit->get<std::string>();
            }
        } else if (col_meta.is_string()) {
            col_name = col_meta.get<std::string>();
        }

        std::vector<double> vals(row_count);
        for (std::size_t r = 0; r < row_count; ++r) {
            vals[r] = read_f64_le(cursor + r * sizeof(double));
        }
        cursor += row_count * sizeof(double);
        sheet.columns.push_back(Column::make_numeric(std::move(col_name), std::move(vals)));
    }

    return GwcolContent{std::move(sheet), std::move(header)};
}

}  // namespace

// ---- Public API ---------------------------------------------------------------------

Result<Datasheet> read_gwcol(const fs::path& path) {
    auto content = read_gwcol_content(path);
    if (!content) return content.error();
    return std::move(content->sheet);
}

Result<void> write_gwcol(const Datasheet& sheet, const fs::path& path) {
    // Only numeric columns are stored in .gwcol; text/datetime columns are skipped cleanly.
    std::vector<const Column*> num_cols;
    std::size_t rows = 0;
    num_cols.reserve(sheet.columns.size());
    for (const auto& col : sheet.columns) {
        if (col.type == ColumnType::Numeric) {
            num_cols.push_back(&col);
            rows = (std::max)(rows, col.numeric.size());
        }
    }

    json col_meta = json::array();
    for (const Column* col : num_cols) {
        col_meta.push_back(json{{"name", col->name}});
    }
    const json header{
        {"rows", static_cast<std::uint64_t>(rows)},
        {"dtype", "f64le"},
        {"columns", std::move(col_meta)}
    };
    auto dumped = dump_json(header);
    if (!dumped) return dumped.error();
    const std::string header_str = std::move(*dumped);
    const auto header_len = static_cast<std::uint64_t>(header_str.size());
    const std::size_t header_end = kGwcolPrefixMin + static_cast<std::size_t>(header_len);
    const std::size_t rem = header_end % kGwcolAlign;
    const std::size_t pad = (rem == 0) ? 0 : (kGwcolAlign - rem);
    const std::size_t data_offset = header_end + pad;

    const auto cells = checked_mul(static_cast<std::uint64_t>(rows),
                                   static_cast<std::uint64_t>(num_cols.size()));
    if (!cells) {
        return make_error(ErrorCode::OutOfMemory, "Overflow computing .gwcol cell count");
    }
    const auto payload_bytes_u64 = checked_mul(*cells, sizeof(double));
    if (!payload_bytes_u64 ||
        *payload_bytes_u64 >
            static_cast<std::uint64_t>((std::numeric_limits<std::size_t>::max)() - data_offset)) {
        return make_error(ErrorCode::OutOfMemory, "Overflow computing .gwcol buffer size");
    }

    const auto payload_bytes = static_cast<std::size_t>(*payload_bytes_u64);
    std::vector<std::byte> buf;
    buf.reserve(data_offset + payload_bytes);

    // Offset 0..7: 8-byte magic
    for (char ch : kGwcolMagic) {
        buf.push_back(static_cast<std::byte>(static_cast<unsigned char>(ch)));
    }
    // Offset 8..15: uint64 LE header length
    append_u64_le(buf, header_len);
    // Offset 16..16+N-1: UTF-8 JSON header
    for (char ch : header_str) {
        buf.push_back(static_cast<std::byte>(static_cast<unsigned char>(ch)));
    }
    // Zero padding up to next multiple of 8 bytes
    buf.resize(data_offset, std::byte{0});
    // Column-major IEEE-754 f64le payload
    buf.resize(data_offset + payload_bytes);

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    std::byte* cursor = buf.data() + data_offset;
    for (const Column* col : num_cols) {
        const std::size_t have = col->numeric.size();
        for (std::size_t r = 0; r < rows; ++r) {
            const double val = (r < have) ? col->numeric[r] : qnan;
            write_f64_le(cursor + r * sizeof(double), val);
        }
        cursor += rows * sizeof(double);
    }

    return write_bytes_atomic(path, buf);
}

Result<GwprojSummary> inspect_gwproj(const fs::path& gwproj_dir) {
    auto hdr = load_project_header(gwproj_dir);
    if (!hdr) return hdr.error();

    GwprojSummary summary;
    summary.name = hdr->name;
    summary.version = hdr->version;
    summary.app = hdr->app;
    summary.total_objects = hdr->objects.size();

    const fs::path objects_dir = gwproj_dir / "objects";
    for (const auto& uuid : hdr->objects) {
        const fs::path obj_path = objects_dir / (uuid + ".json");
        auto obj_res = read_json_file(obj_path);
        if (!obj_res) return obj_res.error();
        if (!obj_res->is_object()) {
            return make_error(ErrorCode::ParseError,
                              "Object file is not a JSON object: " + path_to_utf8(obj_path));
        }
        if (auto it = obj_res->find("kind"); it != obj_res->end() && it->is_string() &&
            it->get<std::string>() == "dataset") {
            ++summary.dataset_count;
        }
    }
    return summary;
}

Result<std::vector<Datasheet>> import_gwproj_datasets(const fs::path& gwproj_dir) {
    auto hdr = load_project_header(gwproj_dir);
    if (!hdr) return hdr.error();

    const fs::path objects_dir = gwproj_dir / "objects";
    std::unordered_map<std::string, json> objects_by_id;
    objects_by_id.reserve(hdr->objects.size());

    for (const auto& uuid : hdr->objects) {
        const fs::path obj_path = objects_dir / (uuid + ".json");
        auto obj_res = read_json_file(obj_path);
        if (!obj_res) return obj_res.error();
        if (!obj_res->is_object()) {
            return make_error(ErrorCode::ParseError,
                              "Object file is not a JSON object: " + path_to_utf8(obj_path));
        }
        objects_by_id.emplace(uuid, std::move(*obj_res));
    }

    std::vector<Datasheet> datasets;
    for (const auto& uuid : hdr->objects) {
        const json& obj = objects_by_id.at(uuid);
        const auto kind_it = obj.find("kind");
        if (kind_it == obj.end() || !kind_it->is_string() ||
            kind_it->get<std::string>() != "dataset") {
            continue;
        }

        if (auto sv_it = obj.find("schema_version");
            sv_it != obj.end() && sv_it->is_number_integer()) {
            if (to_int64(*sv_it) > kDatasetSchemaVersion) {
                return make_error(ErrorCode::UnsupportedFormat,
                                  "dataset schema version " +
                                      std::to_string(to_int64(*sv_it)) +
                                      " is newer than supported (" +
                                      std::to_string(kDatasetSchemaVersion) + ")",
                                  "gw.persist.newer_object_schema");
            }
        }

        const auto pl_it = obj.find("payload");
        if (pl_it == obj.end() || !pl_it->is_object()) {
            return make_error(ErrorCode::ParseError,
                              "dataset object missing 'payload': " + uuid);
        }
        const json& payload = *pl_it;

        fs::path col_path = gwproj_dir / "data" / (uuid + ".gwcol");
        if (auto cf_it = payload.find("columns_file"); cf_it != payload.end() && cf_it->is_string()) {
            auto resolved = resolve_safe_relative(gwproj_dir, cf_it->get<std::string>());
            if (!resolved) return resolved.error();
            col_path = std::move(*resolved);
        }

        auto content = read_gwcol_content(col_path);
        if (!content) return content.error();
        Datasheet sheet = std::move(content->sheet);

        if (auto name_it = obj.find("name"); name_it != obj.end() && name_it->is_string()) {
            const std::string oname = name_it->get<std::string>();
            if (!oname.empty()) {
                sheet.name = oname;
            }
        }
        if (auto rev_it = obj.find("revision"); rev_it != obj.end() && rev_it->is_number_unsigned()) {
            const auto rv = rev_it->get<std::uint64_t>();
            sheet.rev = rv > 0 ? rv : 1;
        } else if (auto rvi_it = obj.find("revision");
                   rvi_it != obj.end() && rvi_it->is_number_integer()) {
            const auto rv = rvi_it->get<std::int64_t>();
            sheet.rev = rv > 0 ? static_cast<st::model::Revision>(rv) : 1;
        }

        // The workbench writes the sidecar first and repeats the metadata in it. A different
        // revision there means the object file is the older one (a save was interrupted), so
        // the sidecar's metadata belongs to these columns. Revision 0 = none recorded.
        const json* meta = &payload;
        const json& header = content->header;
        const auto srev_it = header.find("revision");
        const std::int64_t sidecar_rev =
            srev_it != header.end() && srev_it->is_number_integer() ? to_int64(*srev_it) : 0;
        std::int64_t object_rev = 0;
        if (auto rev_it = obj.find("revision"); rev_it != obj.end() && rev_it->is_number_integer()) {
            object_rev = to_int64(*rev_it);
        }
        if (sidecar_rev != 0 && sidecar_rev != object_rev && header.contains("meta")) {
            meta = &header["meta"];
            sheet.rev = sidecar_rev > 0 ? static_cast<st::model::Revision>(sidecar_rev) : 1;
        }

        if (auto meta_res = apply_dataset_meta(*meta, objects_by_id, sheet); !meta_res) {
            return meta_res.error();
        }
        sheet.source_path = path_to_utf8(gwproj_dir);
        datasets.push_back(std::move(sheet));
    }

    return datasets;
}

std::vector<std::string> gwproj_skipped_columns(const Datasheet& sheet) {
    std::vector<std::string> names;
    for (const auto& col : sheet.columns) {
        if (col.type != ColumnType::Numeric) names.push_back(col.name);
    }
    return names;
}

Result<void> export_datasheet_to_gwproj(const Datasheet& sheet,
                                        const fs::path& gwproj_dir,
                                        const std::string& project_name) {
    const std::string proj_name =
        !project_name.empty() ? project_name : (!sheet.name.empty() ? sheet.name : "Export");
    const std::string ds_name = !sheet.name.empty() ? sheet.name : proj_name;

    // Collect numeric columns (matching write_gwcol filtering) and validate row count.
    std::vector<std::size_t> exported_indices;
    exported_indices.reserve(sheet.columns.size());
    std::size_t rows = 0;
    for (std::size_t i = 0; i < sheet.columns.size(); ++i) {
        if (sheet.columns[i].type == ColumnType::Numeric) {
            exported_indices.push_back(i);
            rows = (std::max)(rows, sheet.columns[i].numeric.size());
        }
    }

    for (const auto& ws : sheet.weights) {
        if (ws.w.size() != rows) {
            return make_error(ErrorCode::InvalidArgument,
                              "Weight set '" + ws.name + "' length (" +
                                  std::to_string(ws.w.size()) +
                                  ") does not match numeric row count (" +
                                  std::to_string(rows) + ")");
        }
    }

    const std::string dataset_uuid =
        make_deterministic_uuid_v4("stat-studio:dataset:" + proj_name + ":" + ds_name);

    std::vector<std::string> transform_uuids;
    transform_uuids.reserve(sheet.transforms.size());
    for (std::size_t i = 0; i < sheet.transforms.size(); ++i) {
        transform_uuids.push_back(make_deterministic_uuid_v4(
            "stat-studio:transform:" + proj_name + ":" + ds_name + ":" +
            std::to_string(i) + ":" + sheet.transforms[i].source_variable));
    }

    if (auto ok = check_export_target(gwproj_dir, dataset_uuid, transform_uuids); !ok) return ok;

    std::error_code ec;
    fs::create_directories(gwproj_dir / "data", ec);
    if (ec) {
        return make_error(ErrorCode::IoError,
                          "Cannot create gwproj data directory: " +
                              path_to_utf8(gwproj_dir / "data"),
                          ec.message());
    }
    fs::create_directories(gwproj_dir / "objects", ec);
    if (ec) {
        return make_error(ErrorCode::IoError,
                          "Cannot create gwproj objects directory: " +
                              path_to_utf8(gwproj_dir / "objects"),
                          ec.message());
    }

    // 1. Write sidecar data/<uuid>.gwcol first (gwproj-v1.md §6).
    const fs::path col_path = gwproj_dir / "data" / (dataset_uuid + ".gwcol");
    if (auto r = write_gwcol(sheet, col_path); !r) return r;

    // 2. Write objects/<uuid>.json for each transform_table, then the dataset.
    for (std::size_t i = 0; i < sheet.transforms.size(); ++i) {
        const auto& t = sheet.transforms[i];
        const std::string& tid = transform_uuids[i];
        const std::string tname = t.source_variable.empty()
                                      ? ("Transform " + std::to_string(i + 1))
                                      : (t.source_variable + " " +
                                         std::string(transform_kind_to_name(t.kind)));
        const json tobj{
            {"id", tid},
            {"kind", "transform_table"},
            {"name", tname},
            {"schema_version", kTransformSchemaVersion},
            {"revision", 1},
            {"dependencies", json::array({json{{"id", dataset_uuid}, {"rev", sheet.rev > 0 ? sheet.rev : 1}}})},
            {"payload", encode_transform_payload(t)}
        };
        if (auto r = write_json_atomic(gwproj_dir / "objects" / (tid + ".json"), tobj); !r) {
            return r;
        }
    }

    json col_names = json::array();
    std::map<std::string, json> roles_map;
    json active_vars = json::array();
    for (std::size_t out_idx = 0; out_idx < exported_indices.size(); ++out_idx) {
        const Column& col = sheet.columns[exported_indices[out_idx]];
        col_names.push_back(col.name);
        if (col.role == ColumnRole::Variable) {
            active_vars.push_back(col.name);
        }
        const std::string role_key(role_to_gwproj_name(col.role));
        auto& arr = roles_map[role_key];
        if (!arr.is_array()) arr = json::array();
        arr.push_back(out_idx);
    }

    json roles_json = json::object();
    for (auto& [k, v] : roles_map) {
        roles_json[k] = std::move(v);
    }

    json weights_json = json::array();
    for (const auto& ws : sheet.weights) {
        json wvals = json::array();
        for (double v : ws.w) {
            wvals.push_back(encode_number(v));
        }
        weights_json.push_back(json{
            {"name", ws.name},
            {"w", std::move(wvals)},
            {"producer", nullptr}
        });
    }

    json shift_json = nullptr;
    if (sheet.origin_shift) {
        shift_json = json::array({
            encode_number((*sheet.origin_shift)[0]),
            encode_number((*sheet.origin_shift)[1]),
            encode_number((*sheet.origin_shift)[2])
        });
    }

    json transforms_json = json::array();
    for (const auto& tid : transform_uuids) {
        transforms_json.push_back(tid);
    }

    const json ds_payload{
        {"name", ds_name},
        {"columns", std::move(col_names)},
        {"roles", std::move(roles_json)},
        {"weights", std::move(weights_json)},
        {"transforms", std::move(transforms_json)},
        {"origin_shift", std::move(shift_json)},
        {"columns_file", "data/" + dataset_uuid + ".gwcol"}
    };

    const json ds_obj{
        {"id", dataset_uuid},
        {"kind", "dataset"},
        {"name", ds_name},
        {"schema_version", kDatasetSchemaVersion},
        {"revision", sheet.rev > 0 ? sheet.rev : 1},
        {"dependencies", json::array()},
        {"payload", ds_payload}
    };
    if (auto r = write_json_atomic(gwproj_dir / "objects" / (dataset_uuid + ".json"), ds_obj); !r) {
        return r;
    }

    // 3. Write project.json last for crash safety (gwproj-v1.md §6).
    json all_objects = json::array();
    all_objects.push_back(dataset_uuid);
    for (const auto& tid : transform_uuids) {
        all_objects.push_back(tid);
    }

    const json proj_header{
        {"format", std::string(kGwprojFormat)},
        {"version", kGwprojFormatVersion},
        {"app", std::string(kAppName)},
        {"name", proj_name},
        {"objects", std::move(all_objects)},
        {"active", json{
            {"dataset", dataset_uuid},
            {"variables", std::move(active_vars)},
            {"weight_set", !sheet.weights.empty() ? json(sheet.weights.front().name) : json(nullptr)},
            {"model", nullptr},
            {"indicator_models", nullptr},
            {"coregionalization", nullptr},
            {"grid", nullptr},
            {"transform", !transform_uuids.empty() ? json(transform_uuids.front()) : json(nullptr)}
        }},
        {"seeds", json{{"next", kDefaultSeedNext}}},
        {"settings", json{
            {"sill_policy", "require"},
            {"fold_error_nugget", false},
            {"fixed_seed", nullptr},
            {"variance_includes_error_nugget", true},
            {"azimuth_angles", false}
        }}
    };

    return write_json_atomic(gwproj_dir / "project.json", proj_header);
}

}  // namespace st::gw_bridge
