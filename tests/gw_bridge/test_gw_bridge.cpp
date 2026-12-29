#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/gw_bridge/gw_bridge.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using Catch::Approx;
using nlohmann::json;
using st::model::Column;
using st::model::ColumnRole;
using st::model::Datasheet;
using st::model::TransformTable;
using st::model::WeightSet;

struct TempDir {
    fs::path path;
    explicit TempDir(std::string_view tag) {
        path = fs::temp_directory_path() / ("st_gw_bridge_test_" + std::string(tag));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::vector<std::byte> read_raw_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    REQUIRE(in.good());
    const auto sz = static_cast<std::size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    std::vector<std::byte> buf(sz);
    if (sz > 0) {
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    }
    return buf;
}

void write_raw_file(const fs::path& p, const std::vector<std::byte>& buf) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    REQUIRE(out.good());
    if (!buf.empty()) {
        out.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(buf.size()));
    }
    out.flush();
    REQUIRE(out.good());
}

void write_text_file(const fs::path& p, std::string_view text) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    REQUIRE(out.good());
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    out.flush();
    REQUIRE(out.good());
}

std::uint64_t read_u64_le(const std::byte* p) noexcept {
    std::uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) {
        v |= static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(p[i])) << (i * 8U);
    }
    return v;
}

double read_f64_le(const std::byte* p) noexcept {
    return std::bit_cast<double>(read_u64_le(p));
}

bool is_lower_uuid_v4(std::string_view s) noexcept {
    if (s.size() != 36) return false;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (i == 8 || i == 13 || i == 18 || i == 23) {
            if (c != '-') return false;
        } else {
            const bool lower_hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
            if (!lower_hex) return false;
        }
    }
    return s[14] == '4' && (s[19] == '8' || s[19] == '9' || s[19] == 'a' || s[19] == 'b');
}

}  // namespace

TEST_CASE("gwcol binary layout matches specification byte-for-byte", "[gw_bridge][gwcol]") {
    TempDir tmp("gwcol_layout");
    const fs::path col_file = tmp.path / "samples.gwcol";

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    Datasheet sheet("Samples");
    sheet.add_column(Column::make_numeric("x", {10.0, 20.0, 30.0}));
    sheet.add_column(Column::make_numeric("Cu", {1.25, qnan, -3.5}));
    sheet.add_column(Column::make_text("Label", {"a", "b", "c"}));  // Must be skipped

    auto wr = st::gw_bridge::write_gwcol(sheet, col_file);
    REQUIRE(wr.has_value());

    const auto raw = read_raw_file(col_file);
    REQUIRE(raw.size() >= 16);

    // Offset 0..7: exact magic "GWCOL\x00\x01\x00"
    const std::string_view magic(reinterpret_cast<const char*>(raw.data()), 8);
    REQUIRE(magic == st::gw_bridge::kGwcolMagic);
    REQUIRE(std::to_integer<std::uint8_t>(raw[5]) == 0x00);
    REQUIRE(std::to_integer<std::uint8_t>(raw[6]) == 0x01);
    REQUIRE(std::to_integer<std::uint8_t>(raw[7]) == 0x00);

    // Offset 8..15: uint64 LE header length
    const std::uint64_t hdr_len = read_u64_le(raw.data() + 8);
    const std::size_t hdr_end = 16 + static_cast<std::size_t>(hdr_len);
    const std::size_t data_off = (hdr_end + 7U) & ~std::size_t{7};
    REQUIRE(data_off % 8 == 0);
    REQUIRE(raw.size() == data_off + 3 * 2 * sizeof(double));

    // Padding bytes must be zero
    for (std::size_t i = hdr_end; i < data_off; ++i) {
        REQUIRE(std::to_integer<std::uint8_t>(raw[i]) == 0);
    }

    // Header JSON validation
    const std::string hdr_str(reinterpret_cast<const char*>(raw.data() + 16),
                              static_cast<std::size_t>(hdr_len));
    const json hdr = json::parse(hdr_str);
    REQUIRE(hdr["rows"] == 3);
    REQUIRE(hdr["dtype"] == "f64le");
    REQUIRE(hdr["columns"].size() == 2);
    REQUIRE(hdr["columns"][0]["name"] == "x");
    REQUIRE(hdr["columns"][1]["name"] == "Cu");

    // Column-major IEEE-754 f64le payload
    const std::byte* payload = raw.data() + data_off;
    REQUIRE(read_f64_le(payload + 0 * 8) == 10.0);
    REQUIRE(read_f64_le(payload + 1 * 8) == 20.0);
    REQUIRE(read_f64_le(payload + 2 * 8) == 30.0);
    REQUIRE(read_f64_le(payload + 3 * 8) == 1.25);
    REQUIRE(std::isnan(read_f64_le(payload + 4 * 8)));
    REQUIRE(read_f64_le(payload + 5 * 8) == -3.5);

    // Round-trip read preserves values and NaN bit pattern
    auto rd = st::gw_bridge::read_gwcol(col_file);
    REQUIRE(rd.has_value());
    REQUIRE(rd->col_count() == 2);
    REQUIRE(rd->row_count() == 3);
    REQUIRE(rd->columns[0].name == "x");
    REQUIRE(rd->columns[1].name == "Cu");
    REQUIRE(rd->columns[0].numeric[2] == Approx(30.0));
    REQUIRE(rd->columns[1].numeric[0] == Approx(1.25));
    REQUIRE(std::isnan(rd->columns[1].numeric[1]));
    REQUIRE(std::bit_cast<std::uint64_t>(rd->columns[1].numeric[1]) ==
            std::bit_cast<std::uint64_t>(qnan));
    REQUIRE(rd->columns[1].numeric[2] == Approx(-3.5));
}

TEST_CASE("gwcol rejects corrupt magic, truncated data, invalid JSON, and bad dtype", "[gw_bridge][errors]") {
    TempDir tmp("gwcol_errors");

    SECTION("Missing file") {
        auto r = st::gw_bridge::read_gwcol(tmp.path / "nope.gwcol");
        REQUIRE_FALSE(r.has_value());
        REQUIRE(r.error().code == st::core::ErrorCode::FileNotFound);
    }

    SECTION("Corrupt magic") {
        const fs::path p = tmp.path / "bad_magic.gwcol";
        std::vector<std::byte> buf(24, std::byte{0});
        const std::string_view bad{"BADMGC\x01\x00", 8};
        std::memcpy(buf.data(), bad.data(), 8);
        write_raw_file(p, buf);
        auto r = st::gw_bridge::read_gwcol(p);
        REQUIRE_FALSE(r.has_value());
        REQUIRE(r.error().code == st::core::ErrorCode::ParseError);
    }

    SECTION("Newer gwcol format version") {
        const fs::path p = tmp.path / "v2.gwcol";
        std::vector<std::byte> buf(16, std::byte{0});
        const std::string_view v2{"GWCOL\x00\x02\x00", 8};
        std::memcpy(buf.data(), v2.data(), 8);
        write_raw_file(p, buf);
        auto r = st::gw_bridge::read_gwcol(p);
        REQUIRE_FALSE(r.has_value());
        REQUIRE(r.error().code == st::core::ErrorCode::UnsupportedFormat);
    }

    SECTION("Truncated payload") {
        const fs::path p = tmp.path / "trunc.gwcol";
        Datasheet sheet("T");
        sheet.add_column(Column::make_numeric("a", {1.0, 2.0, 3.0}));
        REQUIRE(st::gw_bridge::write_gwcol(sheet, p).has_value());
        auto raw = read_raw_file(p);
        raw.resize(raw.size() - 4);
        write_raw_file(p, raw);
        auto r = st::gw_bridge::read_gwcol(p);
        REQUIRE_FALSE(r.has_value());
        REQUIRE(r.error().code == st::core::ErrorCode::ParseError);
    }

    SECTION("Invalid JSON header") {
        const fs::path p = tmp.path / "bad_json.gwcol";
        const std::string bad_json = "{not valid json";
        std::vector<std::byte> buf(16 + bad_json.size(), std::byte{0});
        std::memcpy(buf.data(), st::gw_bridge::kGwcolMagic.data(), 8);
        const std::uint64_t len = bad_json.size();
        for (unsigned i = 0; i < 8; ++i) {
            buf[8 + i] = static_cast<std::byte>((len >> (i * 8U)) & 0xFFU);
        }
        std::memcpy(buf.data() + 16, bad_json.data(), bad_json.size());
        write_raw_file(p, buf);
        auto r = st::gw_bridge::read_gwcol(p);
        REQUIRE_FALSE(r.has_value());
        REQUIRE(r.error().code == st::core::ErrorCode::ParseError);
    }

    SECTION("Unsupported dtype") {
        const fs::path p = tmp.path / "bad_dtype.gwcol";
        const std::string hdr = R"({"rows":0,"dtype":"f32le","columns":[]})";
        const std::size_t header_end = 16 + hdr.size();
        const std::size_t pad = (header_end % 8 == 0) ? 0 : (8 - (header_end % 8));
        std::vector<std::byte> buf(header_end + pad, std::byte{0});
        std::memcpy(buf.data(), st::gw_bridge::kGwcolMagic.data(), 8);
        const std::uint64_t len = hdr.size();
        for (unsigned i = 0; i < 8; ++i) {
            buf[8 + i] = static_cast<std::byte>((len >> (i * 8U)) & 0xFFU);
        }
        std::memcpy(buf.data() + 16, hdr.data(), hdr.size());
        write_raw_file(p, buf);
        auto r = st::gw_bridge::read_gwcol(p);
        REQUIRE_FALSE(r.has_value());
        REQUIRE(r.error().code == st::core::ErrorCode::UnsupportedFormat);
    }
}

TEST_CASE("gwproj rejects newer version, wrong format, and corrupt project.json", "[gw_bridge][errors]") {
    TempDir tmp("gwproj_errors");

    SECTION("Newer project format version") {
        const fs::path dir = tmp.path / "newer.gwproj";
        write_text_file(dir / "project.json",
                        R"({"format":"gwproj","version":2,"name":"Future","objects":[]})");
        auto r1 = st::gw_bridge::inspect_gwproj(dir);
        REQUIRE_FALSE(r1.has_value());
        REQUIRE(r1.error().code == st::core::ErrorCode::UnsupportedFormat);
        auto r2 = st::gw_bridge::import_gwproj_datasets(dir);
        REQUIRE_FALSE(r2.has_value());
        REQUIRE(r2.error().code == st::core::ErrorCode::UnsupportedFormat);
    }

    SECTION("Wrong format string") {
        const fs::path dir = tmp.path / "wrong.gwproj";
        write_text_file(dir / "project.json",
                        R"({"format":"other","version":1,"name":"Nope","objects":[]})");
        auto r = st::gw_bridge::inspect_gwproj(dir);
        REQUIRE_FALSE(r.has_value());
        REQUIRE(r.error().code == st::core::ErrorCode::UnsupportedFormat);
    }

    SECTION("Invalid JSON") {
        const fs::path dir = tmp.path / "corrupt.gwproj";
        write_text_file(dir / "project.json", "{broken");
        auto r = st::gw_bridge::inspect_gwproj(dir);
        REQUIRE_FALSE(r.has_value());
        REQUIRE(r.error().code == st::core::ErrorCode::ParseError);
    }
}

TEST_CASE("gwproj full round-trip preserves roles, weights, origin_shift, and transforms", "[gw_bridge][gwproj]") {
    TempDir tmp("gwproj_roundtrip");
    const fs::path proj_dir = tmp.path / "OreBody.gwproj";

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    Datasheet src("Drillholes");

    auto cx = Column::make_numeric("Easting", {100.0, 110.0, 120.0, 130.0});
    cx.role = ColumnRole::X;
    auto cy = Column::make_numeric("Northing", {200.0, 205.0, 210.0, 215.0});
    cy.role = ColumnRole::Y;
    auto cz = Column::make_numeric("Elev", {50.0, 48.5, 47.0, 45.5});
    cz.role = ColumnRole::Z;
    auto ctext = Column::make_text("HoleID", {"DH1", "DH2", "DH3", "DH4"});
    ctext.role = ColumnRole::Group;
    auto cvar = Column::make_numeric("Cu", {0.8, 1.4, qnan, 2.1});
    cvar.role = ColumnRole::Variable;
    auto cw = Column::make_numeric("DeclusW", {0.75, 1.0, 1.25, 1.0});
    cw.role = ColumnRole::Weight;
    auto csec = Column::make_numeric("Au", {0.05, 0.12, 0.08, 0.25});
    csec.role = ColumnRole::Secondary;

    src.add_column(std::move(cx));
    src.add_column(std::move(cy));
    src.add_column(std::move(cz));
    src.add_column(std::move(ctext));  // Skipped on export; role indices must still line up!
    src.add_column(std::move(cvar));
    src.add_column(std::move(cw));
    src.add_column(std::move(csec));
    src.rev = 4;

    WeightSet ws;
    ws.name = "declus";
    ws.w = {0.75, qnan, 1.25, 1.0};
    src.weights.push_back(ws);

    src.origin_shift = std::array<double, 3>{500000.0, 4500000.0, 100.0};

    TransformTable tt;
    tt.kind = TransformTable::Kind::NormalScore;
    tt.source_variable = "Cu";
    tt.weight_set = "declus";
    tt.table = {{0.8, -0.674}, {1.4, 0.0}, {2.1, 0.674}};
    tt.lower = {1, 1.5};
    tt.upper = {2, 2.2};
    tt.zmin = 0.0;
    tt.zmax = 5.0;
    src.transforms.push_back(tt);

    REQUIRE(st::gw_bridge::export_datasheet_to_gwproj(src, proj_dir, "OreBody").has_value());

    // Validate project.json schema and UUID v4 format
    {
        std::ifstream in(proj_dir / "project.json");
        REQUIRE(in.good());
        const json pj = json::parse(in);
        REQUIRE(pj["format"] == "gwproj");
        REQUIRE(pj["version"] == 1);
        REQUIRE(pj["name"] == "OreBody");
        REQUIRE(pj["objects"].size() == 2);
        for (const auto& id : pj["objects"]) {
            REQUIRE(is_lower_uuid_v4(id.get<std::string>()));
        }
    }

    auto summary = st::gw_bridge::inspect_gwproj(proj_dir);
    REQUIRE(summary.has_value());
    REQUIRE(summary->name == "OreBody");
    REQUIRE(summary->version == 1);
    REQUIRE(summary->dataset_count == 1);
    REQUIRE(summary->total_objects == 2);

    auto imported = st::gw_bridge::import_gwproj_datasets(proj_dir);
    REQUIRE(imported.has_value());
    REQUIRE(imported->size() == 1);

    const Datasheet& dst = (*imported)[0];
    REQUIRE(dst.name == "Drillholes");
    REQUIRE(dst.rev == 4);
    REQUIRE(dst.col_count() == 6);  // Text column skipped cleanly
    REQUIRE(dst.row_count() == 4);

    // Check roles survived even after skipping the middle text column
    REQUIRE(dst.column("Easting")->role == ColumnRole::X);
    REQUIRE(dst.column("Northing")->role == ColumnRole::Y);
    REQUIRE(dst.column("Elev")->role == ColumnRole::Z);
    REQUIRE(dst.column("Cu")->role == ColumnRole::Variable);
    REQUIRE(dst.column("DeclusW")->role == ColumnRole::Weight);
    REQUIRE(dst.column("Au")->role == ColumnRole::Secondary);
    REQUIRE(std::isnan(dst.column("Cu")->numeric[2]));

    // Check WeightSet (including NaN <-> null)
    REQUIRE(dst.weights.size() == 1);
    REQUIRE(dst.weights[0].name == "declus");
    REQUIRE(dst.weights[0].w.size() == 4);
    REQUIRE(dst.weights[0].w[0] == Approx(0.75));
    REQUIRE(std::isnan(dst.weights[0].w[1]));
    REQUIRE(dst.weights[0].w[2] == Approx(1.25));
    REQUIRE(dst.weights[0].w[3] == Approx(1.0));

    // Check origin_shift
    REQUIRE(dst.origin_shift.has_value());
    REQUIRE((*dst.origin_shift)[0] == Approx(500000.0));
    REQUIRE((*dst.origin_shift)[1] == Approx(4500000.0));
    REQUIRE((*dst.origin_shift)[2] == Approx(100.0));

    // Check TransformTable
    REQUIRE(dst.transforms.size() == 1);
    const TransformTable& rt = dst.transforms[0];
    REQUIRE(rt.kind == TransformTable::Kind::NormalScore);
    REQUIRE(rt.source_variable == "Cu");
    REQUIRE(rt.weight_set.has_value());
    REQUIRE(*rt.weight_set == "declus");
    REQUIRE(rt.table.size() == 3);
    REQUIRE(rt.table[0].first == Approx(0.8));
    REQUIRE(rt.table[0].second == Approx(-0.674));
    REQUIRE(rt.lower.option == 1);
    REQUIRE(rt.lower.param == Approx(1.5));
    REQUIRE(rt.upper.option == 2);
    REQUIRE(rt.upper.param == Approx(2.2));
    REQUIRE(rt.zmin == Approx(0.0));
    REQUIRE(rt.zmax == Approx(5.0));
}

TEST_CASE("Import real geostat-workbench sample .gwproj if present", "[gw_bridge][sample]") {
    const fs::path samples_dir = "C:/gridding/geostat-workbench/samples";
    std::error_code ec;
    fs::path found;
    if (fs::exists(samples_dir, ec) && fs::is_directory(samples_dir, ec)) {
        for (const auto& entry : fs::recursive_directory_iterator(samples_dir, ec)) {
            if (entry.is_directory(ec) && entry.path().extension() == ".gwproj" &&
                fs::exists(entry.path() / "project.json", ec)) {
                found = entry.path();
                break;
            }
        }
    }
    if (found.empty()) {
        SKIP("No sample .gwproj found under C:/gridding/geostat-workbench/samples");
    }

    auto summary = st::gw_bridge::inspect_gwproj(found);
    REQUIRE(summary.has_value());
    REQUIRE(summary->version == 1);

    auto datasets = st::gw_bridge::import_gwproj_datasets(found);
    REQUIRE(datasets.has_value());
    REQUIRE(datasets->size() == summary->dataset_count);
}

TEST_CASE("gwproj export never replaces a project with other contents", "[gw_bridge][gwproj]") {
    TempDir tmp("gwproj_refuse");
    Datasheet sheet("Assays");
    sheet.add_column(Column::make_numeric("Cu", {1.0, 2.0}));
    sheet.add_column(Column::make_text("Hole", {"a", "b"}));
    CHECK(st::gw_bridge::gwproj_skipped_columns(sheet) == std::vector<std::string>{"Hole"});

    // A workbench project ("app" holds its version number there).
    const fs::path foreign = tmp.path / "foreign.gwproj";
    const std::string original = R"({"app":"0.1.0","format":"gwproj","name":"Mine","objects":[],"version":1})";
    write_text_file(foreign / "project.json", original);
    const auto r = st::gw_bridge::export_datasheet_to_gwproj(sheet, foreign);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().code == st::core::ErrorCode::InvalidArgument);
    const auto bytes = read_raw_file(foreign / "project.json");
    CHECK(std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size()) == original);
    CHECK_FALSE(fs::exists(foreign / "data"));

    const fs::path broken = tmp.path / "broken.gwproj";
    write_text_file(broken / "project.json", "{oops");
    CHECK_FALSE(st::gw_bridge::export_datasheet_to_gwproj(sheet, broken).has_value());

    // The same datasheet may be exported again; a second datasheet may not push it out.
    const fs::path own = tmp.path / "own.gwproj";
    REQUIRE(st::gw_bridge::export_datasheet_to_gwproj(sheet, own, "P").has_value());
    sheet.columns[0].numeric[0] = 9.0;
    REQUIRE(st::gw_bridge::export_datasheet_to_gwproj(sheet, own, "P").has_value());
    CHECK(st::gw_bridge::import_gwproj_datasets(own)->at(0).columns[0].numeric[0] == 9.0);
    Datasheet second("Other");
    second.add_column(Column::make_numeric("v", {1.0}));
    CHECK_FALSE(st::gw_bridge::export_datasheet_to_gwproj(second, own, "P").has_value());
    CHECK(st::gw_bridge::import_gwproj_datasets(own)->size() == 1);

    Datasheet bad("Bad");  // a name that is not UTF-8 is an error, not an exception
    bad.add_column(Column::make_numeric("\xE9", {1.0}));
    CHECK_FALSE(st::gw_bridge::write_gwcol(bad, tmp.path / "bad.gwcol").has_value());
}

TEST_CASE("gwproj version fields beyond 32 bits are not truncated", "[gw_bridge][errors]") {
    TempDir tmp("gwproj_version");
    for (const char* version : {"4294967297", "18446744073709551615"}) {
        INFO(version);
        write_text_file(tmp.path / "project.json",
                        std::string(R"({"format":"gwproj","name":"F","objects":[],"version":)") + version + "}");
        const auto r = st::gw_bridge::inspect_gwproj(tmp.path);
        REQUIRE_FALSE(r.has_value());
        CHECK(r.error().code == st::core::ErrorCode::UnsupportedFormat);
    }
}

TEST_CASE("gwproj import prefers the metadata of a newer sidecar", "[gw_bridge][gwproj]") {
    // Rule of the workbench's persistence.cpp: sidecars are written first, so a revision that
    // differs from the object file's means an interrupted save, and the sidecar's meta wins.
    TempDir tmp("gwproj_sidecar");
    const std::string id = "11111111-1111-4111-8111-111111111111";
    write_text_file(tmp.path / "project.json",
                    R"({"app":"0.1.0","format":"gwproj","name":"S","objects":[")" + id + R"("],"version":1})");
    const auto write_project = [&](int sidecar_revision) {
        write_text_file(tmp.path / "objects" / (id + ".json"),
                        json{{"id", id}, {"kind", "dataset"}, {"name", "D"}, {"revision", 4},
                             {"schema_version", 1},
                             {"payload", {{"roles", {{"x", {0}}}}, {"weights", json::array()}}}}
                            .dump());
        json header{{"rows", 1}, {"dtype", "f64le"},
                    {"columns", json::array({json{{"name", "a"}}, json{{"name", "b"}}})},
                    {"meta", {{"roles", {{"x", {1}}}}}}};
        if (sidecar_revision > 0) header["revision"] = sidecar_revision;
        std::string text = header.dump();
        std::string file("GWCOL\0\1\0", 8);
        for (unsigned i = 0; i < 8; ++i) file.push_back(static_cast<char>((text.size() >> (8U * i)) & 0xFFU));
        file += text;
        file.resize((file.size() + 7) / 8 * 8, '\0');
        file.append(16, '\0');  // two columns of one zero each
        write_text_file(tmp.path / "data" / (id + ".gwcol"), file);
    };
    const auto x_column = [&] {
        const auto r = st::gw_bridge::import_gwproj_datasets(tmp.path);
        REQUIRE(r.has_value());
        return r->at(0).columns[0].role == ColumnRole::X ? 0 : 1;
    };
    write_project(4);
    CHECK(x_column() == 0);
    write_project(5);
    CHECK(x_column() == 1);
    CHECK(st::gw_bridge::import_gwproj_datasets(tmp.path)->at(0).rev == 5);
    write_project(3);  // after an undo the newer sidecar has the lower number
    CHECK(x_column() == 1);
    write_project(0);
    CHECK(x_column() == 0);
}
