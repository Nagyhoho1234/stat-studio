// Import/export edge cases: encodings, blanks, decimal commas, malformed files, atomic saves.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/io/tabular_io.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using Catch::Approx;
using st::core::ErrorCode;
using st::io::ImportOptions;
using st::io::parse_delimited_text;
using st::io::TextEncoding;
using st::model::Column;
using st::model::ColumnType;
namespace fs = std::filesystem;
using Texts = std::vector<std::string>;

struct TempDir {
    fs::path path;
    TempDir() : path(fs::temp_directory_path() / ("st_io_import_" + std::to_string(std::random_device{}()))) {
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    [[nodiscard]] fs::path put(const fs::path& name, std::string_view bytes) const {
        std::ofstream(path / name, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        return path / name;
    }
    [[nodiscard]] std::size_t file_count() const {
        return static_cast<std::size_t>(std::distance(fs::directory_iterator(path), fs::directory_iterator{}));
    }
};

[[maybe_unused]] std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

st::model::Datasheet parse(std::string_view text, char delimiter = 0) {
    auto r = parse_delimited_text(text, "t", delimiter);
    INFO((r ? std::string{} : r.error().message));
    REQUIRE(r.has_value());
    return std::move(*r);
}

std::string utf16le(std::u16string_view s) {
    std::string out;
    for (char16_t c : s) {
        out.push_back(static_cast<char>(c & 0xFF));
        out.push_back(static_cast<char>(c >> 8));
    }
    return out;
}

const std::string kMeres = "m\xC3\xA9r\xC5\x91";  // "merő" with accents, in UTF-8

}  // namespace

TEST_CASE("Import decodes legacy and UTF-16 text", "[io][encoding]") {
    TempDir tmp;
    // Python: 'mérő,érték\nőű,1\n'.encode('cp1250')
    const std::string cp1250 = "m\xE9r\xF5,\xE9rt\xE9k\n\xF5\xFB,1\n";
    const auto sheet = st::io::read_csv(tmp.put("a.csv", cp1250));
    REQUIRE(sheet.has_value());
    CHECK(sheet->columns[0].name == kMeres);
    CHECK(sheet->columns[1].name == "\xC3\xA9rt\xC3\xA9k");
    CHECK(sheet->columns[0].text[0] == "\xC5\x91\xC5\xB1");

    ImportOptions western;
    western.encoding = TextEncoding::Windows1252;  // the same byte is o-tilde there
    const auto other = st::io::read_csv(tmp.put("b.csv", cp1250), western);
    REQUIRE(other.has_value());
    CHECK(other->columns[0].name == "m\xC3\xA9r\xC3\xB5");

    ImportOptions strict;
    strict.encoding = TextEncoding::Utf8;
    CHECK_FALSE(st::io::read_csv(tmp.put("c.csv", cp1250), strict).has_value());

    const std::u16string wide = u"m\u00E9r\u0151\tx\n\U0001F600\t2\n";
    const auto le = st::io::read_csv(tmp.put("d.txt", "\xFF\xFE" + utf16le(wide)));
    REQUIRE(le.has_value());
    CHECK(le->columns[0].name == kMeres);
    CHECK(le->columns[0].text[0] == "\xF0\x9F\x98\x80");
    CHECK(le->columns[1].numeric[0] == 2.0);

    const fs::path no_bom = tmp.put("e.txt", utf16le(wide));
    CHECK_FALSE(st::io::read_csv(no_bom).has_value());  // zero bytes: not taken for text
    ImportOptions utf16;
    utf16.encoding = *st::io::parse_text_encoding("UTF-16");
    CHECK(st::io::read_csv(no_bom, utf16)->columns[0].name == kMeres);

    const auto dat = st::io::read_geoeas(tmp.put("f.dat", "t\n1\n\xE9rt\xE9k\n5\n"));
    REQUIRE(dat.has_value());
    CHECK(dat->columns[0].name == "\xC3\xA9rt\xC3\xA9k");
    CHECK_FALSE(st::io::parse_text_encoding("klingon").has_value());
}

TEST_CASE("Paths outside the ANSI code page work and are reported in UTF-8", "[io][encoding]") {
    TempDir tmp;
    const fs::path file = tmp.path / fs::path(u8"m\u00E9r\u0151_\u65E5.csv");
    st::model::Datasheet sh("s");
    sh.add_column(Column::make_numeric("x", {1, 2}));
    REQUIRE(st::io::write_csv(sh, file).has_value());
    const auto back = st::io::read_csv(file);
    REQUIRE(back.has_value());
    CHECK(back->name == kMeres + "_\xE6\x97\xA5");
    CHECK(back->source_path.ends_with("\xE6\x97\xA5.csv"));
    const auto missing = st::io::read_csv(tmp.path / fs::path(u8"\u65E5.csv"));
    REQUIRE_FALSE(missing.has_value());
    CHECK(missing.error().message.find("\xE6\x97\xA5.csv") != std::string::npos);
}

TEST_CASE("One-column files keep missing rows", "[io][csv]") {
    const auto v = parse("v\n1\n\n3\n\"\"\n5\n\n\n").columns[0].numeric;
    REQUIRE(v.size() == 5);
    CHECK(v[0] == 1.0);
    CHECK(std::isnan(v[1]));
    CHECK(v[2] == 3.0);
    CHECK(std::isnan(v[3]));
    CHECK(v[4] == 5.0);
    CHECK(parse("a,b\n1,2\n\n3,4\n").row_count() == 2);  // blank lines are no rows here

    TempDir tmp;
    st::model::Datasheet sh("s");
    sh.add_column(Column::make_numeric("x", {1, std::numeric_limits<double>::quiet_NaN(), 3,
                                              std::numeric_limits<double>::quiet_NaN()}));
    REQUIRE(st::io::write_csv(sh, tmp.path / "one.csv").has_value());
    const auto back = st::io::read_csv(tmp.path / "one.csv");
    REQUIRE(back.has_value());
    REQUIRE(back->row_count() == 4);
    CHECK(back->columns[0].numeric[2] == 3.0);
    CHECK(std::isnan(back->columns[0].numeric[3]));
}

TEST_CASE("Decimal commas are read when the delimiter is not a comma", "[io][csv]") {
    const auto semi = parse("v;w;z\n1,5;2,25;1\n-3;NA;1,234\n");
    REQUIRE(semi.columns[0].type == ColumnType::Numeric);
    CHECK(semi.columns[0].numeric == std::vector<double>{1.5, -3.0});
    CHECK(semi.columns[1].numeric[0] == 2.25);
    CHECK(std::isnan(semi.columns[1].numeric[1]));
    CHECK(semi.columns[2].numeric[1] == 1.234);

    // Mixed signs, two commas and a comma-delimited file stay text.
    CHECK(parse("v;w\n1,5;1,2,3\n2.5;1\n").columns[0].type == ColumnType::Text);
    CHECK(parse("v;w\n1,5;1,2,3\n2;1\n").columns[1].type == ColumnType::Text);
    CHECK(parse("v,w\n\"1,5\",2\n").columns[0].type == ColumnType::Text);

    // Tab-delimited "1,234" is ambiguous unless another column shows a decimal comma.
    std::vector<std::string> notes;
    ImportOptions opt;
    opt.notes = &notes;
    const auto ambiguous = parse_delimited_text("v\tw\n1,234\t1\n5,678\t2\n", "t", opt);
    REQUIRE(ambiguous.has_value());
    CHECK(ambiguous->columns[0].type == ColumnType::Text);
    REQUIRE(notes.size() == 1);
    CHECK(notes[0].find("'v'") != std::string::npos);
    CHECK(parse("v\tw\n1,234\t1,5\n5,678\t2\n").columns[0].numeric == std::vector<double>{1.234, 5.678});
}

TEST_CASE("Missing tokens, infinities and codes", "[io][csv]") {
    const auto g = parse("g,h\na,1\nb,2\n,3\nNA,4\n\"NA\",5\n#N/A,#N/A\n");
    CHECK(g.columns[0].text == Texts{"a", "b", "", "", "NA", ""});
    REQUIRE(g.columns[1].type == ColumnType::Numeric);
    CHECK(std::isnan(g.columns[1].numeric[5]));

    // One infinite cell must not turn the column into text.
    std::vector<std::string> notes;
    ImportOptions opt;
    opt.notes = &notes;
    const auto inf = parse_delimited_text("a,b\n1,1\ninf,2\n-Infinity,3\n1e999,4\n5,5\n", "t", opt);
    REQUIRE(inf.has_value());
    REQUIRE(inf->columns[0].type == ColumnType::Numeric);
    CHECK(inf->columns[0].finite_values() == std::vector<double>{1.0, 5.0});
    REQUIRE(notes.size() == 1);
    CHECK(notes[0].find("3 infinite") != std::string::npos);

    const auto zip = parse("zip,n\n00123,0\n10115,0.5\n");
    CHECK(zip.columns[0].text == Texts{"00123", "10115"});
    CHECK(zip.columns[1].type == ColumnType::Numeric);

    TempDir tmp;  // a category called "NA" survives export and import
    st::model::Datasheet sh("s");
    sh.add_column(Column::make_text("c", {"NA", "", "x"}));
    sh.add_column(Column::make_numeric("n", {1, 2, 3}));
    REQUIRE(st::io::write_csv(sh, tmp.path / "na.csv").has_value());
    CHECK(st::io::read_csv(tmp.path / "na.csv")->columns[0].text == Texts{"NA", "", "x"});
    REQUIRE(st::io::write_geoeas(sh, tmp.path / "na.dat").has_value());
    CHECK(st::io::read_geoeas(tmp.path / "na.dat")->columns[0].text == Texts{"NA", "", "x"});
}

TEST_CASE("Quotes: blanks around them, embedded newlines, unterminated", "[io][csv]") {
    const auto s = parse("a,b\n1, \"x,y\" \n2,\"l1\nl2\"\n3,5\" pipe\n");
    REQUIRE(s.col_count() == 2);
    CHECK(s.columns[1].text == Texts{"x,y", "l1\nl2", "5\" pipe"});

    const auto bad = parse_delimited_text("a,b\n1,2\n\"3,4\n5,6\n", "t");
    REQUIRE_FALSE(bad.has_value());
    CHECK(bad.error().code == ErrorCode::ParseError);
    CHECK(bad.error().message.find("line 3") != std::string::npos);
}

TEST_CASE("Malformed tables are refused before they use up memory", "[io][robust]") {
    std::string wide = "a,b\n" + std::string(20000, ',') + "\n";
    CHECK_FALSE(parse_delimited_text(wide, "t").has_value());
    std::string ragged = "a,b\n" + std::string(8000, ',') + "\n";
    for (int i = 0; i < 5000; ++i) ragged += "1,2\n";
    const auto r = parse_delimited_text(ragged, "t");
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().message.find("data row 1") != std::string::npos);

    std::string same = "x";
    for (int i = 1; i < 10000; ++i) same += ",x";
    const auto dup = parse(same + "\n1\n");  // quadratic before
    CHECK(dup.columns[9999].name == "x_10000");

    TempDir tmp;
    for (const char* count : {"18446744073709551614", "18446744073709551615", "5"}) {
        INFO(count);
        const auto g = st::io::read_geoeas(tmp.put("g.dat", std::string("t\n") + count + "\nx\n1\n"));
        REQUIRE_FALSE(g.has_value());
        CHECK(g.error().code == ErrorCode::ParseError);
    }
}

TEST_CASE("Projects round-trip and saves are atomic", "[io][project]") {
    TempDir tmp;
    st::model::Session s;
    s.name = "P";
    s.databook.sheet(1).add_column(Column::make_numeric("x", {0.1, std::numeric_limits<double>::quiet_NaN(), 1e-300}));
    s.databook.sheet(1).add_column(Column::make_text("t", {"a\nb", "", kMeres}));
    s.databook.set_active_sheet(1);
    const fs::path file = tmp.path / fs::path(u8"m\u00E9r\u00E9s.stproj");
    REQUIRE(st::io::save_project(s, file).has_value());
    REQUIRE(st::io::save_project(s, file).has_value());  // overwriting works
    CHECK(tmp.file_count() == 1);                          // no temporary file left
    const auto back = st::io::load_project(file);
    REQUIRE(back.has_value());
    CHECK(back->databook.active_sheet_index() == 1);
    CHECK(back->databook.sheet(1).columns[0].numeric[0] == 0.1);
    CHECK(back->databook.sheet(1).columns[0].numeric[2] == 1e-300);
    CHECK(back->databook.sheet(1).columns[1].text == Texts{"a\nb", "", kMeres});

    // Text that is not UTF-8 must neither throw nor block saving.
    s.databook.sheet(1).add_column(Column::make_text("bad", {"\xE9", "", ""}));
    REQUIRE(st::io::save_project(s, file).has_value());
    REQUIRE(st::io::load_project(file).has_value());

    // A target that cannot be replaced: error, and nothing left behind.
    const fs::path blocked = tmp.path / "dir.stproj";
    fs::create_directories(blocked / "inside");
    const auto fail = st::io::save_project(s, blocked);
    REQUIRE_FALSE(fail.has_value());
    CHECK(fail.error().code == ErrorCode::IoError);
    CHECK(fs::exists(blocked / "inside"));
    CHECK(tmp.file_count() == 2);
    CHECK_FALSE(st::io::write_csv(s.databook.sheet(1), tmp.path / "no" / "such" / "dir.csv").has_value());
}

#ifdef _WIN32
TEST_CASE("A failed save keeps the previous file", "[io][project]") {
    TempDir tmp;
    const fs::path file = tmp.put("p.stproj", "previous contents");
    {
        const std::ifstream reader(file, std::ios::binary);  // open without delete sharing: replacing fails
        REQUIRE(reader.good());
        CHECK_FALSE(st::io::save_project(st::model::Session{}, file).has_value());
    }
    CHECK(slurp(file) == "previous contents");
    CHECK(tmp.file_count() == 1);
}
#endif

TEST_CASE("Damaged or foreign project files are errors, not exceptions", "[io][project]") {
    TempDir tmp;
    const auto code_of = [&](std::string_view json) {
        const auto r = st::io::load_project(tmp.put("x.stproj", json));
        INFO(json);
        REQUIRE_FALSE(r.has_value());
        return r.error().code;
    };
    const std::string head = R"({"format":"statstudio.project.v1",)";
    CHECK(code_of(head + R"("name":5})") == ErrorCode::ParseError);
    CHECK(code_of(head + R"("sheets":[{"index":0,"rev":"x"}]})") == ErrorCode::ParseError);
    CHECK(code_of(head + R"("sheets":[{"index":0,"columns":[{"name":"a","type":77}]}]})") == ErrorCode::ParseError);
    CHECK(code_of(head + R"("statlog":[1]})") == ErrorCode::ParseError);
    CHECK(code_of("{broken") == ErrorCode::ParseError);
    CHECK(code_of(R"({"name":"some-package","version":"1.0.0"})") == ErrorCode::UnsupportedFormat);
    CHECK(code_of(R"({"format":"statstudio.project.v2"})") == ErrorCode::UnsupportedFormat);
    CHECK(code_of("[]") == ErrorCode::UnsupportedFormat);
}
