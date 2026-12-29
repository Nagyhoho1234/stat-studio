// =============================================================================
//  functions_spec.cpp - functions of "STATGRAPHICS Operators.md"
// =============================================================================

#include "value.hpp"

#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"

#include <array>
#include <charconv>
#include <numbers>
#include <unordered_map>

namespace st::expr::detail {

double percentile_of_sorted(const std::vector<double>& sorted, double q) {
    const std::size_t n = sorted.size();
    if (n == 0 || !(q >= 0.0 && q <= 1.0)) return qnan();
    const double nq = static_cast<double>(n) * q;
    const double nearest = std::round(nq);
    if (std::abs(nq - nearest) <= 1e-9 * std::max(1.0, nq)) {
        const auto j = static_cast<std::size_t>(nearest);
        if (j == 0) return sorted.front();
        if (j >= n) return sorted.back();
        return 0.5 * (sorted[j - 1] + sorted[j]);
    }
    const auto j = static_cast<std::size_t>(std::floor(1.0 + nq));
    return sorted[std::min(j, n) - 1];
}

namespace {

// SplitMix64 finaliser.
[[nodiscard]] std::uint64_t mix_bits(std::uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

}  // namespace

RandomSource::RandomSource(std::uint64_t preference_seed, std::string_view expr) {
    if (preference_seed == 0) return;
    base_ = mix_bits(preference_seed);
    for (const char ch : expr) base_ = mix_bits(base_ ^ static_cast<unsigned char>(ch));
    if (base_ == 0) base_ = 1;
}

std::mt19937_64 RandomSource::next(std::optional<double> seed) {
    ++calls_;
    if (seed) return std::mt19937_64{static_cast<std::uint64_t>(*seed)};
    if (base_ != 0) return std::mt19937_64{mix_bits(base_ + calls_)};
    std::random_device rd;
    return std::mt19937_64{(static_cast<std::uint64_t>(rd()) << 32) ^ rd()};
}

st::core::Result<std::optional<double>> optional_seed(
    const std::vector<Value>& args, std::size_t index, std::string_view fn) {
    if (args.size() <= index) return std::optional<double>{};
    auto seed = require_scalar_num(args[index], std::string(fn) + " seed");
    if (!seed) return seed.error();
    if (!st::core::is_finite_data(*seed) || *seed < 0.0 || *seed > 9007199254740992.0 ||
        *seed != std::floor(*seed)) {
        return arg_err(std::string(fn) + " seed must be a non-negative whole number");
    }
    return std::optional<double>{*seed};
}

namespace {

using st::core::Result;
using Args = std::vector<Value>;
using Handler = Result<Value> (*)(const std::string& fn, const Args& args);

// ---- Generic helpers --------------------------------------------------------

template <typename Fn>
[[nodiscard]] Result<Value> unary(const std::string& fn, const Args& args, Fn&& f) {
    if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
    return apply_unary_num(args[0], fn, std::forward<Fn>(f));
}

// Elementwise numeric function of all arguments (scalars are broadcast).
template <typename Fn>
[[nodiscard]] Result<Value> elementwise(const std::string& fn, const Args& args, Fn&& f) {
    for (const auto& a : args) {
        if (a.kind != Value::Kind::Numeric) {
            return arg_err("Function " + fn + " requires numeric arguments");
        }
    }
    auto shape = broadcast_shape_many(args, fn);
    if (!shape) return shape.error();
    const auto [len, is_sc] = *shape;
    std::vector<double> out(len, qnan());
    std::vector<double> row(args.size());
    for (std::size_t i = 0; i < len; ++i) {
        bool complete = true;
        for (std::size_t k = 0; k < args.size(); ++k) {
            row[k] = args[k].num_at(i);
            if (is_missing(row[k])) complete = false;
        }
        if (complete) out[i] = sanitize_finite(f(row));
    }
    return is_sc ? Value::make_scalar_num(out[0]) : Value::make_vec_num(std::move(out));
}

// Statistic of the finite values of one numeric argument.
template <typename Fn>
[[nodiscard]] Result<Value> summary(const std::string& fn, const Args& args, Fn&& f) {
    if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
    if (args[0].kind != Value::Kind::Numeric) {
        return arg_err("Function " + fn + " requires a numeric argument");
    }
    const auto vals = finite_of(args[0]);
    return Value::make_scalar_num(vals.empty() ? qnan() : sanitize_finite(f(vals)));
}

// Values of `x` at the given 0-based rows; an index past the end gives a missing value.
[[nodiscard]] Value pick_rows(const Value& x, const std::vector<std::size_t>& rows) {
    if (x.kind == Value::Kind::Text) {
        std::vector<std::string> out;
        out.reserve(rows.size());
        for (std::size_t r : rows) out.push_back(r < x.text.size() ? x.text[r] : std::string{});
        return Value::make_vec_text(std::move(out));
    }
    std::vector<double> out;
    out.reserve(rows.size());
    for (std::size_t r : rows) out.push_back(r < x.num.size() ? x.num[r] : qnan());
    Value v = Value::make_vec_num(std::move(out));
    v.is_datetime = x.is_datetime;
    return v;
}

[[nodiscard]] bool missing_at(const Value& x, std::size_t i) {
    return x.kind == Value::Kind::Text ? x.text_at(i).empty() : is_missing(x.num_at(i));
}

template <typename Fn>
[[nodiscard]] Result<Value> map_text(const std::string& fn, const Value& x, Fn&& f) {
    if (x.kind != Value::Kind::Text) return arg_err("Function " + fn + " requires a character column");
    std::vector<std::string> out;
    out.reserve(x.text.size());
    for (const auto& s : x.text) out.push_back(f(s));
    if (x.is_scalar) return Value::make_scalar_text(out.empty() ? std::string{} : std::move(out[0]));
    return Value::make_vec_text(std::move(out));
}

template <typename Fn>
[[nodiscard]] Result<Value> text_to_num(const std::string& fn, const Value& x, Fn&& f) {
    if (x.kind != Value::Kind::Text) return arg_err("Function " + fn + " requires a character column");
    std::vector<double> out;
    out.reserve(x.text.size());
    for (const auto& s : x.text) out.push_back(f(s));
    if (x.is_scalar) return Value::make_scalar_num(out.empty() ? qnan() : out[0]);
    return Value::make_vec_num(std::move(out));
}

// ---- UTF-8 text -------------------------------------------------------------

[[nodiscard]] std::vector<std::string_view> split_chars(std::string_view s) {
    std::vector<std::string_view> out;
    std::size_t i = 0;
    while (i < s.size()) {
        std::size_t j = i + 1;
        while (j < s.size() && (static_cast<unsigned char>(s[j]) & 0xC0U) == 0x80U) ++j;
        out.push_back(s.substr(i, j - i));
        i = j;
    }
    return out;
}

// Case mapping for ASCII, Latin-1, Latin Extended-A, Greek and Cyrillic. All of
// these are one- or two-byte sequences; other characters are left unchanged.
[[nodiscard]] unsigned map_case(unsigned c, bool upper) noexcept {
    const auto shift = [&](unsigned up_first, unsigned up_last, unsigned dist) {
        if (upper && c >= up_first + dist && c <= up_last + dist) return c - dist;
        if (!upper && c >= up_first && c <= up_last) return c + dist;
        return c;
    };
    if (c < 0x80) return shift('A', 'Z', 32);
    if (c >= 0xC0 && c <= 0xFE && c != 0xD7 && c != 0xF7) return shift(0xC0, 0xDE, 32);
    if (c == 0xFF && upper) return 0x178;
    if (c == 0x178 && !upper) return 0xFF;
    const bool even_upper = (c >= 0x100 && c <= 0x137 && c != 0x130 && c != 0x131) ||
                            (c >= 0x14A && c <= 0x177);
    const bool odd_upper = (c >= 0x139 && c <= 0x148) || (c >= 0x179 && c <= 0x17E);
    if (even_upper) return upper ? (c & ~1U) : (c | 1U);
    if (odd_upper) return upper ? ((c - 1U) | 1U) : ((c + 1U) & ~1U);
    if (c >= 0x391 && c <= 0x3C9 && c != 0x3C2) return shift(0x391, 0x3A9, 32);
    if (c >= 0x410 && c <= 0x44F) return shift(0x410, 0x42F, 32);
    if ((c >= 0x400 && c <= 0x40F) || (c >= 0x450 && c <= 0x45F)) return shift(0x400, 0x40F, 80);
    return c;
}

void append_cased(std::string& out, std::string_view ch, bool upper) {
    if (ch.size() == 1) {
        const auto u = static_cast<unsigned char>(ch[0]);
        out.push_back(u < 0x80 ? static_cast<char>(map_case(u, upper)) : ch[0]);
    } else if (ch.size() == 2) {
        const unsigned c = ((static_cast<unsigned char>(ch[0]) & 0x1FU) << 6U) |
                           (static_cast<unsigned char>(ch[1]) & 0x3FU);
        const unsigned m = map_case(c, upper);
        out.push_back(static_cast<char>(0xC0U | (m >> 6U)));
        out.push_back(static_cast<char>(0x80U | (m & 0x3FU)));
    } else {
        out.append(ch);
    }
}

[[nodiscard]] std::string change_case(std::string_view s, bool upper) {
    std::string out;
    out.reserve(s.size());
    for (auto ch : split_chars(s)) append_cased(out, ch, upper);
    return out;
}

[[nodiscard]] bool is_blank_char(char c) noexcept { return c == ' ' || c == '\t'; }

[[nodiscard]] std::string_view trim_blanks(std::string_view s) noexcept {
    while (!s.empty() && is_blank_char(s.front())) s.remove_prefix(1);
    while (!s.empty() && is_blank_char(s.back())) s.remove_suffix(1);
    return s;
}

// ---- Dates ------------------------------------------------------------------

struct DateParts {
    bool has_date{false};
    bool has_day{false};
    bool has_time{false};
    int year{0};
    int month{0};
    int quarter{0};
    int day{0};
    int hour{0};
    int minute{0};
    int second{0};
};

[[nodiscard]] bool is_leap(int y) noexcept { return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0; }

[[nodiscard]] int days_in_month(int y, int m) noexcept {
    constexpr std::array<int, 12> days{31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    return m == 2 && is_leap(y) ? 29 : days[static_cast<std::size_t>(m - 1)];
}

// Days since 1970-01-01 (proleptic Gregorian calendar).
[[nodiscard]] std::int64_t days_from_civil(int y, int m, int d) noexcept {
    const std::int64_t yy = static_cast<std::int64_t>(y) - (m <= 2 ? 1 : 0);
    const std::int64_t era = (yy >= 0 ? yy : yy - 399) / 400;
    const std::int64_t yoe = yy - era * 400;
    const std::int64_t doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const std::int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + doe - 719468;
}

void civil_from_days(std::int64_t z, int& y, int& m, int& d) noexcept {
    z += 719468;
    const std::int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    const std::int64_t doe = z - era * 146097;
    const std::int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const std::int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const std::int64_t mp = (5 * doy + 2) / 153;
    d = static_cast<int>(doy - (153 * mp + 2) / 5 + 1);
    m = static_cast<int>(mp < 10 ? mp + 3 : mp - 9);
    y = static_cast<int>(yoe + era * 400 + (m <= 2 ? 1 : 0));
}

struct NumberField {
    int value{0};
    std::size_t digits{0};
};

// Split "4/15/16" or "2016-04-15" into its numbers; false if anything else is found.
[[nodiscard]] bool split_numbers(std::string_view s, std::string_view seps,
                                 std::vector<NumberField>& out) {
    out.clear();
    std::size_t i = 0;
    while (i < s.size()) {
        std::size_t j = i;
        while (j < s.size() && s[j] >= '0' && s[j] <= '9') ++j;
        if (j == i || j - i > 4) return false;
        NumberField f;
        f.digits = j - i;
        std::from_chars(s.data() + i, s.data() + j, f.value);
        out.push_back(f);
        if (j == s.size()) return true;
        if (seps.find(s[j]) == std::string_view::npos) return false;
        i = j + 1;
    }
    return true;  // a trailing separator is allowed ("2016.04.15.")
}

// Two-digit years cover 1950-2049; the operators count days from 1/1/50.
[[nodiscard]] int full_year(const NumberField& f) noexcept {
    if (f.digits > 2) return f.value;
    return f.value >= 50 ? 1900 + f.value : 2000 + f.value;
}

[[nodiscard]] bool parse_time(std::string_view s, DateParts& p) {
    int shift = -1;  // 0 = AM, 12 = PM
    if (s.size() > 2) {
        const std::string tail = to_upper_ascii(s.substr(s.size() - 2));
        if (tail == "AM" || tail == "PM") {
            shift = tail == "PM" ? 12 : 0;
            s = trim_blanks(s.substr(0, s.size() - 2));
        }
    }
    if (const auto dot = s.find('.'); dot != std::string_view::npos) s = s.substr(0, dot);
    std::vector<NumberField> f;
    if (s.empty() || s.back() == ':' || !split_numbers(s, ":", f)) return false;
    if (f.size() != 2 && f.size() != 3) return false;
    int hour = f[0].value;
    if (shift >= 0) {
        if (hour < 1 || hour > 12) return false;
        hour = hour % 12 + shift;
    }
    const int second = f.size() == 3 ? f[2].value : 0;
    if (hour > 23 || f[1].value > 59 || second > 59) return false;
    p.has_time = true;
    p.hour = hour;
    p.minute = f[1].value;
    p.second = second;
    return true;
}

// Dates are month/day/year, as in the operator documentation, or year first
// (ISO, also with '.' or '/'); months are month/year or year-month; quarters Q1/16.
[[nodiscard]] bool parse_date(std::string_view s, DateParts& p) {
    if (s.empty()) return false;
    std::vector<NumberField> f;
    if (s.front() == 'Q' || s.front() == 'q') {
        if (!split_numbers(s.substr(1), "/- ", f) || f.size() != 2) return false;
        if (f[0].value < 1 || f[0].value > 4) return false;
        p.quarter = f[0].value;
        p.year = full_year(f[1]);
        p.has_date = true;
        return true;
    }
    if (!split_numbers(s, "/-.", f)) return false;
    int year = 0;
    int month = 0;
    int day = 0;
    if (f.size() == 3) {
        if (f[0].digits == 4) {
            year = f[0].value; month = f[1].value; day = f[2].value;
        } else {
            month = f[0].value; day = f[1].value; year = full_year(f[2]);
        }
    } else if (f.size() == 2) {
        if (f[0].digits == 4) {
            year = f[0].value; month = f[1].value;
        } else {
            month = f[0].value; year = full_year(f[1]);
        }
    } else {
        return false;
    }
    if (month < 1 || month > 12) return false;
    if (f.size() == 3 && (day < 1 || day > days_in_month(year, month))) return false;
    p.has_date = true;
    p.has_day = f.size() == 3;
    p.year = year;
    p.month = month;
    p.quarter = (month - 1) / 3 + 1;
    p.day = day;
    return true;
}

[[nodiscard]] std::optional<DateParts> parse_datetime_text(std::string_view text) {
    const std::string_view s = trim_blanks(text);
    if (s.empty()) return std::nullopt;
    DateParts p;
    const std::size_t colon = s.find(':');
    if (colon == std::string_view::npos) {
        return parse_date(s, p) ? std::optional<DateParts>{p} : std::nullopt;
    }
    const std::size_t split = s.substr(0, colon).find_last_of(" T");
    if (split == std::string_view::npos) {
        return parse_time(s, p) ? std::optional<DateParts>{p} : std::nullopt;
    }
    std::string_view time = s.substr(split + 1);
    if (!time.empty() && time.back() == 'Z') time.remove_suffix(1);
    if (!parse_date(trim_blanks(s.substr(0, split)), p) || !parse_time(time, p)) return std::nullopt;
    return p;
}

[[nodiscard]] std::optional<DateParts> parts_from_epoch(double epoch) {
    if (!st::core::is_finite_data(epoch) || std::abs(epoch) > 1e14) return std::nullopt;
    const double day = std::floor(epoch / 86400.0);
    const auto secs = static_cast<int>(std::floor(epoch - day * 86400.0));
    DateParts p;
    p.has_date = p.has_day = p.has_time = true;
    civil_from_days(static_cast<std::int64_t>(day), p.year, p.month, p.day);
    p.quarter = (p.month - 1) / 3 + 1;
    p.hour = secs / 3600;
    p.minute = secs / 60 % 60;
    p.second = secs % 60;
    return p;
}

[[nodiscard]] double date_field(const std::string& fn, const DateParts& p) {
    const auto when = [](bool ok, double v) { return ok ? v : qnan(); };
    if (fn == "YEAR") return when(p.has_date, p.year);
    if (fn == "QUARTER") return when(p.has_date, p.quarter);
    if (fn == "MONTH") return when(p.has_date && p.month > 0, p.month);
    if (fn == "DAY" || fn == "DAYOFMONTH") return when(p.has_day, p.day);
    if (fn == "HOUR") return when(p.has_time, p.hour);
    if (fn == "MINUTE") return when(p.has_time, p.minute);
    if (fn == "SECOND") return when(p.has_time, p.second);
    if (!p.has_date) return qnan();
    if (fn == "DATENUM" && !p.has_day) {
        return when(p.month > 0, (p.year - 1950) * 12.0 + p.month);
    }
    if (!p.has_day) return qnan();
    const std::int64_t days = days_from_civil(p.year, p.month, p.day);
    if (fn == "DATENUM") return static_cast<double>(days - days_from_civil(1950, 1, 1) + 1);
    if (fn == "DAYOFYEAR") return static_cast<double>(days - days_from_civil(p.year, 1, 1) + 1);
    // DAYOFWEEK: Sunday = 1. 1970-01-01 was a Thursday (5).
    return static_cast<double>(((days + 4) % 7 + 7) % 7 + 1);
}

[[nodiscard]] Result<Value> fn_date(const std::string& fn, const Args& args) {
    if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
    const Value& x = args[0];
    if (x.kind == Value::Kind::Numeric) {
        if (!x.is_datetime) {
            return arg_err("Function " + fn + " requires a column of dates or times, not plain numbers");
        }
        return apply_unary_num(x, fn, [&](double e) {
            const auto p = parts_from_epoch(e);
            return p ? date_field(fn, *p) : qnan();
        });
    }
    std::size_t present = 0;
    std::size_t parsed = 0;
    auto out = text_to_num(fn, x, [&](const std::string& s) {
        if (s.empty()) return qnan();
        ++present;
        const auto p = parse_datetime_text(s);
        if (!p) return qnan();
        ++parsed;
        return date_field(fn, *p);
    });
    if (present > 0 && parsed == 0) {
        return arg_err("Function " + fn + ": no value could be read as a date or time "
                       "(expected month/day/year, year-month-day or h:mm:ss)");
    }
    return out;
}

// ---- Trigonometry -----------------------------------------------------------

struct TrigSpec {
    char fn;       // 'S', 'C' or 'T'
    bool inverse;
    double full;   // units per full turn (360 or 400); 0 = radians
};

[[nodiscard]] double trig(const TrigSpec& t, double x) {
    constexpr double two_pi = 2.0 * std::numbers::pi;
    if (t.inverse) {
        if (t.fn != 'T' && (x < -1.0 || x > 1.0)) return qnan();
        const double r = t.fn == 'S' ? std::asin(x) : t.fn == 'C' ? std::acos(x) : std::atan(x);
        return t.full > 0.0 ? r / two_pi * t.full : r;
    }
    double sn = 0.0;
    double cs = 0.0;
    if (t.full > 0.0) {
        // Reduce exactly, so that whole quarter turns give exact 0 and +/-1.
        const double r = std::fmod(x, t.full);
        const double quarters = r / (t.full / 4.0);
        if (quarters == std::floor(quarters)) {
            constexpr std::array<double, 4> s{0.0, 1.0, 0.0, -1.0};
            const auto q = static_cast<std::size_t>((static_cast<int>(quarters) + 4) % 4);
            sn = s[q];
            cs = s[(q + 1) % 4];
        } else {
            sn = std::sin(r / t.full * two_pi);
            cs = std::cos(r / t.full * two_pi);
        }
    } else {
        sn = std::sin(x);
        cs = std::cos(x);
    }
    if (t.fn == 'S') return sn;
    if (t.fn == 'C') return cs;
    return cs == 0.0 ? qnan() : sn / cs;
}

[[nodiscard]] std::optional<TrigSpec> trig_spec(const std::string& fn) {
    TrigSpec t{'S', false, 360.0};
    std::string_view s = fn;
    if (s.starts_with('A')) {
        t.inverse = true;
        s.remove_prefix(1);
    }
    if (s.starts_with("SIN")) t.fn = 'S';
    else if (s.starts_with("COS")) t.fn = 'C';
    else if (s.starts_with("TAN")) t.fn = 'T';
    else return std::nullopt;
    s.remove_prefix(3);
    if (s.empty()) return t;
    if (s == "R") t.full = 0.0;
    else if (s == "G") t.full = 400.0;
    else if (s != "D" || t.inverse) return std::nullopt;
    return t;
}

// ---- Transformations --------------------------------------------------------

[[nodiscard]] double factorial(double x) {
    if (x < 0.0 || x != std::floor(x) || x > 170.0) return qnan();
    double f = 1.0;
    for (double k = 2.0; k <= x; k += 1.0) f *= k;
    return f;
}

[[nodiscard]] double gamma_fn(double x) {
    if (x <= 0.0 && x == std::floor(x)) return qnan();
    if (x == std::floor(x) && x <= 171.0) return factorial(x - 1.0);
    return std::tgamma(x);
}

// Spec example BOXCOX(10,2,0,15) = 4.3, i.e. 1 + (y^p - 1) / (p g^(p-1)).
[[nodiscard]] double box_cox(const std::vector<double>& a) {
    const double y = a[0] + a[2];
    const double p = a[1];
    const double g = a[3];
    if (y <= 0.0 || g <= 0.0) return qnan();
    if (p == 0.0) return g * std::log(y);
    return 1.0 + (std::pow(y, p) - 1.0) / (p * std::pow(g, p - 1.0));
}

[[nodiscard]] double inv_box_cox(const std::vector<double>& a) {
    const double p = a[1];
    const double g = a[3];
    if (g <= 0.0) return qnan();
    if (p == 0.0) return std::exp(a[0] / g) - a[2];
    const double base = (a[0] - 1.0) * p * std::pow(g, p - 1.0) + 1.0;
    return base <= 0.0 ? qnan() : std::pow(base, 1.0 / p) - a[2];
}

// LOGIT(p, eps) / PROBIT(p, eps): eps replaces exact zeros, 1 - eps exact ones.
[[nodiscard]] double adjusted_proportion(const std::vector<double>& a) {
    double p = a[0];
    if (a.size() == 2) {
        if (!(a[1] > 0.0 && a[1] < 1.0)) return qnan();
        if (p == 0.0) p = a[1];
        if (p == 1.0) p = 1.0 - a[1];
    }
    return p > 0.0 && p < 1.0 ? p : qnan();
}

[[nodiscard]] Result<Value> fn_logit(const std::string& fn, const Args& args) {
    if (auto ok = check_argc(fn, args, 1, 2); !ok) return ok.error();
    const bool logit = fn == "LOGIT";
    return elementwise(fn, args, [logit](const std::vector<double>& a) {
        const double p = adjusted_proportion(a);
        if (is_missing(p)) return qnan();
        return logit ? std::log(p / (1.0 - p)) : st::math::normal_quantile(p, 0.0, 1.0);
    });
}

[[nodiscard]] Result<Value> fn_boxcox(const std::string& fn, const Args& args) {
    if (auto ok = check_argc(fn, args, 4, 4); !ok) return ok.error();
    return elementwise(fn, args, fn == "BOXCOX" ? box_cox : inv_box_cox);
}

[[nodiscard]] Result<Value> fn_not(const std::string& fn, const Args& args) {
    return unary(fn, args, [](double x) { return x == 0.0 ? 1.0 : 0.0; });
}

// ---- Distributions ----------------------------------------------------------

[[nodiscard]] double distribution(const std::string& fn, const std::vector<double>& a) {
    for (std::size_t k = 1; k < a.size(); ++k) {
        if (!(a[k] > 0.0)) return qnan();
    }
    const double x = a[0];
    if (fn.starts_with("INV")) {
        const bool lower_is_zero = fn != "INVSTUDENT";
        if (x < 0.0 || x > 1.0) return qnan();
        if (x == 0.0) return lower_is_zero ? 0.0 : qnan();
        if (x == 1.0) return fn == "INVBETA" ? 1.0 : qnan();
        if (fn == "INVBETA") return st::math::beta_quantile(x, a[1], a[2]);
        if (fn == "INVCHISQUARE") return st::math::chi2_quantile(x, a[1]);
        if (fn == "INVSNEDECOR") return st::math::f_quantile(x, a[1], a[2]);
        return st::math::t_quantile(x, a[1]);
    }
    if (fn == "STUDENT") return st::math::t_cdf(x, a[1]);
    if (x <= 0.0) return 0.0;
    if (fn == "BETA") return x >= 1.0 ? 1.0 : st::math::beta_cdf(x, a[1], a[2]);
    if (fn == "CHISQUARE") return st::math::chi2_cdf(x, a[1]);
    return st::math::f_cdf(x, a[1], a[2]);
}

[[nodiscard]] Result<Value> fn_distribution(const std::string& fn, const Args& args) {
    const bool one_param = fn.ends_with("CHISQUARE") || fn.ends_with("STUDENT");
    const std::size_t argc = one_param ? 2 : 3;
    if (auto ok = check_argc(fn, args, argc, argc); !ok) return ok.error();
    return elementwise(fn, args, [&fn](const std::vector<double>& a) { return distribution(fn, a); });
}

// ---- Summaries --------------------------------------------------------------

[[nodiscard]] double mode_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    std::size_t best = 0;
    double value = qnan();
    for (std::size_t i = 0; i < v.size();) {
        std::size_t j = i;
        while (j < v.size() && v[j] == v[i]) ++j;
        if (j - i > best) {
            best = j - i;
            value = v[i];
        } else if (j - i == best) {
            value = qnan();  // not unique
        }
        i = j;
    }
    return value;
}

[[nodiscard]] Result<Value> fn_quantile_summary(const std::string& fn, const Args& args) {
    return summary(fn, args, [&fn](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        const double q1 = percentile_of_sorted(v, 0.25);
        const double q3 = percentile_of_sorted(v, 0.75);
        return fn == "Q25" ? q1 : fn == "Q75" ? q3 : q3 - q1;
    });
}

[[nodiscard]] Result<Value> fn_percentile(const std::string& fn, const Args& args) {
    if (auto ok = check_argc(fn, args, 2, 2); !ok) return ok.error();
    if (args[0].kind != Value::Kind::Numeric) return arg_err("Function PERCENTILE requires numeric data");
    auto p = require_scalar_num(args[1], "PERCENTILE percentage");
    if (!p) return p.error();
    if (!(*p >= 0.0 && *p <= 100.0)) return arg_err("PERCENTILE percentage must be between 0 and 100");
    auto v = finite_of(args[0]);
    std::sort(v.begin(), v.end());
    return Value::make_scalar_num(percentile_of_sorted(v, *p / 100.0));
}

[[nodiscard]] Result<Value> fn_summary(const std::string& fn, const Args& args) {
    return summary(fn, args, [&fn](const std::vector<double>& v) {
        const auto n = static_cast<double>(v.size());
        if (fn == "MODE") return mode_of(v);
        if (fn == "GEOMEAN" || fn == "GEOSD") {
            std::vector<double> logs;
            logs.reserve(v.size());
            for (double x : v) {
                if (x <= 0.0) return qnan();
                logs.push_back(std::log(x));
            }
            const auto s = st::math::compute_summary_stats(logs);
            if (fn == "GEOMEAN") return std::exp(s.mean);
            return v.size() < 2 ? qnan() : std::exp(s.stddev);
        }
        const auto s = st::math::compute_summary_stats(v);
        if (fn == "CV") return v.size() < 2 || s.mean == 0.0 ? qnan() : 100.0 * s.stddev / s.mean;
        if (!(s.stddev > 0.0)) return qnan();
        if (fn == "SSKEW") return v.size() < 3 ? qnan() : s.skewness / std::sqrt(6.0 / n);
        return v.size() < 4 ? qnan() : s.kurtosis / std::sqrt(24.0 / n);
    });
}

[[nodiscard]] Result<Value> fn_size(const std::string& fn, const Args& args) {
    if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
    std::size_t count = 0;
    for (std::size_t i = 0; i < args[0].size(); ++i) count += missing_at(args[0], i) ? 0U : 1U;
    return Value::make_scalar_num(static_cast<double>(count));
}

// ---- Data selectors and patterns --------------------------------------------

[[nodiscard]] Result<Value> fn_take_drop(const std::string& fn, const Args& args) {
    if (auto ok = check_argc(fn, args, 2, 2); !ok) return ok.error();
    auto k_res = require_nonneg_int(args[1], fn + " number of rows");
    if (!k_res) return k_res.error();
    const std::size_t n = args[0].size();
    const std::size_t k = std::min(*k_res, n);
    std::size_t begin = 0;
    std::size_t end = n;
    if (fn == "TAKE" || fn == "FIRSTROWS") end = k;
    else if (fn == "TAKELAST" || fn == "LASTROWS") begin = n - k;
    else if (fn == "DROP") begin = k;
    else end = n - k;  // DROPLAST

    const bool keep_length = fn.ends_with("ROWS");
    std::vector<std::size_t> rows;
    for (std::size_t i = keep_length ? 0 : begin; i < (keep_length ? n : end); ++i) {
        rows.push_back(i >= begin && i < end ? i : n);  // row n does not exist: missing
    }
    return pick_rows(args[0], rows);
}

[[nodiscard]] Result<Value> fn_select(const std::string& fn, const Args& args) {
    if (auto ok = check_argc(fn, args, 2, 2); !ok) return ok.error();
    if (args[1].kind != Value::Kind::Numeric) return arg_err(fn + " condition must be numeric/boolean");
    if (args[0].is_scalar && !args[1].is_scalar) return arg_err(fn + " requires a data column");
    auto shape = broadcast_shape(args[0], args[1], fn);
    if (!shape) return shape.error();
    const std::size_t n = args[0].size();
    const bool compress = fn == "COMPRESS";
    std::vector<std::size_t> rows;
    for (std::size_t i = 0; i < n; ++i) {
        const double c = args[1].num_at(i);
        const bool keep = !is_missing(c) && c != 0.0;
        if (!compress) rows.push_back(keep ? i : n);
        else if (keep && !missing_at(args[0], i)) rows.push_back(i);
    }
    return pick_rows(args[0], rows);
}

[[nodiscard]] Result<Value> fn_index(const std::string& fn, const Args& args) {
    if (auto ok = check_argc(fn, args, 2, 2); !ok) return ok.error();
    if (args[1].kind != Value::Kind::Numeric) return arg_err(fn + " row must be numeric");
    if (fn == "CELL") {
        if (auto row = require_scalar_num(args[1], "CELL row"); !row) return row.error();
    }
    const std::size_t n = args[0].size();
    std::vector<std::size_t> rows;
    rows.reserve(args[1].num.size());
    for (double r : args[1].num) {
        if (is_missing(r)) {
            rows.push_back(n);
            continue;
        }
        if (!(r >= 1.0 && r <= static_cast<double>(n)) || r != std::floor(r)) {
            return arg_err(fn + ": row must be a whole number from 1 to " + std::to_string(n));
        }
        rows.push_back(static_cast<std::size_t>(r) - 1);
    }
    Value out = pick_rows(args[0], rows);
    if (args[1].is_scalar || fn == "CELL") out.is_scalar = true;
    return out;
}

[[nodiscard]] Result<Value> fn_pattern(const std::string& fn, const Args& args) {
    if (auto ok = check_argc(fn, args, 2, 2); !ok) return ok.error();
    auto k_res = require_nonneg_int(args[1], fn == "REP" ? "REP replication factor" : "RESHAPE length");
    if (!k_res) return k_res.error();
    const std::size_t n = args[0].size();
    std::vector<std::size_t> rows;
    if (fn == "RESHAPE") {
        if (n == 0) return arg_err("RESHAPE requires data");
        rows.resize(*k_res);
        for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = i % n;
    } else {
        if (*k_res > 0 && n > kMaxGeneratedRows / *k_res) return arg_err("REP result is too long");
        for (std::size_t i = 0; i < n; ++i) rows.insert(rows.end(), *k_res, i);
    }
    return pick_rows(args[0], rows);
}

[[nodiscard]] Result<Value> fn_join(const std::string& fn, const Args& args) {
    const std::size_t argc = fn == "JOIN" ? 2 : fn == "JOIN3" ? 3 : 4;
    if (auto ok = check_argc(fn, args, argc, argc); !ok) return ok.error();
    Value out = args[0];
    out.is_scalar = false;
    for (std::size_t k = 1; k < argc; ++k) {
        if (args[k].kind != out.kind) return arg_err(fn + ": columns must all be numeric or all character");
        out.is_datetime = out.is_datetime && args[k].is_datetime;
        out.num.insert(out.num.end(), args[k].num.begin(), args[k].num.end());
        out.text.insert(out.text.end(), args[k].text.begin(), args[k].text.end());
    }
    return out;
}

[[nodiscard]] Result<Value> fn_difference(const std::string& fn, const Args& args) {
    if (auto ok = check_argc(fn, args, 2, 2); !ok) return ok.error();
    if (args[0].kind != Value::Kind::Numeric || args[0].is_scalar) {
        return arg_err("Function " + fn + " requires a numeric column");
    }
    auto k_res = require_nonneg_int(args[1], fn == "MDIFF" ? "MDIFF order" : "SDIFF lag");
    if (!k_res) return k_res.error();
    if (*k_res == 0) return arg_err(fn + ": the second argument must be at least 1");
    std::vector<double> v = args[0].num;
    const std::size_t n = v.size();
    const std::size_t lag = fn == "MDIFF" ? 1 : *k_res;
    // After n passes every value is missing, so more passes change nothing.
    const std::size_t passes = fn == "MDIFF" ? std::min(*k_res, n) : 1;
    for (std::size_t pass = 0; pass < passes; ++pass) {
        bool any = false;
        for (std::size_t i = n; i-- > 0;) {
            const double prev = i >= lag ? v[i - lag] : qnan();
            v[i] = is_missing(v[i]) || is_missing(prev) ? qnan() : sanitize_finite(v[i] - prev);
            any = any || !is_missing(v[i]);
        }
        if (!any) break;
    }
    return Value::make_vec_num(std::move(v));
}

// ---- Utilities --------------------------------------------------------------

template <typename T, typename IsMissing>
[[nodiscard]] std::vector<double> recode_values(const std::vector<T>& v, IsMissing&& miss) {
    std::vector<T> levels;
    for (const auto& x : v) {
        if (!miss(x)) levels.push_back(x);
    }
    std::sort(levels.begin(), levels.end());
    levels.erase(std::unique(levels.begin(), levels.end()), levels.end());
    std::vector<double> out(v.size(), qnan());
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (miss(v[i])) continue;
        out[i] = static_cast<double>(std::lower_bound(levels.begin(), levels.end(), v[i]) - levels.begin()) + 1.0;
    }
    return out;
}

[[nodiscard]] Result<Value> fn_recode(const std::string& fn, const Args& args) {
    if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
    if (args[0].kind == Value::Kind::Text) {
        return Value::make_vec_num(
            recode_values(args[0].text, [](const std::string& s) { return s.empty(); }));
    }
    return Value::make_vec_num(recode_values(args[0].num, [](double v) { return is_missing(v); }));
}

[[nodiscard]] Result<Value> fn_replace(const std::string& fn, const Args& args) {
    if (auto ok = check_argc(fn, args, 3, 3); !ok) return ok.error();
    if (args[1].kind != args[0].kind || args[2].kind != args[0].kind) {
        return arg_err("REPLACE: the old and new values must have the type of the column");
    }
    if (!args[1].is_scalar || !args[2].is_scalar) {
        return arg_err("REPLACE: the old and new values must be single values");
    }
    Value out = args[0];
    if (out.kind == Value::Kind::Text) {
        std::replace(out.text.begin(), out.text.end(), args[1].text[0], args[2].text[0]);
    } else if (!is_missing(args[1].num[0])) {
        std::replace(out.num.begin(), out.num.end(), args[1].num[0], args[2].num[0]);
    }
    return out;
}

[[nodiscard]] Result<Value> fn_juxtapose(const std::string& fn, const Args& args) {
    if (auto ok = check_argc(fn, args, 2, 2); !ok) return ok.error();
    if (args[0].kind != Value::Kind::Text || args[1].kind != Value::Kind::Text) {
        return arg_err("Function JUXTAPOSE requires character columns");
    }
    auto shape = broadcast_shape(args[0], args[1], fn);
    if (!shape) return shape.error();
    const auto [len, is_sc] = *shape;
    std::vector<std::string> out(len);
    for (std::size_t i = 0; i < len; ++i) {
        const std::string& a = args[0].text_at(i);
        const std::string& b = args[1].text_at(i);
        out[i] = a.empty() ? b : b.empty() ? a : a + " " + b;
    }
    if (is_sc) return Value::make_scalar_text(std::move(out[0]));
    return Value::make_vec_text(std::move(out));
}

[[nodiscard]] Result<Value> fn_text_match(const std::string& fn, const Args& args) {
    if (auto ok = check_argc(fn, args, 2, 2); !ok) return ok.error();
    if (args[1].kind != Value::Kind::Text || !args[1].is_scalar) {
        return arg_err(fn + ": the second argument must be a character string");
    }
    const std::string& key = args[1].text[0];
    return text_to_num(fn, args[0], [&](const std::string& s) {
        if (s.empty()) return qnan();
        const bool hit = fn == "CONTAINS"     ? s.find(key) != std::string::npos
                         : fn == "STARTSWITH" ? s.starts_with(key)
                                              : s.ends_with(key);
        return hit ? 1.0 : 0.0;
    });
}

[[nodiscard]] Result<Value> fn_substring(const std::string& fn, const Args& args) {
    const bool mid = fn == "MID";
    if (auto ok = check_argc(fn, args, mid ? 3 : 2, mid ? 3 : 2); !ok) return ok.error();
    auto count = require_nonneg_int(args.back(), fn + " number of characters");
    if (!count) return count.error();
    std::size_t start = 1;
    if (mid) {
        auto st_res = require_nonneg_int(args[1], "MID starting position");
        if (!st_res) return st_res.error();
        if (*st_res == 0) return arg_err("MID starting position must be at least 1");
        start = *st_res;
    }
    return map_text(fn, args[0], [&](const std::string& s) {
        const auto chars = split_chars(s);
        const std::size_t from = fn == "RIGHT" ? chars.size() - std::min(*count, chars.size())
                                               : std::min(start - 1, chars.size());
        const std::size_t to = from + std::min(*count, chars.size() - from);
        std::string out;
        for (std::size_t i = from; i < to; ++i) out.append(chars[i]);
        return out;
    });
}

[[nodiscard]] std::string proper_case(const std::string& s) {
    std::string out;
    bool word_start = true;
    for (auto ch : split_chars(s)) {
        append_cased(out, ch, word_start);
        const auto u = static_cast<unsigned char>(ch[0]);
        word_start = u < 0x80 && std::isalnum(u) == 0 && ch[0] != '\'';
    }
    return out;
}

[[nodiscard]] std::string strip_blanks(const std::string& s) {
    std::string out;
    for (char c : trim_blanks(s)) {
        if (is_blank_char(c)) {
            if (!is_blank_char(out.back())) out.push_back(' ');
        } else {
            out.push_back(c);
        }
    }
    return out;
}

[[nodiscard]] Result<Value> fn_text_transform(const std::string& fn, const Args& args) {
    if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
    if (fn == "LEN") {
        return text_to_num(fn, args[0], [](const std::string& s) {
            return static_cast<double>(split_chars(s).size());
        });
    }
    return map_text(fn, args[0], [&fn](const std::string& s) {
        if (fn == "UPPER") return change_case(s, true);
        if (fn == "LOWER") return change_case(s, false);
        if (fn == "PROPER") return proper_case(s);
        if (fn == "TRIM") return std::string(trim_blanks(s));
        return strip_blanks(s);
    });
}

// ---- Random number generators -----------------------------------------------

template <typename Dist>
[[nodiscard]] Value draw(std::size_t n, std::mt19937_64& rng, Dist dist) {
    std::vector<double> out(n);
    for (double& v : out) v = static_cast<double>(dist(rng));
    return Value::make_vec_num(std::move(out));
}

[[nodiscard]] bool is_random_function(std::string_view fn) {
    constexpr std::array<std::string_view, 7> kNames{
        "RNORMAL", "RUNIFORM", "REXPONENTIAL", "RGAMMA", "RINTEGER", "RLOGNORMAL", "RWEIBULL"};
    return std::find(kNames.begin(), kNames.end(), fn) != kNames.end();
}

[[nodiscard]] Result<Value> fn_random(const std::string& fn, const Args& args, RandomSource& random) {
    const std::size_t params = fn == "REXPONENTIAL" ? 1 : 2;
    const bool has_defaults = fn == "RNORMAL" || fn == "RUNIFORM";
    const bool defaults = has_defaults && args.size() == 1;
    if (!defaults && args.size() != 1 + params && args.size() != 2 + params) {
        return arg_err("Function " + fn + " expects " + (has_defaults ? "1, " : "") +
                       std::to_string(1 + params) + " or " + std::to_string(2 + params) +
                       " arguments: sample size, parameters and an optional seed");
    }
    auto n = require_nonneg_int(args[0], fn + " sample size n");
    if (!n) return n.error();
    double a = 0.0;
    double b = 1.0;
    if (!defaults) {
        std::array<double*, 2> slots{&a, &b};
        for (std::size_t k = 0; k < params; ++k) {
            auto v = require_scalar_num(args[1 + k], fn + " parameter");
            if (!v) return v.error();
            if (!st::core::is_finite_data(*v)) return arg_err(fn + " parameters must be finite");
            *slots[k] = *v;
        }
    }
    auto seed = optional_seed(args, 1 + params, fn);
    if (!seed) return seed.error();
    auto rng = random.next(*seed);

    if (fn == "RNORMAL") {
        if (b <= 0.0) return arg_err("RNORMAL requires finite mu and sigma > 0");
        return draw(*n, rng, std::normal_distribution<double>(a, b));
    }
    if (fn == "RUNIFORM") {
        if (b <= a) return arg_err("RUNIFORM requires finite min < max");
        return draw(*n, rng, std::uniform_real_distribution<double>(a, b));
    }
    if (fn == "RINTEGER") {
        const double lo = std::ceil(a);
        const double hi = std::floor(b);
        if (hi < lo || std::abs(lo) > 9e15 || std::abs(hi) > 9e15) {
            return arg_err("RINTEGER requires lower limit <= upper limit");
        }
        return draw(*n, rng, std::uniform_int_distribution<std::int64_t>(
                                 static_cast<std::int64_t>(lo), static_cast<std::int64_t>(hi)));
    }
    if (a <= 0.0 || b <= 0.0) return arg_err(fn + " parameters must be positive");
    if (fn == "REXPONENTIAL") return draw(*n, rng, std::exponential_distribution<double>(1.0 / a));
    // Statgraphics' gamma "scale" multiplies x: RGAMMA(3,2,0.1) has mean 20.
    if (fn == "RGAMMA") return draw(*n, rng, std::gamma_distribution<double>(a, 1.0 / b));
    if (fn == "RWEIBULL") return draw(*n, rng, std::weibull_distribution<double>(a, b));
    // RLOGNORMAL: a and b are the mean and standard deviation of the variable itself.
    const double var_log = std::log1p((b / a) * (b / a));
    return draw(*n, rng, std::lognormal_distribution<double>(std::log(a) - 0.5 * var_log, std::sqrt(var_log)));
}

// ---- Dispatch ---------------------------------------------------------------

[[nodiscard]] const std::unordered_map<std::string, Handler>& handlers() {
    static const std::unordered_map<std::string, Handler> table = [] {
        std::unordered_map<std::string, Handler> t;
        const auto add = [&t](Handler h, std::initializer_list<const char*> names) {
            for (const char* n : names) t.emplace(n, h);
        };
        add(fn_date, {"DATENUM", "YEAR", "QUARTER", "MONTH", "DAY", "DAYOFMONTH", "DAYOFWEEK",
                      "DAYOFYEAR", "HOUR", "MINUTE", "SECOND"});
        add(fn_logit, {"LOGIT", "PROBIT"});
        add(fn_boxcox, {"BOXCOX", "INVBOXCOX"});
        add(fn_not, {"NOT"});
        add(fn_distribution, {"BETA", "INVBETA", "CHISQUARE", "INVCHISQUARE", "SNEDECOR",
                              "INVSNEDECOR", "STUDENT", "INVSTUDENT"});
        add(fn_quantile_summary, {"Q25", "Q75", "IQR"});
        add(fn_percentile, {"PERCENTILE"});
        add(fn_summary, {"MODE", "GEOMEAN", "GEOSD", "CV", "SSKEW", "SKURT"});
        add(fn_size, {"SIZE"});
        add(fn_take_drop, {"TAKE", "TAKELAST", "DROP", "DROPLAST", "FIRSTROWS", "LASTROWS"});
        add(fn_select, {"SELECT", "COMPRESS"});
        add(fn_index, {"INDEX", "CELL"});
        add(fn_pattern, {"REP", "RESHAPE"});
        add(fn_join, {"JOIN", "JOIN3", "JOIN4"});
        add(fn_difference, {"MDIFF", "SDIFF"});
        add(fn_recode, {"RECODE"});
        add(fn_replace, {"REPLACE"});
        add(fn_juxtapose, {"JUXTAPOSE"});
        add(fn_text_match, {"CONTAINS", "STARTSWITH", "ENDSWITH"});
        add(fn_substring, {"LEFT", "RIGHT", "MID"});
        add(fn_text_transform, {"LEN", "UPPER", "LOWER", "PROPER", "TRIM", "STRIPBLANKS"});
        add([](const std::string& fn, const Args& a) { return unary(fn, a, factorial); }, {"FACT"});
        add([](const std::string& fn, const Args& a) { return unary(fn, a, gamma_fn); }, {"GAMMA"});
        add([](const std::string& fn, const Args& a) {
            return unary(fn, a, [](double x) { return x <= 0.0 ? qnan() : std::lgamma(x); });
        }, {"LNGAMMA"});
        add([](const std::string& fn, const Args& a) {
            return unary(fn, a, [](double x) { return std::pow(10.0, x); });
        }, {"EXP10"});
        add([](const std::string& fn, const Args& a) {
            return unary(fn, a, [](double x) { return x <= -1.0 || x >= 1.0 ? qnan() : std::atanh(x); });
        }, {"FISHERZ"});
        add([](const std::string& fn, const Args& a) {
            return unary(fn, a, [](double x) { return 1.0 / (1.0 + std::exp(-x)); });
        }, {"INVLOGIT"});
        add([](const std::string& fn, const Args& a) {
            return unary(fn, a, [](double x) { return st::math::normal_cdf(x, 0.0, 1.0); });
        }, {"INVPROBIT"});
        return t;
    }();
    return table;
}

}  // namespace

std::optional<Result<Value>> call_spec_function(
    const std::string& fn, const std::vector<Value>& args, RandomSource& random) {
    if (is_random_function(fn)) return fn_random(fn, args, random);
    if (const auto t = trig_spec(fn)) {
        return unary(fn, args, [&t](double x) { return trig(*t, x); });
    }
    const auto& table = handlers();
    const auto it = table.find(fn);
    if (it == table.end()) return std::nullopt;
    return it->second(fn, args);
}

}  // namespace st::expr::detail
