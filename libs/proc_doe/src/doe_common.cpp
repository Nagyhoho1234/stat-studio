#include "doe_common.hpp"

#include "st/engine/registry.hpp"
#include "st/math/distributions.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>

namespace st::proc::doe {

std::string upper_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char ch) {
        return static_cast<char>(std::toupper(ch));
    });
    return s;
}

std::string lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return s;
}

std::string fmt_double(double v, int digits) {
    if (!std::isfinite(v)) return "NaN";
    std::ostringstream oss;
    oss << std::setprecision(digits) << std::defaultfloat << v;
    return oss.str();
}

std::string make_default_factor_name(int index) {
    if (index >= 0 && index < 26) {
        return std::string(1, static_cast<char>('A' + index));
    }
    return "X" + std::to_string(index + 1);
}

void fail(const std::string& msg) { throw DoeError(msg); }

void check_cancel(const st::core::JobContext* job) {
    if (job != nullptr) job->throw_if_cancelled();
}

void check_run_count(double runs, const std::string& what) {
    if (runs > static_cast<double>(kMaxDesignRuns)) {
        std::ostringstream oss;
        oss << what << " needs " << std::setprecision(12) << runs << " runs; the limit is "
            << kMaxDesignRuns << ". Reduce the number of factors, levels or replicates.";
        fail(oss.str());
    }
}

// ---- OptionReader -----------------------------------------------------------

const st::engine::OptionSpec& OptionReader::spec(const std::string& key) const {
    for (const auto& sp : specs_) {
        if (sp.key == key) return sp;
    }
    throw std::logic_error("Option not declared: " + key);
}

const nlohmann::json& OptionReader::value(const st::engine::OptionSpec& sp) const {
    if (req_->options.is_object()) {
        const auto it = req_->options.find(sp.key);
        if (it != req_->options.end() && !it->is_null()) return *it;
    }
    return sp.default_value;
}

double OptionReader::number(const st::engine::OptionSpec& sp) const {
    const auto& v = value(sp);
    double out = std::numeric_limits<double>::quiet_NaN();
    if (v.is_number()) {
        out = v.get<double>();
    } else if (v.is_string()) {
        const std::string raw = v.get<std::string>();
        try {
            size_t used = 0;
            out = std::stod(raw, &used);
            if (raw.find_first_not_of(" \t", used) != std::string::npos) {
                out = std::numeric_limits<double>::quiet_NaN();
            }
        } catch (const std::exception&) {
            out = std::numeric_limits<double>::quiet_NaN();
        }
    }
    if (!std::isfinite(out)) fail("Option '" + sp.key + "' needs a number, got " + v.dump() + ".");
    if (sp.has_bounds && (out < sp.min_val || out > sp.max_val)) {
        fail("Option '" + sp.key + "' must be between " + fmt_double(sp.min_val, 10) + " and " +
             fmt_double(sp.max_val, 10) + ", got " + fmt_double(out, 10) + ".");
    }
    return out;
}

int OptionReader::get_int(const std::string& key) const {
    const auto& sp = spec(key);
    const double v = number(sp);
    if (v != std::floor(v) || std::abs(v) > 2.0e9) {
        fail("Option '" + key + "' must be a whole number, got " + fmt_double(v, 10) + ".");
    }
    return static_cast<int>(v);
}

double OptionReader::get_double(const std::string& key) const { return number(spec(key)); }

bool OptionReader::get_bool(const std::string& key) const {
    const auto& sp = spec(key);
    const bool def = sp.default_value.is_boolean() && sp.default_value.get<bool>();
    return req_->option_bool(key, def);
}

std::string OptionReader::get_str(const std::string& key) const {
    const auto& v = value(spec(key));
    if (v.is_string()) return v.get<std::string>();
    if (v.is_array()) {
        std::string out;
        for (size_t i = 0; i < v.size(); ++i) {
            if (i > 0) out += ",";
            if (v[i].is_string()) out += v[i].get<std::string>();
            else if (!v[i].is_null()) out += v[i].dump();
        }
        return out;
    }
    return v.is_null() ? std::string{} : v.dump();
}

std::string OptionReader::get_enum(const std::string& key) const {
    const auto& sp = spec(key);
    const std::string raw = get_str(key);
    std::string choices;
    for (const auto& c : sp.enum_choices) {
        if (lower_copy(c) == lower_copy(raw)) return c;
        choices += (choices.empty() ? "" : ", ") + c;
    }
    fail("Option '" + key + "' does not accept '" + raw + "'. Choices: " + choices + ".");
}

// ---- List parsing -----------------------------------------------------------

std::vector<std::string> parse_str_list(const std::string& raw) {
    return st::engine::split_column_list(raw);
}

std::vector<std::optional<double>> parse_positional_list(const std::string& raw,
                                                         const std::string& what) {
    std::vector<std::optional<double>> out;
    if (raw.find_first_not_of(" \t\r\n") == std::string::npos) return out;
    std::string cur;
    auto flush = [&]() {
        const auto a = cur.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) {
            out.emplace_back(std::nullopt);
        } else {
            const std::string tok = cur.substr(a, cur.find_last_not_of(" \t\r\n") - a + 1);
            double v = std::numeric_limits<double>::quiet_NaN();
            try {
                size_t used = 0;
                v = std::stod(tok, &used);
                if (used != tok.size()) v = std::numeric_limits<double>::quiet_NaN();
            } catch (const std::exception&) {
                v = std::numeric_limits<double>::quiet_NaN();
            }
            if (!std::isfinite(v)) fail(what + ": '" + tok + "' is not a number.");
            out.emplace_back(v);
        }
        cur.clear();
    };
    for (char ch : raw) {
        if (ch == ',' || ch == ';' || ch == '\n') flush();
        else cur.push_back(ch);
    }
    flush();
    return out;
}

std::vector<int> parse_int_list(const std::string& raw, const std::string& what) {
    std::vector<int> out;
    for (const auto& v : parse_positional_list(raw, what)) {
        if (!v) fail(what + ": blank entry in '" + raw + "'.");
        if (*v != std::floor(*v) || std::abs(*v) > 1.0e6) {
            fail(what + ": " + fmt_double(*v, 10) + " is not a valid whole number.");
        }
        out.push_back(static_cast<int>(*v));
    }
    return out;
}

std::vector<std::string> parse_factor_names(const st::engine::ProcedureRequest& req,
                                            int count,
                                            const std::string& opt_key,
                                            const std::string& prefix) {
    const std::vector<std::string> given =
        parse_str_list(req.option_str(opt_key, req.input_str("Factors")));
    if (static_cast<int>(given.size()) > count) {
        fail(std::to_string(given.size()) + " factor names were given for " +
             std::to_string(count) + " factor(s).");
    }
    std::set<std::string> used;
    for (const auto& nm : given) {
        if (!used.insert(lower_copy(nm)).second) fail("Factor name '" + nm + "' is used more than once.");
    }
    std::vector<std::string> names = given;
    for (int idx = static_cast<int>(names.size()); static_cast<int>(names.size()) < count; ++idx) {
        const std::string nm = prefix.empty() ? make_default_factor_name(idx)
                                              : prefix + std::to_string(idx + 1);
        if (used.insert(lower_copy(nm)).second) names.push_back(nm);
    }
    return names;
}

void fill_default_bounds(DesignMatrix& dm) {
    const size_t k = dm.factor_names.size();
    if (dm.is_categorical.size() < k) dm.is_categorical.resize(k, false);
    if (dm.cat_levels.size() < k) dm.cat_levels.resize(k);
    if (dm.text_values.size() < k) dm.text_values.resize(k);
    if (dm.low_vals.size() < k) {
        const double def_low = dm.is_mixture ? 0.0 : -1.0;
        dm.low_vals.resize(k, def_low);
    }
    if (dm.high_vals.size() < k) {
        dm.high_vals.resize(k, 1.0);
    }
}

void sync_natural_from_coded(DesignMatrix& dm) {
    fill_default_bounds(dm);
    const Eigen::Index n = dm.coded.rows();
    const Eigen::Index k = dm.coded.cols();
    dm.natural = dm.coded;
    if (dm.is_mixture) return;
    for (Eigen::Index j = 0; j < k; ++j) {
        if (static_cast<size_t>(j) < dm.is_categorical.size() && dm.is_categorical[static_cast<size_t>(j)]) {
            continue;
        }
        const double lo = dm.low_vals[static_cast<size_t>(j)];
        const double hi = dm.high_vals[static_cast<size_t>(j)];
        const double mid = 0.5 * (lo + hi);
        const double half = 0.5 * (hi - lo);
        for (Eigen::Index i = 0; i < n; ++i) {
            dm.natural(i, j) = mid + half * dm.coded(i, j);
        }
    }
}

int model_order_from(const std::string& keyword) {
    const std::string s = lower_copy(keyword);
    if (s == "auto" || s.empty()) return 0;
    if (s == "main") return 1;
    if (s == "2fi") return 2;
    if (s == "quadratic" || s == "special_cubic") return 3;
    if (s == "full") return 4;
    fail("Unknown model order '" + keyword + "'.");
}

std::string model_order_name(int order, bool is_mixture) {
    switch (order) {
        case 1: return is_mixture ? "linear blending" : "main effects";
        case 2: return is_mixture ? "quadratic Scheffe" : "main effects + 2-factor interactions";
        case 3: return is_mixture ? "special cubic Scheffe" : "full quadratic";
        default: return "full factorial";
    }
}

namespace {

int cat_level_count(const DesignMatrix& dm, int j) {
    return static_cast<int>(dm.cat_levels[static_cast<size_t>(j)].size());
}

bool is_cat(const DesignMatrix& dm, int j) {
    return static_cast<size_t>(j) < dm.is_categorical.size() && dm.is_categorical[static_cast<size_t>(j)];
}

int mixture_columns(const DesignMatrix& dm) {
    if (!dm.is_mixture) return 0;
    return (dm.n_mixture > 0) ? dm.n_mixture : dm.n_factors();
}

// Collects terms effect by effect; every effect may own several columns (categorical factors).
class TermBuilder {
public:
    explicit TermBuilder(const DesignMatrix& dm) : dm_(dm) {
        for (int j = 0; j < dm.n_factors(); ++j) {
            std::vector<std::pair<int, std::string>> cols;
            const std::string& nm = dm.factor_names[static_cast<size_t>(j)];
            if (is_cat(dm, j)) {
                for (int l = 0; l + 1 < cat_level_count(dm, j); ++l) {
                    cols.emplace_back(l, nm + "[" + dm.cat_levels[static_cast<size_t>(j)][static_cast<size_t>(l)] + "]");
                }
            } else {
                cols.emplace_back(1, nm);
            }
            cols_.push_back(std::move(cols));
        }
    }

    // Product effect of distinct factors, e.g. {0,2} -> A*C.
    void add_product(const std::vector<int>& factors) {
        std::string gname;
        for (int j : factors) {
            if (cols_[static_cast<size_t>(j)].empty()) return;  // one-level factor carries no effect
            gname += (gname.empty() ? "" : "*") + dm_.factor_names[static_cast<size_t>(j)];
        }
        const int g = static_cast<int>(out.group_names.size());
        out.group_names.push_back(gname);
        ModelTerm cur;
        cur.group = g;
        expand(factors, 0, cur);
    }

    void add_square(int j) {
        if (is_cat(dm_, j)) return;
        ModelTerm t;
        t.parts = {{j, 2}};
        t.name = dm_.factor_names[static_cast<size_t>(j)] + "^2";
        t.group = static_cast<int>(out.group_names.size());
        out.group_names.push_back(t.name);
        out.terms.push_back(std::move(t));
    }

    ModelTerms out;

private:
    void expand(const std::vector<int>& factors, size_t depth, const ModelTerm& cur) {
        if (depth == factors.size()) {
            out.terms.push_back(cur);
            return;
        }
        const int j = factors[depth];
        for (const auto& [code, nm] : cols_[static_cast<size_t>(j)]) {
            ModelTerm next = cur;
            next.parts.emplace_back(j, code);
            next.name += (next.name.empty() ? "" : "*") + nm;
            expand(factors, depth + 1, next);
        }
    }

    const DesignMatrix& dm_;
    std::vector<std::vector<std::pair<int, std::string>>> cols_;
};

// All subsets of {first..last-1} with exactly `size` members, in lexicographic order.
void for_each_subset(int first, int last, int size, std::vector<int>& cur,
                     const std::function<void(const std::vector<int>&)>& fn) {
    if (size == 0) {
        fn(cur);
        return;
    }
    for (int j = first; j + size <= last; ++j) {
        cur.push_back(j);
        for_each_subset(j + 1, last, size - 1, cur, fn);
        cur.pop_back();
    }
}

}  // namespace

ModelTerms build_terms(const DesignMatrix& dm, int model_order) {
    const int k = dm.n_factors();
    model_order = std::clamp(model_order, 1, 4);
    TermBuilder tb(dm);
    std::vector<int> cur;

    if (dm.is_mixture) {
        const int q = mixture_columns(dm);
        tb.out.has_intercept = false;
        std::vector<std::vector<int>> blends;
        for (int s = 1; s <= std::min({model_order, 3, q}); ++s) {
            for_each_subset(0, q, s, cur, [&](const std::vector<int>& f) { blends.push_back(f); });
        }
        // Process part: 1, z_i, and z_i*z_j while the process factorial is a full one (<= 3 factors)
        std::vector<std::vector<int>> process = {{}};
        const int kp = k - q;
        for (int s = 1; s <= ((kp <= 3) ? std::min(kp, 2) : 1); ++s) {
            for_each_subset(q, k, s, cur, [&](const std::vector<int>& f) { process.push_back(f); });
        }
        for (const auto& pr : process) {
            for (const auto& bl : blends) {
                std::vector<int> f = bl;
                f.insert(f.end(), pr.begin(), pr.end());
                tb.add_product(f);
            }
        }
        return std::move(tb.out);
    }

    tb.out.has_intercept = true;
    ModelTerm one;
    one.name = "Intercept";
    tb.out.group_names.push_back("Intercept");
    tb.out.terms.push_back(one);
    const int max_size = (model_order == 4) ? k : std::min(model_order, 2);
    for (int s = 1; s <= std::min(max_size, k); ++s) {
        for_each_subset(0, k, s, cur, [&](const std::vector<int>& f) { tb.add_product(f); });
    }
    if (model_order == 3) {
        for (int j = 0; j < k; ++j) tb.add_square(j);
    }
    return std::move(tb.out);
}

Eigen::MatrixXd eval_terms(const DesignMatrix& dm, const ModelTerms& mt, const Eigen::MatrixXd& coded) {
    const Eigen::Index n = coded.rows();
    Eigen::MatrixXd X = Eigen::MatrixXd::Ones(n, mt.size());
    for (int t = 0; t < mt.size(); ++t) {
        for (const auto& [j, code] : mt.terms[static_cast<size_t>(t)].parts) {
            if (is_cat(dm, j)) {
                const int last = cat_level_count(dm, j) - 1;
                for (Eigen::Index i = 0; i < n; ++i) {
                    const int lvl = static_cast<int>(std::lround(coded(i, j)));
                    X(i, t) *= (lvl == code) ? 1.0 : (lvl == last ? -1.0 : 0.0);
                }
            } else {
                for (int e = 0; e < code; ++e) X.col(t).array() *= coded.col(j).array();
            }
        }
    }
    return X;
}

Eigen::MatrixXd region_moments(const DesignMatrix& dm, const ModelTerms& mt) {
    const int p = mt.size();
    const int k = dm.n_factors();
    const int q = mixture_columns(dm);
    Eigen::MatrixXd W(p, p);
    std::vector<int> power(static_cast<size_t>(k));
    std::vector<std::array<int, 2>> level(static_cast<size_t>(k));
    for (int a = 0; a < p; ++a) {
        for (int b = a; b < p; ++b) {
            std::fill(power.begin(), power.end(), 0);
            std::fill(level.begin(), level.end(), std::array<int, 2>{-1, -1});
            for (const auto& [j, code] : mt.terms[static_cast<size_t>(a)].parts) {
                if (is_cat(dm, j)) level[static_cast<size_t>(j)][0] = code;
                else power[static_cast<size_t>(j)] += code;
            }
            for (const auto& [j, code] : mt.terms[static_cast<size_t>(b)].parts) {
                if (is_cat(dm, j)) level[static_cast<size_t>(j)][1] = code;
                else power[static_cast<size_t>(j)] += code;
            }
            double m = 1.0;
            int mix_sum = 0;
            for (int j = 0; j < k && m != 0.0; ++j) {
                const size_t ju = static_cast<size_t>(j);
                if (is_cat(dm, j)) {
                    // Effect columns: mean 0, E[c_a c_b] = 1/L (a != b) or 2/L (a == b)
                    const double L = static_cast<double>(cat_level_count(dm, j));
                    if (level[ju][0] >= 0 && level[ju][1] >= 0) m *= (level[ju][0] == level[ju][1] ? 2.0 : 1.0) / L;
                    else if (level[ju][0] >= 0 || level[ju][1] >= 0) m = 0.0;
                } else if (j < q) {
                    mix_sum += power[ju];
                    m *= std::tgamma(static_cast<double>(power[ju]) + 1.0);
                } else if (power[ju] % 2 != 0) {
                    m = 0.0;
                } else {
                    m /= static_cast<double>(power[ju] + 1);
                }
            }
            if (q > 0) {  // uniform Dirichlet moments
                m *= std::tgamma(static_cast<double>(q)) / std::tgamma(static_cast<double>(q + mix_sum));
            }
            W(a, b) = m;
            W(b, a) = m;
        }
    }
    return W;
}

std::vector<std::vector<int>> simplex_tuples(int q, int m) {
    std::vector<std::vector<int>> out;
    std::vector<int> cur(static_cast<size_t>(q), 0);
    const std::function<void(int, int)> rec = [&](int pos, int remaining) {
        if (pos == q - 1) {
            cur[static_cast<size_t>(pos)] = remaining;
            out.push_back(cur);
            return;
        }
        for (int v = 0; v <= remaining; ++v) {
            cur[static_cast<size_t>(pos)] = v;
            rec(pos + 1, remaining - v);
        }
    };
    rec(0, m);
    return out;
}

Eigen::MatrixXd region_grid(int k, int levels, bool is_mixture, int max_points, uint32_t seed) {
    if (is_mixture) {
        const int deg = (k <= 4) ? 4 : ((k <= 6) ? 3 : 2);
        const auto tuples = simplex_tuples(k, deg);
        const Eigen::Index nt = static_cast<Eigen::Index>(tuples.size());
        Eigen::MatrixXd grid(nt + 1 + k, k);
        for (Eigen::Index i = 0; i < nt; ++i) {
            for (int j = 0; j < k; ++j) {
                grid(i, j) = static_cast<double>(tuples[static_cast<size_t>(i)][static_cast<size_t>(j)]) / static_cast<double>(deg);
            }
        }
        grid.bottomRows(1 + k).setConstant(1.0 / static_cast<double>(k));
        for (int j = 0; j < k; ++j) {
            grid.row(nt + 1 + j) *= 0.5;
            grid(nt + 1 + j, j) += 0.5;
        }
        return grid;
    }

    const auto level_value = [levels](int v) {
        return (levels <= 1) ? 0.0 : -1.0 + 2.0 * static_cast<double>(v) / static_cast<double>(levels - 1);
    };
    const double total = std::pow(static_cast<double>(levels), static_cast<double>(k));
    if (total <= static_cast<double>(max_points)) {
        const int n = static_cast<int>(std::lround(total));
        Eigen::MatrixXd grid(n, k);
        for (int i = 0; i < n; ++i) {
            int rest = i;
            for (int j = k - 1; j >= 0; --j) {
                grid(i, j) = level_value(rest % levels);
                rest /= levels;
            }
        }
        return grid;
    }

    Eigen::MatrixXd grid = Eigen::MatrixXd::Zero(max_points, k);
    std::mt19937 rng(seed + 1337u);
    std::uniform_int_distribution<int> dist(0, levels - 1);
    int r = 0;
    if (levels > 2) {
        r = 1;  // centre
        for (int j = 0; j < k; ++j) {
            grid(r++, j) = -1.0;
            grid(r++, j) = 1.0;
        }
    }
    for (; r < max_points; ++r) {
        for (int j = 0; j < k; ++j) grid(r, j) = level_value(dist(rng));
    }
    return grid;
}

int count_unique_runs(const DesignMatrix& dm, bool within_blocks) {
    const int n = dm.n_runs();
    const int k = dm.n_factors();
    std::set<std::string> uniq;
    for (int i = 0; i < n; ++i) {
        std::ostringstream key;
        if (within_blocks && dm.has_blocks) key << "B:" << dm.block[static_cast<size_t>(i)] << "|";
        for (int j = 0; j < k; ++j) {
            const size_t ju = static_cast<size_t>(j);
            if (ju < dm.is_categorical.size() && dm.is_categorical[ju] &&
                ju < dm.text_values.size() && static_cast<size_t>(i) < dm.text_values[ju].size()) {
                key << "S:" << dm.text_values[ju][static_cast<size_t>(i)] << "|";
            } else {
                const double rounded = std::round(dm.coded(i, j) * 1e6) / 1e6;
                key << "N:" << rounded << "|";
            }
        }
        uniq.insert(key.str());
    }
    return static_cast<int>(uniq.size());
}

namespace {

// Share of each centred term column that lies in the space of the block effects (0..1).
std::vector<double> block_shares(const Eigen::MatrixXd& X, const Eigen::MatrixXd& Z) {
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(Z);
    qr.setThreshold(1e-9);
    const Eigen::Index r = qr.rank();
    const Eigen::MatrixXd Q = Eigen::MatrixXd(qr.householderQ() * Eigen::MatrixXd::Identity(Z.rows(), r));
    std::vector<double> out(static_cast<size_t>(X.cols()), 0.0);
    for (Eigen::Index j = 0; j < X.cols(); ++j) {
        const Eigen::VectorXd c = X.col(j).array() - X.col(j).mean();
        const double ss = c.squaredNorm();
        if (ss > 1e-12) out[static_cast<size_t>(j)] = (Q.transpose() * c).squaredNorm() / ss;
    }
    return out;
}

// Centred indicator columns of the blocks (n_blocks - 1 of them); empty when there is one block.
Eigen::MatrixXd block_columns(const DesignMatrix& dm) {
    const std::set<int> ids(dm.block.begin(), dm.block.end());
    if (!dm.has_blocks || ids.size() < 2) return {};
    Eigen::MatrixXd Z(dm.n_runs(), static_cast<Eigen::Index>(ids.size()) - 1);
    Eigen::Index c = 0;
    for (auto it = std::next(ids.begin()); it != ids.end(); ++it, ++c) {
        for (int i = 0; i < dm.n_runs(); ++i) Z(i, c) = (dm.block[static_cast<size_t>(i)] == *it) ? 1.0 : 0.0;
    }
    Z.rowwise() -= Z.colwise().mean().eval();
    return Z;
}

}  // namespace

DesignEvaluation evaluate_design(const DesignMatrix& dm, int model_order) {
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    constexpr double kInf = std::numeric_limits<double>::infinity();
    DesignEvaluation ev;
    ev.n_runs = dm.n_runs();
    ev.n_factors = dm.n_factors();
    ev.n_center_points = dm.n_center_points;
    ev.n_unique_points = count_unique_runs(dm);
    ev.df_pure_error = std::max(0, ev.n_runs - count_unique_runs(dm, true));

    if (ev.n_runs <= 0 || ev.n_factors <= 0) {
        ev.rank_deficient = true;
        return ev;
    }
    if (dm.nested) {
        // Nested random stages are analysed by variance components, not by a regression model.
        ev.det_xtx = ev.log_det_xtx = ev.d_efficiency = ev.g_efficiency = ev.a_efficiency = kNaN;
        ev.avg_pred_var = ev.max_pred_var = ev.condition_number = kNaN;
        ev.max_abs_corr = ev.max_vif = ev.alias_trace = kNaN;
        return ev;
    }

    // Use the largest model the run count supports, and say so when that is a smaller one.
    int order = std::clamp(model_order, 1, 4);
    const int n = ev.n_runs;
    ModelTerms mt = build_terms(dm, order);
    const auto too_large = [&]() {
        const double p2 = static_cast<double>(mt.size()) * static_cast<double>(mt.size());
        return mt.size() > n || p2 * static_cast<double>(n) > 4.0e9;
    };
    if (too_large() && order > 1) {
        const int asked = order;
        const int p_asked = mt.size();
        while (order > 1 && too_large()) mt = build_terms(dm, --order);
        ev.warnings.push_back("The " + model_order_name(asked, dm.is_mixture) + " model has " +
                              std::to_string(p_asked) + " terms for " + std::to_string(n) +
                              " runs; the design was evaluated for the " +
                              model_order_name(order, dm.is_mixture) + " model instead.");
    }
    ev.model_order_used = order;

    const Eigen::MatrixXd X = eval_terms(dm, mt, dm.coded);
    const int p = mt.size();
    ev.n_model_terms = p;
    for (const auto& t : mt.terms) ev.term_names.push_back(t.name);

    // Rank with the blocks included, so the error df are the ones the analysis will have.
    const Eigen::MatrixXd Z = block_columns(dm);
    Eigen::MatrixXd XZ(n, p + Z.cols());
    XZ.leftCols(p) = X;
    if (Z.cols() > 0) XZ.rightCols(Z.cols()) = Z;
    const auto rank_of = [](const Eigen::MatrixXd& M) {
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(M);
        qr.setThreshold(1e-9);
        return static_cast<int>(qr.rank());
    };
    const int rank_x = rank_of(X);
    const int rank_all = (Z.cols() > 0) ? rank_of(XZ) : rank_x;
    ev.df_model = mt.has_intercept ? std::max(0, rank_x - 1) : rank_x;
    ev.df_error = std::max(0, n - rank_all);
    ev.df_pure_error = std::min(ev.df_pure_error, ev.df_error);
    ev.df_lack_of_fit = std::max(0, ev.df_error - ev.df_pure_error);
    ev.rank_deficient = rank_x < p;

    const Eigen::MatrixXd XtX = X.transpose() * X;
    Eigen::MatrixXd inv_XtX;
    if (ev.rank_deficient) {
        ev.condition_number = kInf;
        ev.det_xtx = 0.0;
        ev.log_det_xtx = -kInf;
        ev.avg_pred_var = kNaN;
        ev.max_pred_var = kNaN;
        ev.alias_trace = kNaN;
    } else {
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(XtX);
        const Eigen::VectorXd evals = es.eigenvalues();
        ev.condition_number = evals(p - 1) / evals(0);
        ev.log_det_xtx = evals.array().log().sum();
        ev.det_xtx = (ev.log_det_xtx < 700.0) ? std::exp(ev.log_det_xtx) : kInf;
        inv_XtX = es.eigenvectors() * evals.cwiseInverse().asDiagonal() * es.eigenvectors().transpose();

        const double nd = static_cast<double>(n);
        const double pd = static_cast<double>(p);
        // Mixture proportions make det(X'X/N)^(1/p) << 1 by geometry; the raw value is reported.
        ev.d_efficiency = std::min(100.0, 100.0 * std::exp(ev.log_det_xtx / pd) / nd);
        ev.a_efficiency = std::min(100.0, 100.0 * pd / (nd * inv_XtX.trace()));

        // Prediction variance over the design region (exact average; maximum on a grid).
        const int k = dm.n_factors();
        const bool any_cat = std::find(dm.is_categorical.begin(), dm.is_categorical.end(), true) != dm.is_categorical.end();
        const bool combined = dm.is_mixture && mixture_columns(dm) < k;
        const auto max_var = [&](const Eigen::MatrixXd& F, const Eigen::MatrixXd& C) {
            return (F * C).cwiseProduct(F).rowwise().sum().maxCoeff();
        };
        // Lower-bounded mixtures: average in pseudo-components, which span the same model.
        DesignMatrix region = dm;
        Eigen::MatrixXd C = inv_XtX;
        if (!dm.mix_lower.empty()) {
            const double free = 1.0 - std::accumulate(dm.mix_lower.begin(), dm.mix_lower.end(), 0.0);
            for (int j = 0; j < static_cast<int>(dm.mix_lower.size()); ++j) {
                region.coded.col(j) = (dm.coded.col(j).array() - dm.mix_lower[static_cast<size_t>(j)]) / free;
            }
            const Eigen::MatrixXd P = eval_terms(region, mt, region.coded);
            C = (P.transpose() * P).ldlt().solve(Eigen::MatrixXd::Identity(p, p));
        }
        ev.avg_pred_var = (C * region_moments(dm, mt)).trace();
        ev.max_pred_var = max_var(X, inv_XtX);
        if (!any_cat && !combined) {
            const int levels = (order == 3 && !dm.is_mixture) ? 3 : 2;
            const Eigen::MatrixXd grid = region_grid(k, levels, dm.is_mixture, 2200, 0u);
            ev.max_pred_var = std::max(ev.max_pred_var, max_var(eval_terms(region, mt, grid), C));
        }
        ev.g_efficiency = std::min(100.0, 100.0 * pd / (nd * ev.max_pred_var));

        // Alias matrix of the fitted main-effects model against the two-factor interactions
        if (order < 2 && k >= 2 && k <= 15 && !combined) {
            const ModelTerms full = build_terms(dm, 2);
            const int extra = full.size() - p;
            if (extra > 0) {
                ModelTerms add;
                add.terms.assign(full.terms.begin() + p, full.terms.end());
                ev.alias_matrix = inv_XtX * (X.transpose() * eval_terms(dm, add, dm.coded));
                ev.alias_trace = ev.alias_matrix.squaredNorm();
                for (const auto& t : add.terms) ev.extra_term_names.push_back(t.name);
            }
        }
    }

    // Effects lost to the blocks: the model terms plus, for smaller models, all interactions
    double max_block_share = 0.0;
    if (Z.cols() > 0) {
        const ModelTerms bt = (order < 2 && dm.n_factors() <= 15) ? build_terms(dm, 2) : mt;
        const std::vector<double> shares = block_shares(eval_terms(dm, bt, dm.coded), Z);
        std::string full_list, part_list;
        for (int t = 0; t < bt.size(); ++t) {
            const double sh = shares[static_cast<size_t>(t)];
            if (sh < 1e-9) continue;
            const std::string& nm = bt.terms[static_cast<size_t>(t)].name;
            ev.block_confounding.emplace_back(nm, std::min(1.0, sh));
            if (t >= p) continue;  // not a term of the evaluated model
            max_block_share = std::max(max_block_share, sh);
            std::string& list = (sh > 1.0 - 1e-9) ? full_list : part_list;
            list += (list.empty() ? "" : ", ") + nm;
        }
        if (!full_list.empty()) {
            ev.warnings.push_back("Confounded with blocks (cannot be estimated): " + full_list + ".");
        }
        if (!part_list.empty()) {
            ev.warnings.push_back("Not orthogonal to blocks: " + part_list + ".");
        }
    }

    // Correlation matrix & VIFs for non-intercept terms
    const int start_col = mt.has_intercept ? 1 : 0;
    const int m = p - start_col;
    ev.vifs.assign(static_cast<size_t>(std::max(0, m)), 1.0);
    if (m >= 1 && n >= 2) {
        const Eigen::MatrixXd M = X.rightCols(m);
        ev.corr_labels.assign(ev.term_names.begin() + start_col, ev.term_names.end());
        const auto cross = [m](Eigen::MatrixXd A) {
            for (int j = 0; j < m; ++j) {
                const double nrm = A.col(j).norm();
                if (nrm > 1e-12) A.col(j) /= nrm;
                else A.col(j).setZero();
            }
            Eigen::MatrixXd R = A.transpose() * A;
            R.diagonal().setOnes();
            return R;
        };
        ev.corr_matrix = cross(M.rowwise() - M.colwise().mean()).cwiseMax(-1.0).cwiseMin(1.0);
        for (int a = 0; a < m; ++a) {
            for (int b = a + 1; b < m; ++b) ev.max_abs_corr = std::max(ev.max_abs_corr, std::abs(ev.corr_matrix(a, b)));
        }
        if (m >= 2) {
            // Models without an intercept (Scheffe) need uncentred VIFs: the components sum to a
            // constant, so the centred correlation matrix is singular for every mixture design.
            const Eigen::MatrixXd R = mt.has_intercept ? ev.corr_matrix : cross(M);
            if (ev.rank_deficient) {
                std::fill(ev.vifs.begin(), ev.vifs.end(), kInf);
                ev.max_vif = kInf;
            } else {
                const Eigen::MatrixXd Rinv = R.ldlt().solve(Eigen::MatrixXd::Identity(m, m));
                for (int j = 0; j < m; ++j) {
                    ev.vifs[static_cast<size_t>(j)] = std::max(1.0, Rinv(j, j));
                    ev.max_vif = std::max(ev.max_vif, ev.vifs[static_cast<size_t>(j)]);
                }
            }
        }
    }

    ev.is_orthogonal = !ev.rank_deficient && ev.max_abs_corr < 1e-6 && max_block_share < 1e-9;
    return ev;
}

void randomize_design(DesignMatrix& dm, uint32_t seed) {
    const int n = dm.n_runs();
    if (n <= 1) return;
    std::mt19937 rng(seed);
    std::map<int, std::vector<int>> by_block;
    for (int i = 0; i < n; ++i) by_block[dm.has_blocks ? dm.block[static_cast<size_t>(i)] : 1].push_back(i);
    std::vector<int> ids;
    for (auto& [id, rows] : by_block) {
        ids.push_back(id);
        std::shuffle(rows.begin(), rows.end(), rng);
    }
    std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<int> perm;
    perm.reserve(static_cast<size_t>(n));
    for (int id : ids) perm.insert(perm.end(), by_block[id].begin(), by_block[id].end());

    const auto pick = [&perm](const auto& src) {
        auto out = src;
        for (size_t i = 0; i < perm.size(); ++i) out[i] = src[static_cast<size_t>(perm[i])];
        return out;
    };
    const Eigen::Map<const Eigen::VectorXi> index(perm.data(), n);
    dm.coded = Eigen::MatrixXd(dm.coded(index, Eigen::placeholders::all));
    dm.natural = Eigen::MatrixXd(dm.natural(index, Eigen::placeholders::all));
    dm.std_order = pick(dm.std_order);
    dm.block = pick(dm.block);
    dm.point_type = pick(dm.point_type);
    for (auto& txt : dm.text_values) {
        if (!txt.empty()) txt = pick(txt);
    }
    std::iota(dm.run_order.begin(), dm.run_order.end(), 1);
}

st::engine::PlotSpec build_geometry_plot(const DesignMatrix& dm) {
    st::engine::PlotSpec plot;
    plot.key = "design_geometry";
    plot.title = dm.design_name + " — Design Geometry";
    plot.show_legend = true;

    const int n = dm.n_runs();
    const int k = dm.n_factors();
    if (n == 0 || k == 0) return plot;

    if (dm.is_mixture && k >= 3) {
        plot.kind = st::engine::PlotKind::Ternary;
        plot.x_label = dm.factor_names[0];
        plot.y_label = dm.factor_names[1];
        plot.z_label = dm.factor_names[2];
        st::engine::PlotSeries s;
        s.name = "Blends";
        s.kind = st::engine::PlotKind::Ternary;
        s.show_markers = true;
        s.show_line = false;
        for (int i = 0; i < n; ++i) {
            s.x.push_back(dm.coded(i, 0));
            s.y.push_back(dm.coded(i, 1));
            s.z.push_back(dm.coded(i, 2));
            s.labels.push_back("Run " + std::to_string(i + 1));
            s.row_indices.push_back(static_cast<size_t>(i));
        }
        plot.series.push_back(std::move(s));
        return plot;
    }

    plot.kind = st::engine::PlotKind::Scatter;
    plot.x_label = dm.factor_names[0];
    plot.y_label = (k >= 2) ? dm.factor_names[1] : "Run Order";

    // Group series by point type for clean legend
    std::map<std::string, st::engine::PlotSeries> grouped;
    for (int i = 0; i < n; ++i) {
        const std::string ptype = (static_cast<size_t>(i) < dm.point_type.size() && !dm.point_type[static_cast<size_t>(i)].empty())
            ? dm.point_type[static_cast<size_t>(i)] : "Run";
        auto& s = grouped[ptype];
        if (s.name.empty()) {
            s.name = ptype;
            s.kind = st::engine::PlotKind::Scatter;
            s.show_markers = true;
            s.show_line = false;
            s.marker_size = 7.0;
        }
        s.x.push_back(dm.coded(i, 0));
        s.y.push_back((k >= 2) ? dm.coded(i, 1) : static_cast<double>(i + 1));
        s.labels.push_back("Run " + std::to_string(i + 1));
        s.row_indices.push_back(static_cast<size_t>(i));
    }
    for (auto& [type_name, series] : grouped) {
        (void)type_name;
        plot.series.push_back(std::move(series));
    }
    return plot;
}

st::engine::ProcedureOutput build_design_output(
    const std::string& proc_id,
    const std::string& title,
    const DesignMatrix& dm,
    const DesignEvaluation& eval,
    std::vector<st::engine::TableOutput> extra_tables,
    std::vector<st::engine::PlotSpec> extra_plots,
    std::vector<std::string> extra_warnings) {
    st::engine::ProcedureOutput out;
    out.procedure_id = proc_id;
    out.title = title;

    std::ostringstream summary;
    summary << dm.design_name << " (" << dm.design_type << ")\n";
    summary << "Factors: " << dm.n_factors() << " | Runs: " << dm.n_runs()
            << " | Unique Points: " << eval.n_unique_points
            << " | Center Points: " << eval.n_center_points << "\n";
    if (!dm.resolution.empty()) {
        summary << "Resolution: " << dm.resolution << "\n";
    }
    if (!dm.nested) summary << "D-Efficiency: " << fmt_double(eval.d_efficiency, 4) << "%"
            << " | G-Efficiency: " << fmt_double(eval.g_efficiency, 4) << "%"
            << " | A-Efficiency: " << fmt_double(eval.a_efficiency, 4) << "%\n";
    if (!dm.nested) summary << "Orthogonal: " << (eval.is_orthogonal ? "Yes" : "No")
            << " | Max |r|: " << fmt_double(eval.max_abs_corr, 4)
            << " | Max VIF: " << fmt_double(eval.max_vif, 4)
            << " | Cond#: " << fmt_double(eval.condition_number, 4);
    out.analysis_summary = summary.str();

    // 1. Run table
    st::engine::TableOutput runs_tbl;
    runs_tbl.key = "design_runs";
    runs_tbl.title = "Design Matrix (" + std::to_string(dm.n_runs()) + " Runs)";
    runs_tbl.headers = {"Run", "StdOrder", "Block", "PointType"};
    for (const auto& fn : dm.factor_names) runs_tbl.headers.push_back(fn);

    const int n = dm.n_runs();
    const int k = dm.n_factors();
    for (int i = 0; i < n; ++i) {
        const size_t iu = static_cast<size_t>(i);
        std::vector<st::engine::CellValue> row;
        row.emplace_back(static_cast<int64_t>(iu < dm.run_order.size() ? dm.run_order[iu] : (i + 1)));
        row.emplace_back(static_cast<int64_t>(iu < dm.std_order.size() ? dm.std_order[iu] : (i + 1)));
        row.emplace_back(static_cast<int64_t>(iu < dm.block.size() ? dm.block[iu] : 1));
        row.emplace_back(iu < dm.point_type.size() ? dm.point_type[iu] : std::string("Run"));
        for (int j = 0; j < k; ++j) {
            const size_t ju = static_cast<size_t>(j);
            if (ju < dm.is_categorical.size() && dm.is_categorical[ju] &&
                ju < dm.text_values.size() && iu < dm.text_values[ju].size()) {
                row.emplace_back(dm.text_values[ju][iu]);
            } else {
                const double val = (dm.natural.rows() == n && dm.natural.cols() == k)
                    ? dm.natural(i, j) : dm.coded(i, j);
                row.emplace_back(val);
            }
        }
        runs_tbl.rows.push_back(std::move(row));
    }
    if (!dm.notes.empty()) runs_tbl.footnotes = dm.notes;
    out.tables.push_back(std::move(runs_tbl));

    // 2. Design Evaluation table
    st::engine::TableOutput eval_tbl;
    eval_tbl.key = "design_eval";
    eval_tbl.title = "Design Evaluation Metrics";
    eval_tbl.headers = {"Metric", "Value"};
    eval_tbl.rows.push_back({std::string("Design Type"), dm.design_type});
    eval_tbl.rows.push_back({std::string("Runs (N)"), static_cast<int64_t>(eval.n_runs)});
    eval_tbl.rows.push_back({std::string("Factors (k)"), static_cast<int64_t>(eval.n_factors)});
    eval_tbl.rows.push_back({std::string("Model Terms (p)"), static_cast<int64_t>(eval.n_model_terms)});
    eval_tbl.rows.push_back({std::string("Model DF"), static_cast<int64_t>(eval.df_model)});
    eval_tbl.rows.push_back({std::string("Error DF"), static_cast<int64_t>(eval.df_error)});
    eval_tbl.rows.push_back({std::string("Lack-of-Fit DF"), static_cast<int64_t>(eval.df_lack_of_fit)});
    eval_tbl.rows.push_back({std::string("Pure Error DF"), static_cast<int64_t>(eval.df_pure_error)});
    eval_tbl.rows.push_back({std::string("Unique Points"), static_cast<int64_t>(eval.n_unique_points)});
    eval_tbl.rows.push_back({std::string("Center Points"), static_cast<int64_t>(eval.n_center_points)});
    if (!dm.resolution.empty()) {
        eval_tbl.rows.push_back({std::string("Resolution"), dm.resolution});
    }
    if (!dm.nested) {
        eval_tbl.rows.push_back({std::string("Evaluated Model"), model_order_name(eval.model_order_used, dm.is_mixture)});
    }
    eval_tbl.rows.push_back({std::string("det(X'X)"), num_cell(eval.det_xtx)});
    eval_tbl.rows.push_back({std::string("D-Efficiency (%)"), num_cell(eval.d_efficiency)});
    eval_tbl.rows.push_back({std::string("G-Efficiency (%)"), num_cell(eval.g_efficiency)});
    eval_tbl.rows.push_back({std::string("A-Efficiency (%)"), num_cell(eval.a_efficiency)});
    eval_tbl.rows.push_back({std::string("Condition Number"), num_cell(eval.condition_number)});
    eval_tbl.rows.push_back({std::string("Max |Correlation|"), num_cell(eval.max_abs_corr)});
    eval_tbl.rows.push_back({std::string("Max VIF"), num_cell(eval.max_vif)});
    eval_tbl.rows.push_back({std::string("Avg Pred Variance (region)"), num_cell(eval.avg_pred_var)});
    eval_tbl.rows.push_back({std::string("Max Pred Variance (region)"), num_cell(eval.max_pred_var)});
    eval_tbl.rows.push_back({std::string("Alias Trace ||A||_F^2"), num_cell(eval.alias_trace)});
    if (!dm.nested) eval_tbl.rows.push_back({std::string("Orthogonal"), eval.is_orthogonal});
    out.tables.push_back(std::move(eval_tbl));

    // 3. VIF table
    if (!eval.corr_labels.empty()) {
        st::engine::TableOutput vif_tbl;
        vif_tbl.key = "vif";
        vif_tbl.title = "Variance Inflation Factors (VIF)";
        vif_tbl.headers = {"Term", "VIF", "Status"};
        for (size_t j = 0; j < eval.corr_labels.size(); ++j) {
            const double vif = eval.vifs[j];
            std::string status = (vif < 1.01) ? "Orthogonal" : (vif < 5.0 ? "OK" : (vif < 10.0 ? "Moderate" : "High"));
            vif_tbl.rows.push_back({eval.corr_labels[j], vif, status});
        }
        out.tables.push_back(std::move(vif_tbl));
    }

    // 4. Generators / Alias table
    if (!dm.generators.empty() || !dm.alias_lines.empty() || !dm.defining_relation.empty() ||
        !dm.block_generators.empty() || !eval.block_confounding.empty()) {
        st::engine::TableOutput alias_tbl;
        alias_tbl.key = "alias_structure";
        alias_tbl.title = "Generators & Alias Structure";
        alias_tbl.headers = {"Type", "Expression"};
        for (const auto& g : dm.generators) alias_tbl.rows.push_back({std::string("Generator"), g});
        for (const auto& d : dm.defining_relation) alias_tbl.rows.push_back({std::string("Defining Rel"), d});
        for (const auto& a : dm.alias_lines) alias_tbl.rows.push_back({std::string("Alias"), a});
        for (const auto& b : dm.block_generators) alias_tbl.rows.push_back({std::string("Block Generator"), b});
        for (const auto& [term, share] : eval.block_confounding) {
            alias_tbl.rows.push_back({std::string("Confounded with Blocks"),
                                      share > 1.0 - 1e-9 ? term : term + " (" + fmt_double(100.0 * share, 3) + "%)"});
        }
        out.tables.push_back(std::move(alias_tbl));
    }

    // 5. Factor correlation matrix (compact: up to 15 terms)
    if (eval.corr_matrix.rows() > 0 && eval.corr_matrix.rows() <= 15) {
        st::engine::TableOutput cor_tbl;
        cor_tbl.key = "correlation_matrix";
        cor_tbl.title = "Model Term Correlation Matrix";
        cor_tbl.headers.push_back("Term");
        for (const auto& lbl : eval.corr_labels) cor_tbl.headers.push_back(lbl);
        for (Eigen::Index r = 0; r < eval.corr_matrix.rows(); ++r) {
            std::vector<st::engine::CellValue> row;
            row.emplace_back(eval.corr_labels[static_cast<size_t>(r)]);
            for (Eigen::Index c = 0; c < eval.corr_matrix.cols(); ++c) {
                row.emplace_back(eval.corr_matrix(r, c));
            }
            cor_tbl.rows.push_back(std::move(row));
        }
        out.tables.push_back(std::move(cor_tbl));
    }

    for (auto& t : extra_tables) out.tables.push_back(std::move(t));

    // Plots
    out.plots.push_back(build_geometry_plot(dm));
    for (auto& pl : extra_plots) out.plots.push_back(std::move(pl));

    // Saveable columns: metadata + every factor column
    {
        std::vector<double> run_d(static_cast<size_t>(n));
        std::vector<double> std_d(static_cast<size_t>(n));
        std::vector<double> blk_d(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const size_t iu = static_cast<size_t>(i);
            run_d[iu] = static_cast<double>(iu < dm.run_order.size() ? dm.run_order[iu] : (i + 1));
            std_d[iu] = static_cast<double>(iu < dm.std_order.size() ? dm.std_order[iu] : (i + 1));
            blk_d[iu] = static_cast<double>(iu < dm.block.size() ? dm.block[iu] : 1);
        }
        out.saveable_columns.push_back({"RunOrder", st::model::Column::make_numeric("RunOrder", std::move(run_d), "Randomized run order")});
        out.saveable_columns.push_back({"StdOrder", st::model::Column::make_numeric("StdOrder", std::move(std_d), "Standard Yates/design order")});
        out.saveable_columns.push_back({"Block", st::model::Column::make_numeric("Block", std::move(blk_d), "Block assignment")});

        for (int j = 0; j < k; ++j) {
            const size_t ju = static_cast<size_t>(j);
            const std::string& fname = dm.factor_names[ju];
            if (ju < dm.is_categorical.size() && dm.is_categorical[ju] &&
                ju < dm.text_values.size() && dm.text_values[ju].size() == static_cast<size_t>(n)) {
                out.saveable_columns.push_back({
                    fname,
                    st::model::Column::make_text(fname, dm.text_values[ju], "DOE categorical factor " + fname)
                });
            } else {
                std::vector<double> vals(static_cast<size_t>(n));
                for (int i = 0; i < n; ++i) {
                    vals[static_cast<size_t>(i)] = (dm.natural.rows() == n && dm.natural.cols() == k)
                        ? dm.natural(i, j) : dm.coded(i, j);
                }
                out.saveable_columns.push_back({
                    fname,
                    st::model::Column::make_numeric(fname, std::move(vals), "DOE factor " + fname)
                });
            }
        }
    }

    // Scalars
    out.scalars["n_runs"] = static_cast<double>(eval.n_runs);
    out.scalars["n_factors"] = static_cast<double>(eval.n_factors);
    out.scalars["n_model_terms"] = static_cast<double>(eval.n_model_terms);
    out.scalars["d_efficiency"] = eval.d_efficiency;
    out.scalars["g_efficiency"] = eval.g_efficiency;
    out.scalars["a_efficiency"] = eval.a_efficiency;
    out.scalars["det_xtx"] = eval.det_xtx;
    out.scalars["condition_number"] = eval.condition_number;
    out.scalars["max_vif"] = eval.max_vif;
    out.scalars["max_abs_corr"] = eval.max_abs_corr;
    out.scalars["alias_trace"] = eval.alias_trace;
    out.scalars["avg_pred_var"] = eval.avg_pred_var;
    out.scalars["max_pred_var"] = eval.max_pred_var;
    out.scalars["is_orthogonal"] = eval.is_orthogonal ? 1.0 : 0.0;
    out.scalars["df_error"] = static_cast<double>(eval.df_error);
    out.scalars["df_pure_error"] = static_cast<double>(eval.df_pure_error);
    out.scalars["n_center_points"] = static_cast<double>(eval.n_center_points);

    std::erase_if(out.scalars, [](const auto& kv) { return std::isnan(kv.second); });

    for (const auto& w : dm.warnings) out.warnings.push_back(w);
    for (const auto& w : eval.warnings) out.warnings.push_back(w);
    if (eval.rank_deficient) {
        out.warnings.push_back("Design matrix is rank-deficient for the " +
                               model_order_name(eval.model_order_used, dm.is_mixture) +
                               " model; some of its terms cannot be estimated.");
    }
    if (!out.warnings.empty()) out.alert_status = "warning";
    for (auto& w : extra_warnings) out.warnings.push_back(std::move(w));
    return out;
}

std::vector<st::engine::OptionSpec> common_design_options(const CommonOptionSet& set) {
    using st::engine::OptionKind;
    using st::engine::OptionSpec;
    std::vector<OptionSpec> opts;
    if (set.factors) {
        opts.push_back({"n_factors", "Number of Factors", OptionKind::Int, set.default_factors, set.min_factors, set.max_factors, true, {}, "Number of experimental factors."});
    }
    opts.push_back({"factor_names", "Factor Names", OptionKind::String, "", 0.0, 0.0, false, {}, "Comma-separated factor names."});
    if (set.centers) {
        opts.push_back({"center_points", "Center Points", OptionKind::Int, set.center_points, 0.0, 50.0, true, {}, "Number of center points to add."});
    }
    opts.push_back({"replicates", "Replicates", OptionKind::Int, 1, 1.0, 50.0, true, {}, "Number of full design replicates (1 = unreplicated)."});
    if (set.blocks) {
        opts.push_back({"blocks", "Blocks", OptionKind::Int, 1, 1.0, 20.0, true, {}, "Number of blocks. Block counts that would lose main effects are refused."});
    }
    opts.push_back({"randomize", "Randomize Run Order", OptionKind::Bool, false, 0.0, 0.0, false, {}, "Randomize the run order (within blocks when the design is blocked)."});
    opts.push_back({"seed", "Random Seed", OptionKind::Int, 42, 0.0, 1e9, true, {}, "Deterministic RNG seed."});
    if (set.bounds) {
        opts.push_back({"low_vals", "Low Factor Bounds", OptionKind::String, "", 0.0, 0.0, false, {}, "Comma-separated low value per factor; blank entries mean -1."});
        opts.push_back({"high_vals", "High Factor Bounds", OptionKind::String, "", 0.0, 0.0, false, {}, "Comma-separated high value per factor; blank entries mean +1."});
    }
    if (!set.model_order.empty()) {
        opts.push_back({"model_order", "Evaluation Model Order", OptionKind::Enum, set.model_order, 0.0, 0.0, false, set.model_orders, "Model order for design evaluation; auto uses the model the design was built for."});
    }
    return opts;
}

std::vector<st::engine::OutputPaneSpec> common_design_outputs() {
    using st::engine::OutputKind;
    return {
        {"design_runs", "Design Matrix", OutputKind::Table, true, {}},
        {"design_eval", "Design Evaluation", OutputKind::Table, true, {}},
        {"vif", "Variance Inflation Factors", OutputKind::Table, true, {}},
        {"alias_structure", "Alias Structure", OutputKind::Table, true, {}},
        {"correlation_matrix", "Correlation Matrix", OutputKind::Table, true, {}},
        {"design_geometry", "Design Geometry", OutputKind::Plot, true, {}}
    };
}

double f_upper_tail(double f, double df1, double df2) {
    if (std::isnan(f) || !(df1 > 0.0) || !(df2 > 0.0)) return std::numeric_limits<double>::quiet_NaN();
    if (std::isinf(f)) return f > 0.0 ? 0.0 : 1.0;
    return st::math::f_sf(f, df1, df2);
}

double t_two_sided(double t, double df) { return f_upper_tail(t * t, 1.0, df); }

st::engine::CellValue num_cell(double v) {
    if (std::isnan(v)) return std::monostate{};
    return v;
}

double blom_z(size_t rank_1based, size_t n) {
    const double p = (static_cast<double>(rank_1based) - 0.375) / (static_cast<double>(n) + 0.25);
    return st::math::normal_quantile(std::clamp(p, 1e-6, 1.0 - 1e-6));
}

}  // namespace st::proc::doe
