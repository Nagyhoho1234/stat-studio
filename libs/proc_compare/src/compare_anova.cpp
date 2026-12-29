// =============================================================================
//  compare_anova.cpp — ANOVA, VARCOMPS, RM_ONEWAY, RM_FACTORIAL, GLM
// =============================================================================

#include "compare_common.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::cmp_detail {
namespace {

using namespace st::engine;

struct FactorInfo {
    std::string name;
    std::vector<std::string> levels;
    std::vector<int> obs_level;  // index into levels for each valid obs
};

// Levels of a term's factors that occur together with one combination of the nesting factors.
struct TermGroup {
    std::vector<int> nest_levels;
    std::vector<std::vector<int>> levels;  // per crossed factor, ascending
    int first_col{0};
    int columns{0};
};

// One effect: crossed factors, the factors they are nested in, and covariates multiplied in.
// Each group of nesting levels has its own sum-to-zero columns.
struct TermSpec {
    std::string label;
    std::vector<int> factors;
    std::vector<int> nest;
    std::vector<int> covariates;
    bool random{false};
    std::vector<TermGroup> groups;
    std::map<std::vector<int>, std::size_t> group_of;
    std::vector<int> col_indices;  // indices in full design matrix X

    [[nodiscard]] bool has_factors() const { return !factors.empty(); }
    [[nodiscard]] std::vector<int> all_factors() const {
        std::vector<int> out = factors;
        out.insert(out.end(), nest.begin(), nest.end());
        return out;
    }
};

struct LinearModelDesign {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;
    std::vector<std::string> param_names;
    std::vector<TermSpec> terms;
    std::vector<FactorInfo> factors;
    std::vector<double> cov_means;
};

// Number of columns the two-way interactions would add.
double interaction_columns(const std::vector<FactorInfo>& factors) {
    double total = 0.0;
    for (std::size_t a = 0; a < factors.size(); ++a) {
        for (std::size_t b = a + 1; b < factors.size(); ++b) {
            total += (static_cast<double>(factors[a].levels.size()) - 1.0) *
                     (static_cast<double>(factors[b].levels.size()) - 1.0);
        }
    }
    return total;
}

// Covariates, main effects, and optionally every two-way interaction.
std::vector<TermSpec> standard_terms(const std::vector<FactorInfo>& factors, const std::vector<std::string>& cov_names,
                                     bool include_interactions) {
    std::vector<TermSpec> out;
    for (std::size_t c = 0; c < cov_names.size(); ++c) {
        TermSpec t;
        t.label = cov_names[c];
        t.covariates = {static_cast<int>(c)};
        out.push_back(std::move(t));
    }
    for (std::size_t f = 0; f < factors.size(); ++f) {
        TermSpec t;
        t.label = factors[f].name;
        t.factors = {static_cast<int>(f)};
        out.push_back(std::move(t));
    }
    for (std::size_t a = 0; include_interactions && a < factors.size(); ++a) {
        for (std::size_t b = a + 1; b < factors.size(); ++b) {
            TermSpec t;
            t.label = factors[a].name + ":" + factors[b].name;
            t.factors = {static_cast<int>(a), static_cast<int>(b)};
            out.push_back(std::move(t));
        }
    }
    return out;
}

// Finds the level combinations each term has in the data and assigns its columns. Returns the total number of columns.
double lay_out_terms(std::vector<TermSpec>& terms, const std::vector<FactorInfo>& factors, std::size_t n) {
    double total = 1.0;
    for (auto& t : terms) {
        std::map<std::vector<int>, std::vector<std::set<int>>> found;
        if (!t.has_factors()) {
            found[{}] = {};
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                std::vector<int> key;
                for (int f : t.nest) key.push_back(factors[static_cast<std::size_t>(f)].obs_level[i]);
                auto& sets = found[key];
                sets.resize(t.factors.size());
                for (std::size_t a = 0; a < t.factors.size(); ++a) {
                    sets[a].insert(factors[static_cast<std::size_t>(t.factors[a])].obs_level[i]);
                }
            }
        }
        t.groups.clear();
        t.group_of.clear();
        t.col_indices.clear();
        for (const auto& [key, sets] : found) {
            TermGroup g;
            g.nest_levels = key;
            double columns = 1.0;
            for (const auto& s : sets) {
                g.levels.emplace_back(s.begin(), s.end());
                columns *= static_cast<double>(s.size()) - 1.0;
            }
            total += columns;
            if (total > 1e6) return total;  // the caller rejects models this large
            g.first_col = static_cast<int>(total - columns);
            g.columns = static_cast<int>(columns);
            for (int j = 0; j < g.columns; ++j) t.col_indices.push_back(g.first_col + j);
            t.group_of.emplace(key, t.groups.size());
            t.groups.push_back(std::move(g));
        }
    }
    return total;
}

// Adds a term's coding for one combination of factor levels and covariate values: add(column, value) for the
// non-zero entries. False when the combination does not occur in the data.
template <class Add>
bool code_term(const TermSpec& t, const std::vector<int>& level, const std::vector<double>& cov, Add add) {
    double scale = 1.0;
    for (int c : t.covariates) scale *= cov[static_cast<std::size_t>(c)];
    std::vector<int> key;
    for (int f : t.nest) key.push_back(level[static_cast<std::size_t>(f)]);
    const auto it = t.group_of.find(key);
    if (it == t.group_of.end()) return false;
    const auto& g = t.groups[it->second];
    std::vector<std::pair<int, double>> entries = {{0, scale}};
    for (std::size_t a = 0; a < t.factors.size(); ++a) {
        const auto& lv = g.levels[a];
        const auto pos = std::lower_bound(lv.begin(), lv.end(), level[static_cast<std::size_t>(t.factors[a])]);
        if (pos == lv.end() || *pos != level[static_cast<std::size_t>(t.factors[a])]) return false;
        const int width = static_cast<int>(lv.size()) - 1;
        const int idx = static_cast<int>(pos - lv.begin());
        std::vector<std::pair<int, double>> next;
        for (const auto& [col, v] : entries) {
            if (idx < width) {
                next.emplace_back(col * width + idx, v);
            } else {
                for (int j = 0; j < width; ++j) next.emplace_back(col * width + j, -v);
            }
        }
        entries = std::move(next);
    }
    for (const auto& [col, v] : entries) add(g.first_col + col, v);
    return true;
}

std::vector<int> observed_levels(const std::vector<FactorInfo>& factors, std::size_t row) {
    std::vector<int> out;
    for (const auto& f : factors) out.push_back(f.obs_level[row]);
    return out;
}

// Sum-to-zero design matrix: intercept, then the columns of every term. The terms must be laid out already.
LinearModelDesign build_linear_design(const std::vector<double>& y_vec, const std::vector<FactorInfo>& factors,
                                      const std::vector<std::string>& cov_names,
                                      const std::vector<std::vector<double>>& cov_cols, std::vector<TermSpec> terms, int columns) {
    LinearModelDesign d;
    d.factors = factors;
    d.terms = std::move(terms);
    const std::size_t n = y_vec.size();
    d.y = Eigen::Map<const Eigen::VectorXd>(y_vec.data(), static_cast<Eigen::Index>(n));
    // Covariates are not centred, so coefficients are ordinary slopes; the means are kept for LS means.
    for (const auto& col : cov_cols) {
        d.cov_means.push_back(std::accumulate(col.begin(), col.end(), 0.0) / static_cast<double>(n));
    }

    d.X = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), columns);
    d.X.col(0).setOnes();
    std::vector<double> cov(cov_cols.size());
    for (std::size_t i = 0; i < n; ++i) {
        const auto level = observed_levels(factors, i);
        for (std::size_t c = 0; c < cov_cols.size(); ++c) cov[c] = cov_cols[c][i];
        for (const auto& t : d.terms) {
            code_term(t, level, cov, [&](int j, double v) { d.X(static_cast<Eigen::Index>(i), j) = v; });
        }
    }

    d.param_names.assign(static_cast<std::size_t>(columns), "Intercept");
    for (const auto& t : d.terms) {
        std::string prefix;
        for (int c : t.covariates) prefix += (prefix.empty() ? "" : "*") + cov_names[static_cast<std::size_t>(c)];
        for (const auto& g : t.groups) {
            std::string within;
            for (std::size_t k = 0; k < t.nest.size(); ++k) {
                const auto& f = factors[static_cast<std::size_t>(t.nest[k])];
                within += (within.empty() ? "" : " ") + f.name + "[" + f.levels[static_cast<std::size_t>(g.nest_levels[k])] + "]";
            }
            for (int j = 0; j < g.columns; ++j) {
                std::string name;
                int rest = j;
                for (std::size_t a = t.factors.size(); a-- > 0;) {
                    const auto& f = factors[static_cast<std::size_t>(t.factors[a])];
                    const int width = static_cast<int>(g.levels[a].size()) - 1;
                    const int lv = g.levels[a][static_cast<std::size_t>(rest % width)];
                    rest /= width;
                    name = f.name + "[" + f.levels[static_cast<std::size_t>(lv)] + "]" + (name.empty() ? "" : "*") + name;
                }
                if (!prefix.empty()) name = prefix + (name.empty() ? "" : "*") + name;
                if (!within.empty()) name += "(" + within + ")";
                d.param_names[static_cast<std::size_t>(g.first_col + j)] = name;
            }
        }
    }
    return d;
}

std::string trimmed(const std::string& s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    return a == std::string::npos ? std::string{} : s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

// Splits at any of the separators, but not inside parentheses.
std::vector<std::string> split_outside(const std::string& s, const std::string& separators) {
    std::vector<std::string> out(1);
    int depth = 0;
    for (char ch : s) {
        if (ch == '(') ++depth;
        if (ch == ')') --depth;
        if (depth == 0 && separators.find(ch) != std::string::npos) out.emplace_back();
        else out.back() += ch;
    }
    std::vector<std::string> kept;
    for (const auto& part : out) {
        if (!trimmed(part).empty()) kept.push_back(trimmed(part));
    }
    return kept;
}

// Effects as in the specification: A, A*C, B(A), C(B A), A*A for covariates. Names are column names, or the letters
// A, B, C, ... given to the factors and then the covariates in the order they were entered.
st::core::Result<std::vector<TermSpec>> parse_effects(const std::string& text, const std::vector<FactorInfo>& factors,
                                                      const std::vector<std::string>& cov_names) {
    using st::core::ErrorCode;
    using st::core::make_error;
    const int n_factors = static_cast<int>(factors.size());
    std::vector<std::string> names;
    for (const auto& f : factors) names.push_back(f.name);
    names.insert(names.end(), cov_names.begin(), cov_names.end());
    auto find_name = [&](const std::string& token) {
        for (std::size_t i = 0; i < names.size(); ++i) {
            if (names[i] == token) return static_cast<int>(i);
        }
        if (token.size() == 1) {
            const int letter = std::toupper(static_cast<unsigned char>(token[0])) - 'A';
            if (letter >= 0 && letter < static_cast<int>(names.size())) return letter;
        }
        return -1;
    };
    auto unknown = [&](const std::string& token) {
        return make_error(ErrorCode::InvalidArgument,
                          "Unknown name '" + token + "' in Effects; use the names of the chosen factors and covariates, or A, B, C, ... in their order");
    };

    std::vector<TermSpec> out;
    std::set<std::pair<std::vector<int>, std::vector<int>>> seen;
    for (const auto& effect : split_outside(text, ",;\n")) {
        TermSpec t;
        std::vector<int> atoms;
        if (const int whole = find_name(effect); whole >= 0) {
            atoms.push_back(whole);
        } else {
            for (const auto& part : split_outside(effect, "*")) {
                std::string name = part;
                if (const int direct = find_name(part); direct >= 0) {
                    atoms.push_back(direct);
                    continue;
                }
                const auto open = part.find('(');
                if (open != std::string::npos) {
                    if (part.back() != ')') return make_error(ErrorCode::InvalidArgument, "Unbalanced parentheses in Effects: " + effect);
                    name = trimmed(part.substr(0, open));
                    const std::string inner = trimmed(part.substr(open + 1, part.size() - open - 2));
                    std::vector<std::string> outer = {inner};
                    if (find_name(inner) < 0) outer = split_outside(inner, ",*");
                    if (outer.size() == 1 && find_name(outer[0]) < 0) outer = split_outside(inner, " ");
                    if (outer.empty()) return make_error(ErrorCode::InvalidArgument, "Nothing between the parentheses in " + effect);
                    for (const auto& o : outer) {
                        const int f = find_name(o);
                        if (f < 0) return unknown(o);
                        if (f >= n_factors) return make_error(ErrorCode::InvalidArgument, "A factor cannot be nested in the covariate " + names[static_cast<std::size_t>(f)]);
                        if (std::find(t.nest.begin(), t.nest.end(), f) == t.nest.end()) t.nest.push_back(f);
                    }
                }
                const int id = find_name(name);
                if (id < 0) return unknown(name);
                atoms.push_back(id);
            }
        }
        for (int id : atoms) {
            if (id >= n_factors) {
                t.covariates.push_back(id - n_factors);
            } else if (std::find(t.factors.begin(), t.factors.end(), id) != t.factors.end() ||
                       std::find(t.nest.begin(), t.nest.end(), id) != t.nest.end()) {
                return make_error(ErrorCode::InvalidArgument, "Factor " + names[static_cast<std::size_t>(id)] + " appears twice in " + effect);
            } else {
                t.factors.push_back(id);
            }
        }
        if (t.factors.empty() && !t.nest.empty()) {
            return make_error(ErrorCode::InvalidArgument, "Only a categorical factor can be nested: " + effect);
        }
        for (int c : t.covariates) t.label += (t.label.empty() ? "" : "*") + cov_names[static_cast<std::size_t>(c)];
        for (int f : t.factors) t.label += (t.label.empty() ? "" : "*") + factors[static_cast<std::size_t>(f)].name;
        if (!t.nest.empty()) {
            std::string within;
            for (int f : t.nest) within += (within.empty() ? "" : " ") + factors[static_cast<std::size_t>(f)].name;
            t.label += "(" + within + ")";
        }
        std::vector<int> key_f = t.factors, key_c = t.covariates;
        std::sort(key_f.begin(), key_f.end());
        std::vector<int> nest = t.nest;
        std::sort(nest.begin(), nest.end());
        key_f.push_back(-1);
        key_f.insert(key_f.end(), nest.begin(), nest.end());
        std::sort(key_c.begin(), key_c.end());
        if (!seen.emplace(key_f, key_c).second) return make_error(ErrorCode::InvalidArgument, "Effect entered twice: " + t.label);
        out.push_back(std::move(t));
    }
    if (out.empty()) return make_error(ErrorCode::InvalidArgument, "Effects does not name any effect");
    return out;
}

struct AnovaTermRow {
    std::string label;
    double ss_type3{kNaN};  // NaN when the hypothesis is not testable
    double ss_type1{0.0};
    int df{0};
    int nominal_df{0};
    double ms{kNaN};
    double den_ms{kNaN};  // error term of the F-test: the residual unless the model has random factors
    double den_df{0.0};
    FTest test;
};

struct AnovaFitSummary {
    LinearFit fit;
    std::vector<AnovaTermRow> rows;
    int df_error{0};
    int df_total{0};
    double sse{0.0};
    double mse{kNaN};
    double sst{0.0};
    double noise{0.0};
    double r_squared{kNaN};
    double adj_r_squared{kNaN};
    FTest overall;
};

AnovaFitSummary compute_anova_table(const LinearModelDesign& d, st::core::JobContext& job) {
    AnovaFitSummary res;
    const int n = static_cast<int>(d.X.rows());
    const int p = static_cast<int>(d.X.cols());
    res.fit = fit_linear(d.X, d.y, true, job);
    const double y_max = d.y.cwiseAbs().maxCoeff();
    res.noise = ss_noise(n, y_max);
    res.sse = res.fit.sse;
    res.df_error = n - res.fit.rank;
    res.df_total = n - 1;
    res.sst = (d.y.array() - d.y.mean()).square().sum();
    if (res.df_error > 0) res.mse = res.sse / res.df_error;
    if (res.sst > res.noise) {
        res.r_squared = std::clamp(1.0 - res.sse / res.sst, 0.0, 1.0);
        if (res.df_error > 0) res.adj_r_squared = 1.0 - res.mse / (res.sst / res.df_total);
    }
    res.overall = f_test(std::max(0.0, res.sst - res.sse), res.fit.rank - 1.0, res.sse, res.df_error, res.noise);

    // Type I: squared projections of y, grouped by term
    std::vector<double> ss1(static_cast<std::size_t>(p), 0.0);
    for (std::size_t j = 0; j < res.fit.kept.size(); ++j) {
        const double e = res.fit.effects(static_cast<Eigen::Index>(j));
        ss1[static_cast<std::size_t>(res.fit.kept[j])] = e * e;
    }

    for (const auto& term : d.terms) {
        if (job.is_cancelled()) break;
        AnovaTermRow row;
        row.label = term.label;
        row.nominal_df = static_cast<int>(term.col_indices.size());
        for (int ci : term.col_indices) row.ss_type1 += ss1[static_cast<std::size_t>(ci)];

        // Type III: how much the error grows when this term is dropped from the full model
        double growth = 0.0;
        if (res.fit.aliased.empty()) {
            // Full rank: the same quantity is b' V^-1 b for the term's coefficients b with covariance V
            row.df = row.nominal_df;
            Eigen::MatrixXd V(row.df, row.df);
            Eigen::VectorXd b(row.df);
            for (int i = 0; i < row.df; ++i) {
                const int ci = term.col_indices[static_cast<std::size_t>(i)];
                b(i) = res.fit.beta(ci);
                for (int j = 0; j < row.df; ++j) V(i, j) = res.fit.xtx_inv(ci, term.col_indices[static_cast<std::size_t>(j)]);
            }
            growth = b.dot(V.llt().solve(b));
        } else {
            const std::set<int> drop(term.col_indices.begin(), term.col_indices.end());
            std::vector<int> keep;
            for (int j = 0; j < p; ++j) {
                if (drop.count(j) == 0) keep.push_back(j);
            }
            const auto reduced = fit_linear(subset_columns(res.fit.reduced_X, keep), res.fit.reduced_y, false, job);
            row.df = std::max(0, res.fit.rank - reduced.rank);
            growth = reduced.sse - res.fit.reduced_sse;
        }
        row.den_ms = res.mse;
        row.den_df = res.df_error;
        if (row.df > 0) {
            row.ss_type3 = std::max(0.0, growth);
            row.ms = row.ss_type3 / row.df;
            row.test = f_test(row.ss_type3, row.df, res.sse, res.df_error, res.noise);
        }
        res.rows.push_back(std::move(row));
    }
    return res;
}

st::core::Result<std::vector<FactorInfo>> extract_factors(
    const st::model::DataBook& databook,
    const std::vector<std::string>& fnames,
    const std::vector<std::size_t>& valid_rows) {
    std::vector<FactorInfo> out;
    out.reserve(fnames.size());
    for (const auto& fn : fnames) {
        const auto* col = databook.resolve_column(fn);
        if (!col) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Factor column not found: " + fn);
        }
        FactorInfo fi;
        fi.name = col->name;
        std::map<std::string, int> lvl_map;
        std::vector<std::string> found;
        fi.obs_level.reserve(valid_rows.size());
        for (std::size_t r : valid_rows) {
            const std::string lbl = format_factor_value(*col, r);
            const auto [it, added] = lvl_map.emplace(lbl, static_cast<int>(found.size()));
            if (added) found.push_back(lbl);
            fi.obs_level.push_back(it->second);
        }
        const auto order = level_order(found);
        std::vector<int> remap(order.size(), 0);
        for (std::size_t i = 0; i < order.size(); ++i) {
            remap[order[i]] = static_cast<int>(i);
            fi.levels.push_back(found[order[i]]);
        }
        for (int& lv : fi.obs_level) lv = remap[static_cast<std::size_t>(lv)];
        out.push_back(std::move(fi));
    }
    return out;
}

// Expected mean squares of a model with random factors (Hartley's synthesis), error terms and variance components.
struct ErrorTerms {
    std::vector<std::size_t> random;           // indices of the random terms
    std::vector<std::vector<double>> ems;      // per term: coefficient of each random term's variance component
    std::vector<std::string> denominator;      // per term, as a combination of numbered mean squares
    std::vector<double> component;             // estimated variance of each random term
};

// The Type III sum of squares of a term is y'By with B a projection of rank df. Applied to the indicator columns z of
// a random term's cells it gives the coefficient sum(z'Bz) / df of that term's variance in the expected mean square.
ErrorTerms random_model_tests(const LinearModelDesign& d, AnovaFitSummary& fit, st::core::JobContext& job) {
    ErrorTerms out;
    for (std::size_t t = 0; t < d.terms.size(); ++t) {
        if (d.terms[t].random) out.random.push_back(t);
    }
    const Eigen::Index n = d.X.rows();
    const Eigen::Index r = fit.fit.rank;
    const std::size_t k = out.random.size();

    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(subset_columns(d.X, fit.fit.kept));
    job.throw_if_cancelled();
    const Eigen::MatrixXd Q = qr.householderQ() * Eigen::MatrixXd::Identity(n, r);
    std::vector<Eigen::MatrixXd> cells;  // Q'Z for every random term
    for (std::size_t t : out.random) {
        std::map<std::vector<int>, Eigen::Index> index;
        std::vector<Eigen::Index> cell(static_cast<std::size_t>(n));
        for (Eigen::Index i = 0; i < n; ++i) {
            std::vector<int> key;
            for (int f : d.terms[t].all_factors()) key.push_back(d.factors[static_cast<std::size_t>(f)].obs_level[static_cast<std::size_t>(i)]);
            cell[static_cast<std::size_t>(i)] = index.emplace(key, static_cast<Eigen::Index>(index.size())).first->second;
        }
        Eigen::MatrixXd W = Eigen::MatrixXd::Zero(r, static_cast<Eigen::Index>(index.size()));
        for (Eigen::Index i = 0; i < n; ++i) W.col(cell[static_cast<std::size_t>(i)]) += Q.row(i).transpose();
        cells.push_back(std::move(W));
        job.throw_if_cancelled();
    }

    const bool full_rank = fit.fit.aliased.empty();
    Eigen::MatrixXd dual, reduced;
    if (full_rank) {
        const Eigen::MatrixXd R = qr.matrixQR().topRows(r).template triangularView<Eigen::Upper>();
        dual = R.transpose().triangularView<Eigen::Lower>().solve(Eigen::MatrixXd::Identity(r, r));
    } else {
        reduced = Q.transpose() * d.X;
    }
    out.ems.assign(d.terms.size(), std::vector<double>(k, 0.0));
    for (std::size_t t = 0; t < d.terms.size(); ++t) {
        job.throw_if_cancelled();
        const auto& row = fit.rows[t];
        if (row.df <= 0) continue;
        Eigen::MatrixXd basis;  // orthonormal, in the coordinates of Q
        if (full_rank) {
            const Eigen::HouseholderQR<Eigen::MatrixXd> h(subset_columns(dual, d.terms[t].col_indices));
            basis = h.householderQ() * Eigen::MatrixXd::Identity(r, row.df);
        } else {
            const std::set<int> drop(d.terms[t].col_indices.begin(), d.terms[t].col_indices.end());
            std::vector<int> others;
            for (int j = 0; j < static_cast<int>(d.X.cols()); ++j) {
                if (drop.count(j) == 0) others.push_back(j);
            }
            const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> h(subset_columns(reduced, others));
            Eigen::MatrixXd last = Eigen::MatrixXd::Zero(r, row.df);
            last.bottomRows(row.df).setIdentity();
            basis = h.householderQ() * last;
        }
        for (std::size_t q = 0; q < k; ++q) {
            const double coef = (basis.transpose() * cells[q]).squaredNorm() / row.df;
            out.ems[t][q] = coef > 1e-9 * static_cast<double>(n) ? coef : 0.0;
        }
    }

    // Mean squares that can serve as error terms: the testable random terms and the residual (last).
    std::vector<std::size_t> usable;
    for (std::size_t q = 0; q < k; ++q) {
        if (fit.rows[out.random[q]].df > 0) usable.push_back(q);
    }
    const std::size_t residual_number = d.terms.size() + 1;
    out.denominator.assign(d.terms.size(), "");
    for (std::size_t t = 0; t < d.terms.size(); ++t) {
        auto& row = fit.rows[t];
        if (row.df <= 0) continue;
        std::vector<std::size_t> sources;  // positions in out.random
        for (std::size_t q : usable) {
            if (out.random[q] != t) sources.push_back(q);
        }
        const auto m = static_cast<Eigen::Index>(sources.size());
        const auto unknowns = m + 1;
        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(k) + 1, unknowns);
        Eigen::VectorXd target = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(k) + 1);
        for (std::size_t q = 0; q < k; ++q) {
            const auto eq = static_cast<Eigen::Index>(q);
            for (Eigen::Index j = 0; j < m; ++j) A(eq, j) = out.ems[out.random[sources[static_cast<std::size_t>(j)]]][q];
            if (out.random[q] != t) target(eq) = out.ems[t][q];
        }
        A.row(static_cast<Eigen::Index>(k)).setOnes();
        target(static_cast<Eigen::Index>(k)) = 1.0;
        const Eigen::VectorXd w = A.completeOrthogonalDecomposition().solve(target);
        row.den_ms = kNaN;
        row.den_df = 0.0;
        row.test = {};
        if ((A * w - target).cwiseAbs().maxCoeff() > 1e-7 * std::max(1.0, target.cwiseAbs().maxCoeff())) {
            out.denominator[t] = "none available";
            continue;
        }
        double ms = 0.0, spread = 0.0;
        for (Eigen::Index j = 0; j < unknowns; ++j) {
            if (std::abs(w(j)) < 1e-7) continue;
            const bool is_residual = j == m;
            const std::size_t term = is_residual ? 0 : out.random[sources[static_cast<std::size_t>(j)]];
            const double part = w(j) * (is_residual ? fit.mse : fit.rows[term].ms);
            ms += part;
            spread += part * part / (is_residual ? fit.df_error : fit.rows[term].df);
            const std::string number = "(" + std::to_string(is_residual ? residual_number : term + 1) + ")";
            const bool unit = std::abs(std::abs(w(j)) - 1.0) < 1e-7;
            out.denominator[t] += (w(j) < 0.0 ? "-" : (out.denominator[t].empty() ? "" : "+")) +
                                  (unit ? "" : fmt_num(std::abs(w(j)), 5)) + number;
        }
        if (!(ms > 0.0)) continue;  // a negative combination of mean squares cannot be an error term
        row.den_ms = ms;
        row.den_df = ms * ms / spread;  // Satterthwaite
        row.test = f_test(row.ss_type3, row.df, ms * row.den_df, row.den_df, fit.noise);
    }

    // Method of moments: mean squares of the random terms equal their expected values.
    out.component.assign(k, kNaN);
    const auto u = static_cast<Eigen::Index>(usable.size());
    bool determined = u > 0;
    Eigen::MatrixXd A(u, u);
    Eigen::VectorXd b(u);
    for (Eigen::Index i = 0; i < u; ++i) {
        const std::size_t term = out.random[usable[static_cast<std::size_t>(i)]];
        b(i) = fit.rows[term].ms - fit.mse;
        for (Eigen::Index j = 0; j < u; ++j) A(i, j) = out.ems[term][usable[static_cast<std::size_t>(j)]];
        for (std::size_t q = 0; q < k; ++q) {
            if (fit.rows[out.random[q]].df <= 0 && out.ems[term][q] > 0.0) determined = false;  // confounded component
        }
    }
    if (determined) {
        const Eigen::FullPivLU<Eigen::MatrixXd> lu(A);
        if (lu.isInvertible()) {
            const Eigen::VectorXd s = lu.solve(b);
            for (Eigen::Index i = 0; i < u; ++i) out.component[usable[static_cast<std::size_t>(i)]] = s(i);
        }
    }
    return out;
}

struct LsMean {
    double mean{kNaN};
    double se{kNaN};
};

// Adjusted mean of a term's level combination: every term made up only of its factors takes its value there, other
// factors are averaged over their levels, and covariates are at their means. NaN when the design does not determine
// it (for example a level that never occurs with some other level).
LsMean ls_mean(const LinearModelDesign& d, const AnovaFitSummary& fit, std::size_t term, const std::vector<int>& level) {
    Eigen::VectorXd x0 = Eigen::VectorXd::Zero(d.X.cols());
    x0(0) = 1.0;
    const auto own = d.terms[term].all_factors();
    for (const auto& t : d.terms) {
        const auto needed = t.all_factors();
        const bool inside = std::all_of(needed.begin(), needed.end(), [&](int f) { return std::find(own.begin(), own.end(), f) != own.end(); });
        if (inside && !code_term(t, level, d.cov_means, [&](int j, double v) { x0(j) = v; })) return {};
    }
    if (!fit.fit.estimable(x0)) return {};
    const double q = x0.dot(fit.fit.xtx_inv * x0);
    return {x0.dot(fit.fit.beta), std::sqrt(std::max(q * fit.rows[term].den_ms, 0.0))};
}

TableOutput compute_ls_means_table(const LinearModelDesign& d, const AnovaFitSummary& fit, double conf_pct,
                                   bool interactions, st::core::JobContext& job) {
    TableOutput t;
    t.key = "ls_means";
    t.title = "Least Squares (Adjusted) Means";
    t.headers = {"Factor", "Level", "LS Mean", "Std. Error", "Lower Limit", "Upper Limit"};
    bool missing = false;
    for (std::size_t k = 0; k < d.terms.size(); ++k) {
        const auto& term = d.terms[k];
        const std::size_t crossed = term.factors.size();
        if (crossed == 0 || !term.covariates.empty() || crossed > (interactions ? 2U : 1U)) continue;
        const double df = fit.rows[k].den_df;
        const double t_crit = df > 0.0 ? st::math::t_quantile(0.5 + conf_pct / 200.0, df) : kNaN;
        std::vector<int> level(d.factors.size(), 0);
        auto name = [&](int f) {
            const auto fi = static_cast<std::size_t>(f);
            return d.factors[fi].levels[static_cast<std::size_t>(level[fi])];
        };
        for (const auto& g : term.groups) {
            job.throw_if_cancelled();
            for (std::size_t i = 0; i < term.nest.size(); ++i) level[static_cast<std::size_t>(term.nest[i])] = g.nest_levels[i];
            const std::vector<int> single = {0};
            for (int a : g.levels[0]) {
                level[static_cast<std::size_t>(term.factors[0])] = a;
                for (int b : crossed == 2 ? g.levels[1] : single) {
                    if (crossed == 2) level[static_cast<std::size_t>(term.factors[1])] = b;
                    std::string label = name(term.factors[0]) + (crossed == 2 ? ", " + name(term.factors[1]) : "");
                    std::string within;
                    for (int f : term.nest) within += (within.empty() ? "" : ", ") + name(f);
                    if (!within.empty()) label += " (" + within + ")";
                    const auto m = ls_mean(d, fit, k, level);
                    missing = missing || std::isnan(m.mean);
                    t.rows.push_back({cell_str(term.label), cell_str(label), cell_num(m.mean), cell_num(m.se),
                                      cell_num(m.mean - t_crit * m.se), cell_num(m.mean + t_crit * m.se)});
                }
            }
        }
    }
    if (missing) {
        t.footnotes.push_back("Blank: this mean cannot be estimated because some combinations of factor levels have no data.");
    }
    return t;
}

// Expected mean squares, error terms and variance components, numbered from (1) in table order; the residual is last.
void add_random_model_tables(ProcedureOutput& out, const ProcedureRequest& req, const LinearModelDesign& d,
                             const AnovaFitSummary& fit, const ErrorTerms& e) {
    const std::string residual = "(" + std::to_string(d.terms.size() + 1) + ")";
    if (req.output_enabled("ems")) {
        TableOutput t;
        t.key = "ems";
        t.title = "Expected Mean Squares";
        t.headers = {"Source", "Number", "Expected Mean Square"};
        int fixed = 0;
        for (std::size_t i = 0; i < d.terms.size(); ++i) {
            std::string text = residual;
            for (std::size_t q = 0; q < e.random.size(); ++q) {
                if (e.ems[i][q] > 0.0) text += "+" + fmt_num(e.ems[i][q], 5) + "(" + std::to_string(e.random[q] + 1) + ")";
            }
            if (!d.terms[i].random) text += "+Q" + std::to_string(++fixed);
            t.rows.push_back({cell_str(d.terms[i].label), cell_str("(" + std::to_string(i + 1) + ")"),
                              fit.rows[i].df > 0 ? cell_str(text) : cell_blank()});
        }
        t.rows.push_back({cell_str("Residual"), cell_str(residual), cell_str(residual)});
        t.footnotes.push_back("(j) is the variance component of source j; Q marks a contribution of fixed effects.");
        out.tables.push_back(std::move(t));
    }
    if (req.output_enabled("f_denominators")) {
        TableOutput t;
        t.key = "f_denominators";
        t.title = "F-Test Denominators";
        t.headers = {"Source", "DF", "Mean Square", "Denominator"};
        for (std::size_t i = 0; i < d.terms.size(); ++i) {
            const auto& r = fit.rows[i];
            t.rows.push_back({cell_str(r.label), r.den_df > 0.0 ? cell_num(r.den_df) : cell_blank(), cell_num(r.den_ms), cell_str(e.denominator[i])});
        }
        t.footnotes.push_back("Combined mean squares have approximate degrees of freedom (Satterthwaite).");
        out.tables.push_back(std::move(t));
    }
    bool negative = false;
    TableOutput t;
    t.key = "variance_components";
    t.title = "Variance Components";
    t.headers = {"Source", "Estimate"};
    for (std::size_t q = 0; q < e.random.size(); ++q) {
        const auto& label = d.terms[e.random[q]].label;
        negative = negative || e.component[q] < 0.0;
        out.scalars["var_" + label] = e.component[q];
        t.rows.push_back({cell_str(label), cell_num(e.component[q])});
    }
    out.scalars["var_Residual"] = fit.mse;
    t.rows.push_back({cell_str("Residual"), cell_num(fit.mse)});
    t.footnotes.push_back("Method of moments: mean squares set equal to their expected values.");
    if (negative) t.footnotes.push_back("A negative estimate means the component is indistinguishable from zero.");
    if (req.output_enabled("variance_components")) out.tables.push_back(std::move(t));
}

// Shared analysis behind ANOVA and GLM.
struct LinearModelConfig {
    std::string id;
    std::string title;
    int default_order{2};
    bool coefficients{false};
    bool means_plot{false};
    bool random_factors{false};  // accepts the Effects option and the RandomFactors input
};

st::core::Result<ProcedureOutput> run_linear_model(const st::model::DataBook& databook,
                                                   const ProcedureRequest& req,
                                                   st::core::JobContext& job,
                                                   const LinearModelConfig& cfg) {
    using st::core::ErrorCode;
    using st::core::make_error;
    if (job.is_cancelled()) return make_error(ErrorCode::Cancelled, "Cancelled");
    const std::string yname = req.input_str("Y", req.input_str("Data"));
    const auto* ycol = databook.resolve_column(yname);
    auto fnames = req.input_list("Factors");
    if (fnames.empty()) fnames = req.input_list("Groups");
    const auto cnames = req.input_list("Covariates");
    if (!ycol || (fnames.empty() && cnames.empty())) {
        return make_error(ErrorCode::InvalidArgument,
                          cfg.id + " requires Y and at least one factor" + (cfg.coefficients ? " or covariate" : ""));
    }

    std::vector<const st::model::Column*> fcols, ccols;
    std::vector<std::string> cov_names;
    std::size_t max_rows = ycol->size();
    for (const auto& fn : fnames) {
        const auto* fc = databook.resolve_column(fn);
        if (!fc) return make_error(ErrorCode::InvalidArgument, "Factor column not found: " + fn);
        fcols.push_back(fc);
        max_rows = std::min(max_rows, fc->size());
    }
    for (const auto& cn : cnames) {
        const auto* cc = databook.resolve_column(cn);
        if (!cc) return make_error(ErrorCode::InvalidArgument, "Covariate column not found: " + cn);
        ccols.push_back(cc);
        cov_names.push_back(cc->name);
        max_rows = std::min(max_rows, cc->size());
    }

    std::vector<double> y_vec;
    std::vector<std::size_t> valid_rows;
    std::vector<std::vector<double>> cov_data(ccols.size());
    for (std::size_t i = 0; i < max_rows; ++i) {
        if (req.is_row_excluded(i)) continue;
        const double yv = ycol->as_double(i);
        bool ok = st::core::is_finite_data(yv);
        for (const auto* fc : fcols) ok = ok && !fc->is_missing(i);
        for (const auto* cc : ccols) ok = ok && st::core::is_finite_data(cc->as_double(i));
        if (!ok) continue;
        y_vec.push_back(yv);
        valid_rows.push_back(i);
        for (std::size_t c = 0; c < ccols.size(); ++c) cov_data[c].push_back(ccols[c]->as_double(i));
    }
    if (y_vec.size() < 3) {
        return make_error(ErrorCode::InsufficientData,
                          "Only " + std::to_string(y_vec.size()) + " complete rows; at least 3 are needed");
    }

    auto fres = extract_factors(databook, fnames, valid_rows);
    if (!fres) return fres.error();
    const std::string effects = cfg.random_factors ? trimmed(req.option_str("Effects")) : std::string{};
    ProcedureOutput out;
    std::vector<FactorInfo> factors;
    for (auto& fi : *fres) {
        if (fi.levels.size() < 2 && effects.empty()) {
            out.warnings.push_back("Factor '" + fi.name + "' has only one level in the rows used and was left out.");
        } else {
            factors.push_back(std::move(fi));
        }
    }
    if (factors.empty() && ccols.empty()) {
        return make_error(ErrorCode::InsufficientData, "Every factor has only one level in the rows used");
    }

    const double conf_pct = get_confidence_pct(req);
    const std::size_t n = y_vec.size();
    double main_cols = 1.0 + static_cast<double>(ccols.size());
    for (const auto& fi : factors) main_cols += static_cast<double>(fi.levels.size()) - 1.0;
    std::set<int> random;
    if (cfg.random_factors) {
        for (const auto& name : req.input_list("RandomFactors")) {
            const auto* col = databook.resolve_column(name);
            const auto it = std::find_if(factors.begin(), factors.end(), [&](const auto& f) { return col && f.name == col->name; });
            const bool dropped_factor = std::any_of(fcols.begin(), fcols.end(), [&](const auto* f) { return f == col; });
            if (it != factors.end()) random.insert(static_cast<int>(it - factors.begin()));
            else if (!dropped_factor) return make_error(ErrorCode::InvalidArgument, "Random factor " + name + " is not one of the Factors");
        }
    }
    const std::string no_error_df =
        "No residual degrees of freedom: the model needs more rows than parameters (rows = " + std::to_string(n) +
        "). Check for a factor that identifies individual rows.";
    const bool row_ids = effects.empty() && std::any_of(factors.begin(), factors.end(), [&](const auto& fi) { return fi.levels.size() >= n; });
    if (row_ids || (effects.empty() ? main_cols : 0.0) > 2.0 * static_cast<double>(n) + 100.0) return make_error(ErrorCode::InsufficientData, no_error_df);

    bool interactions = req.option_int("MaxOrder", cfg.default_order) >= 2 && factors.size() >= 2;
    const std::string dropped =
        "Two-way interactions were left out: with them the model has no residual degrees of freedom.";
    if (interactions && interaction_columns(factors) > std::max(4.0 * static_cast<double>(n), 2000.0)) {
        interactions = false;
        out.warnings.push_back(dropped);
    }
    std::vector<TermSpec> terms;
    if (effects.empty()) {
        terms = standard_terms(factors, cov_names, interactions);
    } else {
        interactions = false;
        auto parsed = parse_effects(effects, factors, cov_names);
        if (!parsed) return parsed.error();
        terms = std::move(*parsed);
    }
    double columns = lay_out_terms(terms, factors, n);
    if (!effects.empty()) {
        if (columns > std::max(4.0 * static_cast<double>(n), 2000.0)) return make_error(ErrorCode::InsufficientData, no_error_df);
        for (const auto& t : terms) {
            if (t.col_indices.empty()) out.warnings.push_back("Effect '" + t.label + "' has only one level in the rows used and was left out.");
        }
        terms.erase(std::remove_if(terms.begin(), terms.end(), [](const auto& t) { return t.col_indices.empty(); }), terms.end());
        if (terms.empty()) return make_error(ErrorCode::InsufficientData, "Every effect has only one level in the rows used");
    }
    for (auto& t : terms) {
        const auto used = t.all_factors();
        t.random = std::any_of(used.begin(), used.end(), [&](int f) { return random.count(f) > 0; });
        if (t.random && !t.covariates.empty()) {
            return make_error(ErrorCode::InvalidArgument, "Random slopes are not supported: " + t.label + " multiplies a covariate by a random factor");
        }
    }
    auto design = build_linear_design(y_vec, factors, cov_names, cov_data, terms, static_cast<int>(columns));
    auto fit = compute_anova_table(design, job);
    if (fit.df_error == 0 && interactions) {
        out.warnings.push_back(dropped);
        terms.erase(std::remove_if(terms.begin(), terms.end(), [](const auto& t) { return t.factors.size() > 1; }), terms.end());
        columns = lay_out_terms(terms, factors, n);
        design = build_linear_design(y_vec, factors, cov_names, cov_data, terms, static_cast<int>(columns));
        fit = compute_anova_table(design, job);
    }
    if (job.is_cancelled()) return make_error(ErrorCode::Cancelled, "Cancelled");
    if (fit.df_error == 0) return make_error(ErrorCode::InsufficientData, no_error_df);

    out.procedure_id = cfg.id;
    out.title = cfg.title + ": " + ycol->name;
    const bool has_random = std::any_of(design.terms.begin(), design.terms.end(), [](const auto& t) { return t.random; });
    ErrorTerms error_terms;
    if (has_random) error_terms = random_model_tests(design, fit, job);

    std::string untestable, partial;
    for (const auto& r : fit.rows) {
        if (r.df == 0) untestable += (untestable.empty() ? "" : ", ") + r.label;
        else if (r.df < r.nominal_df) partial += (partial.empty() ? "" : ", ") + r.label;
        out.scalars["f_" + r.label] = r.test.f;
        out.scalars["p_" + r.label] = r.test.p;
        out.scalars["ss3_" + r.label] = r.ss_type3;
        out.scalars["df_" + r.label] = r.df;
        if (has_random) {
            out.scalars["error_ms_" + r.label] = r.den_ms;
            out.scalars["error_df_" + r.label] = r.den_df;
        }
    }
    if (!untestable.empty()) {
        out.warnings.push_back("Not testable, because other terms explain the same differences: " + untestable + ".");
    }
    if (!partial.empty()) {
        out.warnings.push_back("Some level combinations have no data. The Type III test covers only part of these terms: " +
                               partial + ".");
    }

    if (req.output_enabled("anova")) {
        TableOutput t;
        t.key = "anova";
        t.title = "Analysis of Variance (Type III Sum of Squares)";
        t.headers = {"Source", "Type III SS", "Type I SS", "DF", "Mean Square", "F-Ratio", "P-Value"};
        for (const auto& r : fit.rows) {
            t.rows.push_back({
                cell_str(r.label), cell_num(r.ss_type3), cell_num(r.ss_type1),
                cell_int(r.df), cell_num(r.ms), cell_num(r.test.f), cell_num(r.test.p)
            });
        }
        t.rows.push_back({cell_str("Residual"), cell_num(fit.sse), cell_num(fit.sse),
                          cell_int(fit.df_error), cell_num(fit.mse), cell_blank(), cell_blank()});
        t.rows.push_back({cell_str("Total (corrected)"), cell_num(fit.sst), cell_num(fit.sst),
                          cell_int(fit.df_total), cell_blank(), cell_blank(), cell_blank()});
        t.footnotes.push_back("R-squared = " + fmt_num(fit.r_squared * 100.0, 4) +
                              "%, Adj R-squared = " + fmt_num(fit.adj_r_squared * 100.0, 4) +
                              "%, Overall F = " + fmt_num(fit.overall.f, 4) +
                              " (p = " + fmt_pval(fit.overall.p) + ")");
        if (!untestable.empty()) t.footnotes.push_back("Not testable: " + untestable);
        if (has_random) t.footnotes.push_back("The model has random factors: each F-ratio uses the error term listed under F-Test Denominators.");
        out.tables.push_back(std::move(t));
    }

    if (has_random) add_random_model_tables(out, req, design, fit, error_terms);

    const double t_crit = st::math::t_quantile(0.5 + conf_pct / 200.0, fit.df_error);
    if (cfg.coefficients && req.output_enabled("coefficients")) {
        TableOutput t;
        t.key = "coefficients";
        t.title = "Parameter Estimates";
        t.headers = {"Parameter", "Estimate", "Std. Error", "T-Statistic", "P-Value", "Lower Limit", "Upper Limit"};
        const std::set<int> aliased(fit.fit.aliased.begin(), fit.fit.aliased.end());
        for (Eigen::Index j = 0; j < fit.fit.beta.size(); ++j) {
            const std::string name = design.param_names[static_cast<std::size_t>(j)];
            if (aliased.count(static_cast<int>(j)) > 0) {
                t.rows.push_back({cell_str(name), cell_blank(), cell_blank(), cell_blank(), cell_blank(),
                                  cell_blank(), cell_blank()});
                continue;
            }
            const double b = fit.fit.beta(j);
            const bool exact = fit.sse <= fit.noise;
            const double se = exact ? 0.0 : std::sqrt(fit.mse * fit.fit.xtx_inv(j, j));
            const double x_max = std::max(design.X.col(j).cwiseAbs().maxCoeff(), 1e-300);
            const double tv = t_ratio(b, se, exact ? 1e3 * max_abs(y_vec) / x_max : 0.0);
            t.rows.push_back({
                cell_str(name), cell_num(b), cell_num(se), cell_num(tv),
                cell_num(p_from_t(tv, fit.df_error, Tail::TwoSided)),
                cell_num(b - t_crit * se), cell_num(b + t_crit * se)
            });
        }
        t.footnotes.push_back("Limits: " + fmt_num(conf_pct, 4) + "% confidence.");
        if (!aliased.empty()) {
            t.footnotes.push_back("Blank: the column is a linear combination of the ones above it, so it has no separate estimate.");
        }
        out.tables.push_back(std::move(t));
    }

    if (req.output_enabled("ls_means") && !design.factors.empty()) {
        out.tables.push_back(compute_ls_means_table(design, fit, conf_pct, has_random || !effects.empty(), job));
    }

    if (cfg.means_plot && req.output_enabled("means_plot") && !design.factors.empty()) {
        const auto& f0 = design.factors[0];
        std::vector<std::string> labels;
        std::vector<double> m, lo, hi;
        for (std::size_t lv = 0; lv < f0.levels.size(); ++lv) {
            std::vector<int> level(design.factors.size(), 0);
            level[0] = static_cast<int>(lv);
            const auto est = ls_mean(design, fit, design.cov_means.size(), level);  // covariates come first
            if (std::isnan(est.mean)) continue;
            labels.push_back(f0.levels[lv]);
            m.push_back(est.mean);
            lo.push_back(est.mean - t_crit * est.se);
            hi.push_back(est.mean + t_crit * est.se);
        }
        out.plots.push_back(make_means_interval_plot(
            "means_plot", "Means Plot: " + f0.name, f0.name, ycol->name, labels, m, lo, hi, design.y.mean()));
    }

    const std::vector<double> fitted(fit.fit.fitted.data(), fit.fit.fitted.data() + fit.fit.fitted.size());
    const std::vector<double> resid(fit.fit.residuals.data(), fit.fit.residuals.data() + fit.fit.residuals.size());
    if (req.output_enabled("resid_vs_fitted")) {
        PlotSpec rp;
        rp.key = "resid_vs_fitted";
        rp.title = "Residuals vs Fitted";
        rp.kind = PlotKind::Scatter;
        rp.x_label = "Fitted";
        rp.y_label = "Residual";
        PlotSeries pts;
        pts.name = "Residuals";
        pts.kind = PlotKind::Scatter;
        pts.color = "#2563EB";
        pts.row_indices = valid_rows;
        pts.x = fitted;
        pts.y = resid;
        rp.series.push_back(std::move(pts));
        rp.ref_lines.push_back({true, 0.0, "Zero", "#64748B", "dash"});
        out.plots.push_back(std::move(rp));
    }

    const std::size_t total_rows = sheet_rows(databook, yname);
    out.saveable_columns.push_back(make_saved("fitted", "FIT", total_rows, valid_rows, fitted));
    out.saveable_columns.push_back(make_saved("residuals", "RESID", total_rows, valid_rows, resid));

    out.scalars["n"] = static_cast<double>(n);
    out.scalars["sse"] = fit.sse;
    out.scalars["mse"] = fit.mse;
    out.scalars["sst"] = fit.sst;
    out.scalars["df_error"] = fit.df_error;
    out.scalars["r_squared"] = fit.r_squared;
    out.scalars["adj_r_squared"] = fit.adj_r_squared;
    out.scalars["f_stat"] = fit.overall.f;
    out.scalars["p_value"] = fit.overall.p;

    out.analysis_summary =
        cfg.title + " (" + ycol->name + ", N=" + std::to_string(n) + "): R^2 = " +
        fmt_num(fit.r_squared * 100.0, 4) + "%, MSE = " + fmt_num(fit.mse, 5) + ", F = " +
        fmt_num(fit.overall.f, 4) + " (p = " + fmt_pval(fit.overall.p) + ").";
    return out;
}

// -----------------------------------------------------------------------------
// 5. ANOVA — Multifactor ANOVA
// -----------------------------------------------------------------------------
class MultifactorAnovaProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "ANOVA",
            "Multifactor ANOVA",
            "Compare/Analysis of Variance/Multifactor ANOVA",
            "Compare",
            "Multifactor analysis of variance using sum-to-zero coding, reporting Type III and "
            "Type I sequential sums of squares, main effects, 2-way interactions, LS means, and residual diagnostics.",
            "Multifactor ANOVA.md",
            {"anova", "multifactor", "type iii", "interaction", "ls means"},
            {"MULTIFACTOR_ANOVA"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Numeric response column"},
            {"Factors", "Factors", InputKind::AnyColumnList, true, "Comma-separated factor column names"},
            {"Covariates", "Covariates", InputKind::NumericColumnList, false, "Optional quantitative covariates"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"MaxOrder", "Max Interaction Order", OptionKind::Int, 2, 1, 2, true, {},
             "1 = main effects only, 2 = main effects + 2-way interactions"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {},
             "Confidence level for LS means intervals"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"anova", "ANOVA Table (Type III & Type I)", OutputKind::Table, true, {}},
            {"ls_means", "Table of Least Squares Means", OutputKind::Table, true, {}},
            {"means_plot", "Main Effects Means Plot", OutputKind::Plot, true, {}},
            {"resid_vs_fitted", "Residuals vs Fitted", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"fitted", "Fitted Values", "FIT", "Model predicted values"},
            {"residuals", "Residuals", "RESID", "Model residuals"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        return run_linear_model(databook, req, job, {"ANOVA", "Multifactor ANOVA", 2, false, true});
    }
};

// -----------------------------------------------------------------------------
// 6. VARCOMPS — Variance Components Analysis (Nested / Random Effects)
// -----------------------------------------------------------------------------
class VarCompsProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "VARCOMPS",
            "Variance Components Analysis",
            "Compare/Analysis of Variance/Variance Components Analysis",
            "Compare",
            "Estimates random-effects variance components for one-way or nested multi-stage hierarchies "
            "using Method of Moments (ANOVA EMS), % total variance, and Intraclass Correlation (ICC).",
            "Variance Components Analysis.md",
            {"variance components", "random effects", "nested", "icc", "ems"},
            {"VARIANCE_COMPONENTS"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Numeric response column"},
            {"Factors", "Nested Factors (outer to inner)", InputKind::AnyColumnList, true,
             "Hierarchy of random factor columns from highest to lowest level"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"anova", "Nested ANOVA Table", OutputKind::Table, true, {}},
            {"components", "Variance Components", OutputKind::Table, true, {}},
            {"plot", "Variance Contributions Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const std::string yname = req.input_str("Y", req.input_str("Data"));
        auto fnames = req.input_list("Factors");
        if (fnames.empty()) {
            const std::string g = req.input_str("Group");
            if (!g.empty()) fnames.push_back(g);
        }
        const auto* ycol = databook.resolve_column(yname);
        if (!ycol || fnames.empty()) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "VARCOMPS requires Y and at least one Factor");
        }
        std::vector<const st::model::Column*> fcols;
        std::size_t max_rows = ycol->size();
        for (const auto& fn : fnames) {
            const auto* fc = databook.resolve_column(fn);
            if (!fc) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Factor column not found: " + fn);
            }
            fcols.push_back(fc);
            max_rows = std::min(max_rows, fc->size());
        }

        // Collect complete cases
        std::vector<double> y;
        std::vector<std::vector<std::string>> fkeys(fcols.size());
        for (std::size_t i = 0; i < max_rows; ++i) {
            if (req.is_row_excluded(i)) continue;
            const double yv = ycol->as_double(i);
            if (!st::core::is_finite_data(yv)) continue;
            bool ok = true;
            std::vector<std::string> row_k(fcols.size());
            for (std::size_t f = 0; f < fcols.size(); ++f) {
                if (fcols[f]->is_missing(i)) { ok = false; break; }
                row_k[f] = format_factor_value(*fcols[f], i);
            }
            if (!ok) continue;
            y.push_back(yv);
            for (std::size_t f = 0; f < fcols.size(); ++f) fkeys[f].push_back(row_k[f]);
        }

        const std::size_t n = y.size();
        const std::size_t L = fcols.size();
        if (n < 3) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "Insufficient observations for Variance Components Analysis");
        }

        double grand_mean = 0.0;
        for (double v : y) grand_mean += v;
        grand_mean /= static_cast<double>(n);
        double ss_total = 0.0;
        for (double v : y) ss_total += (v - grand_mean) * (v - grand_mean);

        // Group index of every observation at each stage; a group at stage s is a distinct path f0 | f1 | ... | fs.
        std::vector<std::vector<std::size_t>> gid(L, std::vector<std::size_t>(n, 0));
        std::vector<std::vector<double>> cnt(L), sum(L);
        for (std::size_t s = 0; s < L; ++s) {
            std::map<std::pair<std::size_t, std::string>, std::size_t> ids;
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t parent = (s > 0) ? gid[s - 1][i] : 0;
                const auto [it, added] = ids.emplace(std::make_pair(parent, fkeys[s][i]), cnt[s].size());
                if (added) {
                    cnt[s].push_back(0.0);
                    sum[s].push_back(0.0);
                }
                gid[s][i] = it->second;
                cnt[s][it->second] += 1.0;
                sum[s][it->second] += y[i];
            }
        }

        std::vector<double> ss_inc(L, 0.0), df_inc(L, 0.0), ms_inc(L, kNaN);
        double prev_ss = 0.0;
        double prev_g = 1.0;
        for (std::size_t s = 0; s < L; ++s) {
            double ss = 0.0;
            for (std::size_t g = 0; g < cnt[s].size(); ++g) {
                const double dev = sum[s][g] / cnt[s][g] - grand_mean;
                ss += cnt[s][g] * dev * dev;
            }
            ss_inc[s] = std::max(0.0, ss - prev_ss);
            df_inc[s] = static_cast<double>(cnt[s].size()) - prev_g;
            if (df_inc[s] > 0.0) ms_inc[s] = ss_inc[s] / df_inc[s];
            prev_ss = ss;
            prev_g = static_cast<double>(cnt[s].size());
        }
        const double ss_err = std::max(0.0, ss_total - prev_ss);
        const double df_err = static_cast<double>(n) - prev_g;
        const double ms_err = (df_err > 0.0) ? ss_err / df_err : 0.0;
        const bool has_error = df_err > 0.0;

        // Exact expected mean squares for any nested design:
        //   E(MS_s) = sigma^2_e + sum_{q >= s} k(s,q) sigma^2_q,   k(s,q) = [A(s,q) - A(s-1,q)] / df_s
        //   A(s,q)  = sum over stage-q groups j of n_j^2 / n(stage-s group containing j);  A(-1,q) = sum n_j^2 / N
        std::vector<std::vector<double>> A(L + 1, std::vector<double>(L, 0.0));
        for (std::size_t q = 0; q < L; ++q) {
            for (std::size_t i = 0; i < n; ++i) {
                const double nj = cnt[q][gid[q][i]];  // each observation contributes n_j / n_ancestor
                A[0][q] += nj / static_cast<double>(n);
                for (std::size_t s = 0; s <= q; ++s) A[s + 1][q] += nj / cnt[s][gid[s][i]];
            }
        }
        std::vector<double> raw_comp(L + 1, kNaN), var_comp(L + 1, 0.0);
        raw_comp[L] = ms_err;
        var_comp[L] = ms_err;
        std::string negative, confounded;
        for (std::size_t s = L; s-- > 0;) {
            const std::string& name = fcols[s]->name;
            if (!(df_inc[s] > 0.0)) {
                confounded += (confounded.empty() ? "" : ", ") + name;
                continue;
            }
            double rest = ms_err;
            for (std::size_t q = s + 1; q < L; ++q) {
                if (!std::isnan(raw_comp[q])) rest += (A[s + 1][q] - A[s][q]) / df_inc[s] * raw_comp[q];
            }
            raw_comp[s] = (ms_inc[s] - rest) / ((A[s + 1][s] - A[s][s]) / df_inc[s]);
            var_comp[s] = std::max(0.0, raw_comp[s]);
            if (raw_comp[s] < 0.0) negative += (negative.empty() ? "" : ", ") + name;
        }

        double total_var = 0.0;
        for (double vc : var_comp) total_var += vc;

        ProcedureOutput out;
        out.procedure_id = "VARCOMPS";
        out.title = "Variance Components Analysis: " + ycol->name;

        if (req.output_enabled("anova")) {
            TableOutput t;
            t.key = "anova";
            t.title = "Nested ANOVA Table";
            t.headers = {"Source", "Sum of Squares", "DF", "Mean Square"};
            for (std::size_t s = 0; s < L; ++s) {
                t.rows.push_back({cell_str(fcols[s]->name), cell_num(ss_inc[s]), cell_num(df_inc[s]), cell_num(ms_inc[s])});
            }
            if (has_error) t.rows.push_back({cell_str("Error"), cell_num(ss_err), cell_num(df_err), cell_num(ms_err)});
            t.rows.push_back({cell_str("Total (Corr.)"), cell_num(ss_total), cell_num(static_cast<double>(n - 1)), cell_blank()});
            out.tables.push_back(std::move(t));
        }

        std::vector<std::string> vc_labels;
        std::vector<double> vc_pcts;
        TableOutput comp;
        comp.key = "components";
        comp.title = "Variance Component Estimates (ANOVA / Method of Moments)";
        comp.headers = {"Component", "Variance Est.", "Std. Dev.", "% of Total", "Cumulative %"};
        double cum = 0.0;
        for (std::size_t s = 0; s < (has_error ? L + 1 : L); ++s) {
            const std::string lbl = (s < L) ? fcols[s]->name : "Error";
            const bool known = !std::isnan(raw_comp[s]);
            const double pct = (known && total_var > 0.0) ? 100.0 * var_comp[s] / total_var : kNaN;
            if (!std::isnan(pct)) cum += pct;
            const double v = known ? var_comp[s] : kNaN;
            comp.rows.push_back({cell_str(lbl), cell_num(v), cell_num(std::sqrt(v)), cell_num(pct),
                                 cell_num(std::isnan(pct) ? kNaN : cum)});
            out.scalars["var_" + lbl] = v;
            out.scalars["pct_" + lbl] = pct;
            if (!std::isnan(pct)) {
                vc_labels.push_back(lbl);
                vc_pcts.push_back(pct);
            }
        }
        comp.rows.push_back({cell_str("Total"), cell_num(total_var), cell_num(std::sqrt(total_var)),
                             cell_num(total_var > 0.0 ? 100.0 : kNaN), cell_num(total_var > 0.0 ? 100.0 : kNaN)});
        if (!negative.empty()) {
            comp.footnotes.push_back("Negative estimate shown as 0: " + negative + ".");
        }
        if (!confounded.empty()) {
            const std::string msg = "Cannot be separated from the level above it, which has a single group at this stage: " +
                                    confounded + ".";
            comp.footnotes.push_back(msg);
            out.warnings.push_back(msg);
        }
        if (!has_error) {
            comp.footnotes.push_back("There is one observation per innermost group, so its component includes the error.");
        }
        if (req.output_enabled("components")) out.tables.push_back(std::move(comp));

        if (req.output_enabled("plot")) {
            PlotSpec bp;
            bp.key = "plot";
            bp.title = "Percent of Total Variance";
            bp.kind = PlotKind::Bar;
            bp.x_label = "Component";
            bp.y_label = "% of Total Variance";
            PlotSeries s;
            s.name = "% Variance";
            s.kind = PlotKind::Bar;
            s.color = "#2563EB";
            for (std::size_t i = 0; i < vc_pcts.size(); ++i) {
                s.x.push_back(static_cast<double>(i + 1));
                s.y.push_back(vc_pcts[i]);
                s.labels.push_back(vc_labels[i]);
            }
            bp.series.push_back(std::move(s));
            out.plots.push_back(std::move(bp));
        }

        const double residual_var = has_error ? var_comp[L] : var_comp[L - 1];
        const double icc = (total_var > 0.0) ? (total_var - residual_var) / total_var : kNaN;
        out.scalars["total_variance"] = total_var;
        out.scalars["var_error"] = residual_var;
        out.scalars["var_group"] = std::isnan(raw_comp[0]) ? kNaN : var_comp[0];
        out.scalars["icc"] = icc;
        out.scalars["ms_error"] = ms_err;
        out.scalars["n"] = static_cast<double>(n);

        out.analysis_summary =
            "Variance Components (" + ycol->name + "): Total Var = " + fmt_num(total_var, 5) +
            ", Error Var = " + fmt_num(residual_var, 5) + ", ICC = " + fmt_num(icc, 4) + ".";
        return out;
    }
};

// Sphericity of k repeated measures, from their covariance matrix S on nu degrees of freedom.
struct Sphericity {
    double gg{1.0};           // Greenhouse-Geisser epsilon
    double hf{1.0};           // Huynh-Feldt epsilon
    double lower_bound{1.0};  // 1 / (k - 1)
    double w{kNaN};           // Mauchly's W
    double chi2{kNaN};
    double df{kNaN};
    double p{kNaN};
};

Sphericity sphericity(const Eigen::MatrixXd& S, double nu) {
    Sphericity out;
    const Eigen::Index k = S.rows();
    const double d = static_cast<double>(k) - 1.0;
    out.lower_bound = 1.0 / d;
    if (k < 3) return out;
    const Eigen::VectorXd rmean = S.rowwise().mean();
    Eigen::MatrixXd D = S;
    for (Eigen::Index i = 0; i < k; ++i) {
        for (Eigen::Index j = 0; j < k; ++j) D(i, j) = S(i, j) - rmean(i) - rmean(j) + S.mean();
    }
    const double tr = D.trace();
    const double tr2 = D.squaredNorm();
    if (!(tr > 0.0) || !(tr2 > 0.0)) return out;
    out.gg = std::clamp(tr * tr / (d * tr2), out.lower_bound, 1.0);
    const double den = d * (nu - d * out.gg);
    out.hf = (den > 0.0) ? std::clamp(((nu + 1.0) * d * out.gg - 2.0) / den, out.gg, 1.0) : 1.0;
    if (nu >= d) {
        // D has one zero eigenvalue (the mean direction); the others are those of the orthonormal contrasts.
        const Eigen::VectorXd ev = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(D).eigenvalues();
        double log_w = -d * std::log(tr / d);
        for (Eigen::Index i = 1; i < k; ++i) log_w += std::log(std::max(ev(i), 0.0));
        out.w = std::exp(std::min(log_w, 0.0));
        out.df = d * (d + 1.0) / 2.0 - 1.0;
        const double c = nu - (2.0 * d * d + d + 2.0) / (6.0 * d);
        if (c > 0.0) {
            out.chi2 = -c * std::min(log_w, 0.0);
            out.p = chi2_upper(out.chi2, out.df);
        }
    }
    return out;
}

TableOutput sphericity_table(const Sphericity& sp, const std::vector<std::pair<std::string, FTest>>& tests,
                             const std::vector<double>& dfs, double df_error) {
    TableOutput t;
    t.key = "sphericity";
    t.title = "Sphericity Test and Adjusted F-Tests";
    t.headers = {"Source", "Correction", "Epsilon", "DF", "Error DF", "F-Ratio", "P-Value"};
    const std::vector<std::pair<std::string, double>> eps = {
        {"None", 1.0}, {"Huynh-Feldt", sp.hf}, {"Greenhouse-Geisser", sp.gg}, {"Lower bound", sp.lower_bound}};
    for (std::size_t i = 0; i < tests.size(); ++i) {
        for (const auto& [name, e] : eps) {
            t.rows.push_back({cell_str(tests[i].first), cell_str(name), cell_num(e), cell_num(dfs[i] * e),
                              cell_num(df_error * e), cell_num(tests[i].second.f),
                              cell_num(f_upper(tests[i].second.f, dfs[i] * e, df_error * e))});
        }
    }
    t.footnotes.push_back(std::isnan(sp.p)
        ? "Mauchly's sphericity test needs at least 3 conditions and enough subjects."
        : "Mauchly's W = " + fmt_num(sp.w) + ", chi-squared = " + fmt_num(sp.chi2) + " with " + fmt_num(sp.df) +
              " df, p = " + fmt_num(sp.p));
    return t;
}

// -----------------------------------------------------------------------------
// 7. RM_ONEWAY — One-Way Repeated Measures ANOVA
// -----------------------------------------------------------------------------
class RmOneWayProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "RM_ONEWAY",
            "One-Way Repeated Measures ANOVA",
            "Compare/Analysis of Variance/One-Way Repeated Measures ANOVA",
            "Compare",
            "Repeated measures ANOVA with subject blocking, Greenhouse-Geisser epsilon correction, "
            "and nonparametric Friedman test.",
            "One-Way Repeated Measures ANOVA.md",
            {"repeated measures", "anova", "greenhouse-geisser", "sphericity", "friedman"},
            {"REPEATED_MEASURES_ONEWAY"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Conditions / Measures", InputKind::NumericColumnList, false, "Wide-format repeated measurement columns"},
            {"Y", "Response (long)", InputKind::NumericColumn, false, "Long-format response column"},
            {"Subject", "Subject (long)", InputKind::AnyColumn, false, "Long-format subject identifier"},
            {"Condition", "Condition (long)", InputKind::AnyColumn, false, "Long-format within-subject factor"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Confidence level"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"anova", "Repeated Measures ANOVA Table", OutputKind::Table, true, {}},
            {"sphericity", "Sphericity Test and Adjustments", OutputKind::Table, true, {}},
            {"multivariate", "Multivariate Tests", OutputKind::Table, true, {}},
            {"means", "Condition Means", OutputKind::Table, true, {}},
            {"friedman", "Friedman Nonparametric Test", OutputKind::Table, true, {}},
            {"means_plot", "Profile / Means Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }

        Eigen::MatrixXd M;  // s x k complete subjects x conditions
        std::size_t incomplete = 0;
        std::vector<std::string> cond_labels;
        const auto dlist = req.input_list("Data");

        if (dlist.size() >= 2) {
            std::vector<const st::model::Column*> cols;
            std::size_t nrows = 0;
            for (const auto& name : dlist) {
                const auto* col = databook.resolve_column(name);
                if (!col) {
                    return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                                "Column not found: " + name);
                }
                cols.push_back(col);
                cond_labels.push_back(col->name);
                nrows = (cols.size() == 1) ? col->size() : std::min(nrows, col->size());
            }
            std::vector<std::vector<double>> rows;
            for (std::size_t r = 0; r < nrows; ++r) {
                if (req.is_row_excluded(r)) continue;
                std::vector<double> vals;
                for (const auto* col : cols) {
                    const double v = col->as_double(r);
                    if (st::core::is_finite_data(v)) vals.push_back(v);
                }
                if (vals.empty()) continue;
                if (vals.size() == cols.size()) rows.push_back(std::move(vals));
                else ++incomplete;
            }
            if (rows.size() < 2) {
                return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                            "At least 2 complete subjects are required");
            }
            M.resize(static_cast<Eigen::Index>(rows.size()), static_cast<Eigen::Index>(cols.size()));
            for (std::size_t i = 0; i < rows.size(); ++i) {
                for (std::size_t j = 0; j < cols.size(); ++j) {
                    M(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = rows[i][j];
                }
            }
        } else {
            const auto* ycol = databook.resolve_column(req.input_str("Y", req.input_str("Data")));
            const auto* scol = databook.resolve_column(req.input_str("Subject"));
            const auto* ccol = databook.resolve_column(req.input_str("Condition", req.input_str("Group")));
            if (!ycol || !scol || !ccol) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Provide wide Data columns or long Y + Subject + Condition");
            }
            std::map<std::string, std::map<std::string, double>> grid;
            std::vector<std::string> conds;
            const std::size_t n = std::min({ycol->size(), scol->size(), ccol->size()});
            for (std::size_t i = 0; i < n; ++i) {
                if (req.is_row_excluded(i)) continue;
                const double v = ycol->as_double(i);
                if (!st::core::is_finite_data(v) || scol->is_missing(i) || ccol->is_missing(i)) continue;
                const std::string sub = format_factor_value(*scol, i);
                const std::string cnd = format_factor_value(*ccol, i);
                if (!grid[sub].emplace(cnd, v).second) {
                    return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                                "Subject '" + sub + "' has more than one value for condition '" + cnd +
                                                "'. Each subject needs exactly one value per condition.");
                }
                if (std::find(conds.begin(), conds.end(), cnd) == conds.end()) conds.push_back(cnd);
            }
            std::sort(conds.begin(), conds.end());
            cond_labels = sorted_levels(conds);
            std::vector<std::vector<double>> complete;
            for (const auto& [sub, m] : grid) {
                (void)sub;
                if (m.size() == cond_labels.size()) {
                    std::vector<double> row;
                    for (const auto& cl : cond_labels) row.push_back(m.at(cl));
                    complete.push_back(std::move(row));
                } else {
                    ++incomplete;
                }
            }
            if (complete.size() < 2 || cond_labels.size() < 2) {
                return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                            "RM_ONEWAY requires >= 2 complete subjects and >= 2 conditions");
            }
            M.resize(static_cast<Eigen::Index>(complete.size()), static_cast<Eigen::Index>(cond_labels.size()));
            for (std::size_t i = 0; i < complete.size(); ++i) {
                for (std::size_t j = 0; j < cond_labels.size(); ++j) {
                    M(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = complete[i][j];
                }
            }
        }

        const Eigen::Index s = M.rows();
        const Eigen::Index k = M.cols();
        const double sd = static_cast<double>(s);
        const double kd = static_cast<double>(k);
        const double grand = M.mean();
        const Eigen::VectorXd sub_means = M.rowwise().mean();
        const Eigen::RowVectorXd cond_means = M.colwise().mean();

        const double ss_total = (M.array() - grand).square().sum();
        const double ss_sub = kd * (sub_means.array() - grand).square().sum();
        const double ss_cond = sd * (cond_means.array() - grand).square().sum();
        const double ss_err = std::max(0.0, ss_total - ss_sub - ss_cond);

        const double df_cond = kd - 1.0;
        const double df_sub = sd - 1.0;
        const double df_err = df_cond * df_sub;
        const double ms_cond = ss_cond / df_cond;
        const double ms_sub = ss_sub / df_sub;
        const double ms_err = ss_err / df_err;
        const FTest cond = f_test(ss_cond, df_cond, ss_err, df_err, ss_noise(sd * kd, M.cwiseAbs().maxCoeff()));
        const double f_cond = cond.f;
        const double p_cond = cond.p;
        const Eigen::MatrixXd S = st::math::covariance_matrix(M);
        const Sphericity sph = sphericity(S, sd - 1.0);
        const double eps_gg = sph.gg;
        const double p_gg = f_upper(f_cond, df_cond * eps_gg, df_err * eps_gg);

        // Multivariate test that all condition means are equal: Hotelling's T^2 on successive differences
        double wilks = kNaN, f_mv = kNaN, p_mv = kNaN;
        const double df_mv = sd - df_cond;
        if (df_mv > 0.0) {
            const Eigen::MatrixXd diffs = M.rightCols(k - 1) - M.leftCols(k - 1);
            const Eigen::VectorXd dm = diffs.colwise().mean().transpose();
            const Eigen::FullPivLU<Eigen::MatrixXd> lu(st::math::covariance_matrix(diffs));
            if (lu.isInvertible()) {
                const double t2 = sd * dm.dot(lu.solve(dm));
                wilks = 1.0 / (1.0 + t2 / (sd - 1.0));
                f_mv = t2 * df_mv / ((sd - 1.0) * df_cond);
                p_mv = f_upper(f_mv, df_cond, df_mv);
            }
        }

        // Friedman test
        std::vector<std::vector<double>> blocks(static_cast<std::size_t>(s),
                                                std::vector<double>(static_cast<std::size_t>(k)));
        for (Eigen::Index i = 0; i < s; ++i) {
            for (Eigen::Index j = 0; j < k; ++j) blocks[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = M(i, j);
        }
        const auto fr = st::math::friedman_test(blocks);

        ProcedureOutput out;
        out.procedure_id = "RM_ONEWAY";
        out.title = "One-Way Repeated Measures ANOVA";
        if (incomplete > 0) {
            out.warnings.push_back(std::to_string(incomplete) +
                                   " subject(s) without a value for every condition were left out.");
        }
        if (std::isnan(f_cond)) out.warnings.push_back(not_computable_note());

        if (req.output_enabled("anova")) {
            TableOutput t;
            t.key = "anova";
            t.title = "Repeated Measures ANOVA Table";
            t.headers = {"Source", "Sum of Squares", "DF", "Mean Square", "F-Ratio", "P-Value", "GG P-Value"};
            t.rows = {
                {cell_str("Condition (within)"), cell_num(ss_cond), cell_num(df_cond),
                 cell_num(ms_cond), cell_num(f_cond), cell_num(p_cond), cell_num(p_gg)},
                {cell_str("Subjects"), cell_num(ss_sub), cell_num(df_sub),
                 cell_num(ms_sub), cell_blank(), cell_blank(), cell_blank()},
                {cell_str("Error"), cell_num(ss_err), cell_num(df_err),
                 cell_num(ms_err), cell_blank(), cell_blank(), cell_blank()},
                {cell_str("Total"), cell_num(ss_total), cell_num(sd * kd - 1.0),
                 cell_blank(), cell_blank(), cell_blank(), cell_blank()}
            };
            t.footnotes.push_back("Greenhouse-Geisser epsilon = " + fmt_num(eps_gg, 4));
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("sphericity")) {
            out.tables.push_back(sphericity_table(sph, {{"Condition", cond}}, {df_cond}, df_err));
        }

        if (req.output_enabled("multivariate")) {
            TableOutput t;
            t.key = "multivariate";
            t.title = "Multivariate Tests of Equal Condition Means";
            t.headers = {"Test", "Value", "F", "Hypothesis DF", "Error DF", "P-Value"};
            const double root = (1.0 - wilks) / wilks;
            const std::vector<std::pair<std::string, double>> stats = {
                {"Wilks' lambda", wilks}, {"Pillai trace", 1.0 - wilks},
                {"Hotelling-Lawley trace", root}, {"Roy's largest root", root}};
            for (const auto& [name, v] : stats) {
                t.rows.push_back({cell_str(name), cell_num(v), cell_num(f_mv), cell_num(df_cond),
                                  cell_num(df_mv > 0.0 ? df_mv : kNaN), cell_num(p_mv)});
            }
            if (std::isnan(f_mv)) t.footnotes.push_back("Needs more subjects than conditions and a non-singular covariance matrix.");
            out.tables.push_back(std::move(t));
        }

        const double conf_pct = get_confidence_pct(req);
        const double alpha = 1.0 - conf_pct / 100.0;
        const double tc = st::math::t_quantile(1.0 - alpha * 0.5, df_err);
        std::vector<double> means, lo, hi;
        if (req.output_enabled("means") || req.output_enabled("means_plot")) {
            TableOutput t;
            t.key = "means";
            t.title = "Condition Means";
            t.headers = {"Condition", "N", "Mean", "SE (pooled)", "Lower Limit", "Upper Limit"};
            const double se = std::sqrt(std::max(ms_err / sd, 0.0));
            for (Eigen::Index j = 0; j < k; ++j) {
                const double m = cond_means(j);
                means.push_back(m);
                lo.push_back(m - tc * se);
                hi.push_back(m + tc * se);
                t.rows.push_back({
                    cell_str(cond_labels[static_cast<std::size_t>(j)]), cell_int(s),
                    cell_num(m), cell_num(se), cell_num(m - tc * se), cell_num(m + tc * se)
                });
            }
            if (req.output_enabled("means")) out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("friedman")) {
            TableOutput t;
            t.key = "friedman";
            t.title = "Friedman Nonparametric Test";
            t.headers = {"Chi-Squared (Q)", "DF", "P-Value"};
            t.rows = {{cell_num(fr.statistic), cell_num(fr.df), cell_num(fr.p_value)}};
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("means_plot")) {
            out.plots.push_back(make_means_interval_plot(
                "means_plot", "Repeated Measures Condition Means", "Condition", "Mean",
                cond_labels, means, lo, hi, grand));
        }

        out.scalars = {
            {"n_subjects", sd}, {"k_conditions", kd},
            {"ss_condition", ss_cond}, {"ss_subjects", ss_sub}, {"ss_error", ss_err},
            {"df_condition", df_cond}, {"df_error", df_err},
            {"f_stat", f_cond}, {"p_value", p_cond},
            {"gg_epsilon", eps_gg}, {"gg_p_value", p_gg},
            {"hf_epsilon", sph.hf}, {"hf_p_value", f_upper(f_cond, df_cond * sph.hf, df_err * sph.hf)},
            {"mauchly_w", sph.w}, {"mauchly_chi2", sph.chi2}, {"mauchly_p", sph.p},
            {"wilks_lambda", wilks}, {"multivariate_f", f_mv}, {"multivariate_p", p_mv},
            {"friedman_q", fr.statistic}, {"friedman_p", fr.p_value}
        };

        out.analysis_summary =
            "One-Way Repeated Measures ANOVA (" + std::to_string(s) + " subjects x " +
            std::to_string(k) + " conditions): F = " + fmt_num(f_cond, 4) +
            " (p = " + fmt_pval(p_cond) + ", GG eps = " + fmt_num(eps_gg, 4) +
            ", GG p = " + fmt_pval(p_gg) + ").";
        return out;
    }
};

// -----------------------------------------------------------------------------
// 8. RM_FACTORIAL — Factorial Repeated Measures ANOVA
// -----------------------------------------------------------------------------
class RmFactorialProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "RM_FACTORIAL",
            "Factorial Repeated Measures ANOVA",
            "Compare/Analysis of Variance/Factorial Repeated Measures ANOVA",
            "Compare",
            "Mixed / factorial repeated measures ANOVA decomposing between-subject and "
            "within-subject factors and their interactions using proper error strata.",
            "Factorial Repeated Measures ANOVA.md",
            {"repeated measures", "factorial", "mixed anova", "within", "between"},
            {"REPEATED_MEASURES_FACTORIAL"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Response column in long format"},
            {"Subject", "Subject", InputKind::AnyColumn, true, "Subject identifier column"},
            {"WithinFactor", "Within-Subject Factor", InputKind::AnyColumn, true, "Within-subject factor column"},
            {"BetweenFactor", "Between-Subject Factor", InputKind::AnyColumn, false, "Optional between-subject factor column"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"anova", "Factorial Repeated Measures ANOVA Table", OutputKind::Table, true, {}},
            {"sphericity", "Sphericity Test and Adjustments", OutputKind::Table, true, {}},
            {"cell_means", "Cell Means", OutputKind::Table, true, {}},
            {"interaction_plot", "Interaction Means Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto* ycol = databook.resolve_column(req.input_str("Y", req.input_str("Data")));
        const auto* scol = databook.resolve_column(req.input_str("Subject"));
        const auto* wcol = databook.resolve_column(req.input_str("WithinFactor"));
        const std::string bname = req.input_str("BetweenFactor");
        const auto* bcol = bname.empty() ? nullptr : databook.resolve_column(bname);
        if (!ycol || !scol || !wcol) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "RM_FACTORIAL requires Y, Subject, and WithinFactor");
        }
        if (!bname.empty() && !bcol) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column not found: " + bname);
        }

        // A subject is identified by (between group, subject ID): IDs may restart at 1 in every group.
        using Key = std::pair<std::string, std::string>;
        std::map<Key, std::map<std::string, double>> grid;
        std::vector<std::string> w_levels, b_levels;
        std::size_t max_rows = std::min({ycol->size(), scol->size(), wcol->size()});
        if (bcol) max_rows = std::min(max_rows, bcol->size());
        for (std::size_t i = 0; i < max_rows; ++i) {
            if (req.is_row_excluded(i)) continue;
            const double yv = ycol->as_double(i);
            if (!st::core::is_finite_data(yv) || scol->is_missing(i) || wcol->is_missing(i)) continue;
            if (bcol && bcol->is_missing(i)) continue;
            const std::string sk = format_factor_value(*scol, i);
            const std::string wk = format_factor_value(*wcol, i);
            const std::string bk = bcol ? format_factor_value(*bcol, i) : "All";
            if (!grid[{bk, sk}].emplace(wk, yv).second) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Subject '" + sk + "'" + (bcol ? " in group '" + bk + "'" : "") +
                                            " has more than one value for '" + wk +
                                            "'. Each subject needs exactly one value per within-subject level.");
            }
            if (std::find(w_levels.begin(), w_levels.end(), wk) == w_levels.end()) w_levels.push_back(wk);
        }
        std::sort(w_levels.begin(), w_levels.end());
        w_levels = sorted_levels(w_levels);

        // Complete subjects only: rows of Y are subjects, columns are within-subject levels.
        const std::size_t nw_u = w_levels.size();
        std::vector<std::string> subj_group;
        std::vector<std::vector<double>> rows;
        std::size_t incomplete = 0;
        for (const auto& [key, cells] : grid) {
            if (cells.size() != nw_u) {
                ++incomplete;
                continue;
            }
            std::vector<double> v;
            for (const auto& wl : w_levels) v.push_back(cells.at(wl));
            rows.push_back(std::move(v));
            subj_group.push_back(key.first);
            if (std::find(b_levels.begin(), b_levels.end(), key.first) == b_levels.end()) b_levels.push_back(key.first);
        }
        b_levels = sorted_levels(b_levels);
        const std::size_t ns_u = rows.size();
        const std::size_t nb_u = b_levels.size();
        if (nw_u < 2 || ns_u <= nb_u) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "RM_FACTORIAL needs at least 2 within-subject levels and more complete subjects (" +
                                        std::to_string(ns_u) + ") than between-subject groups (" + std::to_string(nb_u) + ")");
        }

        const Eigen::Index N = static_cast<Eigen::Index>(ns_u);
        const Eigen::Index W = static_cast<Eigen::Index>(nw_u);
        const Eigen::Index B = static_cast<Eigen::Index>(nb_u);
        Eigen::MatrixXd Y(N, W);
        std::vector<Eigen::Index> gidx(ns_u);
        Eigen::MatrixXd cell = Eigen::MatrixXd::Zero(B, W);
        Eigen::VectorXd gn = Eigen::VectorXd::Zero(B);
        for (std::size_t i = 0; i < ns_u; ++i) {
            const Eigen::Index r = static_cast<Eigen::Index>(i);
            gidx[i] = static_cast<Eigen::Index>(
                std::find(b_levels.begin(), b_levels.end(), subj_group[i]) - b_levels.begin());
            for (std::size_t w = 0; w < nw_u; ++w) Y(r, static_cast<Eigen::Index>(w)) = rows[i][w];
            cell.row(gidx[i]) += Y.row(r);
            gn(gidx[i]) += 1.0;
        }
        for (Eigen::Index g = 0; g < B; ++g) cell.row(g) /= gn(g);

        const double nw = static_cast<double>(nw_u);
        const double nb = static_cast<double>(nb_u);
        const double ns = static_cast<double>(ns_u);
        const std::size_t n = ns_u * nw_u;
        const double grand = Y.mean();
        const bool has_b = nb_u > 1;
        const double ss_total = (Y.array() - grand).square().sum();

        // Between-subject stratum
        const Eigen::VectorXd sub_mean = Y.rowwise().mean();
        const Eigen::VectorXd grp_mean = cell.rowwise().mean();
        double ss_b = 0.0, ss_s_within_b = 0.0, ss_err_w = 0.0, ss_bw = 0.0;
        for (Eigen::Index g = 0; g < B; ++g) ss_b += nw * gn(g) * (grp_mean(g) - grand) * (grp_mean(g) - grand);
        Eigen::MatrixXd cov = Eigen::MatrixXd::Zero(W, W);  // pooled within-group covariance of the measures
        for (Eigen::Index i = 0; i < N; ++i) {
            const Eigen::Index g = gidx[static_cast<std::size_t>(i)];
            const double ds = sub_mean(i) - grp_mean(g);
            ss_s_within_b += nw * ds * ds;
            const Eigen::RowVectorXd e = Y.row(i) - cell.row(g);
            ss_err_w += (e.array() - ds).square().sum();
            cov += e.transpose() * e;
        }
        cov /= (ns - nb);

        // Within-subject stratum. The main effect is Type III: groups count equally whatever their size.
        const Eigen::RowVectorXd w_unweighted = cell.colwise().mean();
        const double harmonic = nb * nb / gn.cwiseInverse().sum();
        const double ss_w = harmonic * (w_unweighted.array() - w_unweighted.mean()).square().sum();
        const Eigen::RowVectorXd w_weighted = Y.colwise().mean();
        for (Eigen::Index g = 0; g < B; ++g) {
            ss_bw += gn(g) * ((cell.row(g).array() - grp_mean(g)) - (w_weighted.array() - grand)).square().sum();
        }

        const double df_b = nb - 1.0;
        const double df_s_err = ns - nb;
        const double df_w = nw - 1.0;
        const double df_bw = df_b * df_w;
        const double df_err_w = df_s_err * df_w;
        const double noise = ss_noise(static_cast<double>(n), Y.cwiseAbs().maxCoeff());
        const FTest t_b = f_test(ss_b, df_b, ss_s_within_b, df_s_err, noise);
        const FTest t_w = f_test(ss_w, df_w, ss_err_w, df_err_w, noise);
        const FTest t_bw = f_test(ss_bw, df_bw, ss_err_w, df_err_w, noise);
        const double ms_b = has_b ? ss_b / df_b : kNaN;
        const double ms_s_err = ss_s_within_b / df_s_err;
        const double ms_w = ss_w / df_w;
        const double ms_bw = has_b ? ss_bw / df_bw : kNaN;
        const double ms_err_w = ss_err_w / df_err_w;
        const double f_b = t_b.f, p_b = t_b.p, f_w = t_w.f, p_w = t_w.p, f_bw = t_bw.f, p_bw = t_bw.p;
        const Sphericity sph = sphericity(cov, df_s_err);

        ProcedureOutput out;
        out.procedure_id = "RM_FACTORIAL";
        out.title = "Factorial Repeated Measures ANOVA: " + ycol->name;
        if (incomplete > 0) {
            out.warnings.push_back(std::to_string(incomplete) +
                                   " subject(s) without a value for every within-subject level were left out.");
        }
        if (std::isnan(f_w)) out.warnings.push_back(not_computable_note());

        if (req.output_enabled("anova")) {
            TableOutput t;
            t.key = "anova";
            t.title = "Mixed / Factorial Repeated Measures ANOVA Table";
            t.headers = {"Stratum / Source", "Sum of Squares", "DF", "Mean Square", "F-Ratio", "P-Value"};
            if (has_b) {
                t.rows.push_back({cell_str("Between: " + bcol->name), cell_num(ss_b), cell_num(df_b),
                                  cell_num(ms_b), cell_num(f_b), cell_num(p_b)});
            }
            t.rows.push_back({cell_str("Error (Subject" + std::string(bcol ? " within " + bcol->name : "") + ")"),
                              cell_num(ss_s_within_b), cell_num(df_s_err), cell_num(ms_s_err), cell_blank(), cell_blank()});
            t.rows.push_back({cell_str("Within: " + wcol->name), cell_num(ss_w), cell_num(df_w),
                              cell_num(ms_w), cell_num(f_w), cell_num(p_w)});
            if (has_b) {
                t.rows.push_back({cell_str(bcol->name + " x " + wcol->name), cell_num(ss_bw), cell_num(df_bw),
                                  cell_num(ms_bw), cell_num(f_bw), cell_num(p_bw)});
            }
            t.rows.push_back({cell_str("Error (Within)"), cell_num(ss_err_w), cell_num(df_err_w),
                              cell_num(ms_err_w), cell_blank(), cell_blank()});
            t.rows.push_back({cell_str("Total"), cell_num(ss_total), cell_num(static_cast<double>(n - 1)),
                              cell_blank(), cell_blank(), cell_blank()});
            if (gn.minCoeff() != gn.maxCoeff()) {
                t.footnotes.push_back("Group sizes differ; the within-subject main effect is tested on unweighted group means (Type III).");
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("sphericity")) {
            std::vector<std::pair<std::string, FTest>> tests = {{wcol->name, t_w}};
            std::vector<double> dfs = {df_w};
            if (has_b) {
                tests.push_back({bcol->name + " x " + wcol->name, t_bw});
                dfs.push_back(df_bw);
            }
            out.tables.push_back(sphericity_table(sph, tests, dfs, df_err_w));
        }

        if (req.output_enabled("cell_means")) {
            TableOutput t;
            t.key = "cell_means";
            t.title = "Cell Means";
            t.headers = {bcol ? bcol->name : "Group", wcol->name, "Count", "Mean"};
            for (Eigen::Index g = 0; g < B; ++g) {
                for (Eigen::Index w = 0; w < W; ++w) {
                    t.rows.push_back({
                        cell_str(b_levels[static_cast<std::size_t>(g)]), cell_str(w_levels[static_cast<std::size_t>(w)]),
                        cell_int(static_cast<int64_t>(gn(g))), cell_num(cell(g, w))
                    });
                }
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("interaction_plot")) {
            PlotSpec ip;
            ip.key = "interaction_plot";
            ip.title = "Repeated Measures Means Profile";
            ip.kind = PlotKind::Line;
            ip.x_label = wcol->name;
            ip.y_label = ycol->name;
            const std::vector<std::string> palette = {"#2563EB", "#DC2626", "#16A34A", "#9333EA", "#EA580C"};
            for (std::size_t bi = 0; bi < b_levels.size(); ++bi) {
                PlotSeries s;
                s.name = bcol ? b_levels[bi] : "Mean";
                s.kind = PlotKind::Line;
                s.show_line = true;
                s.show_markers = true;
                s.color = palette[bi % palette.size()];
                for (std::size_t wi = 0; wi < w_levels.size(); ++wi) {
                    s.x.push_back(static_cast<double>(wi + 1));
                    s.y.push_back(cell(static_cast<Eigen::Index>(bi), static_cast<Eigen::Index>(wi)));
                    s.labels.push_back(w_levels[wi]);
                }
                ip.series.push_back(std::move(s));
            }
            out.plots.push_back(std::move(ip));
        }

        out.scalars = {
            {"n", static_cast<double>(n)}, {"n_subjects", ns},
            {"f_between", f_b}, {"p_between", p_b},
            {"f_within", f_w}, {"p_within", p_w},
            {"f_interaction", f_bw}, {"p_interaction", p_bw},
            {"ss_within", ss_w}, {"ss_interaction", ss_bw}, {"ss_error_within", ss_err_w}, {"df_error_within", df_err_w},
            {"gg_epsilon", sph.gg}, {"hf_epsilon", sph.hf}, {"mauchly_w", sph.w}, {"mauchly_p", sph.p}
        };

        out.analysis_summary =
            "Factorial Repeated Measures ANOVA: Within F = " + fmt_num(f_w, 4) +
            " (p = " + fmt_pval(p_w) + ")" +
            (has_b ? ", Interaction F = " + fmt_num(f_bw, 4) + " (p = " + fmt_pval(p_bw) + ")" : "") + ".";
        return out;
    }
};

// -----------------------------------------------------------------------------
// 9. GLM — General Linear Models
// -----------------------------------------------------------------------------
class GlmProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "GLM",
            "General Linear Models",
            "Compare/Analysis of Variance/General Linear Models",
            "Compare",
            "Fits a general linear model combining continuous covariates and categorical factors "
            "by rank-revealing least squares, with nested and random factors, producing Type III & Type I ANOVA, parameter estimates, adjusted means, and residuals.",
            "General Linear Models.md",
            {"glm", "ancova", "covariate", "factor", "ols", "type iii", "nested", "random", "mixed", "expected mean squares"},
            {"GENERAL_LINEAR_MODEL", "ANCOVA"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Numeric response column"},
            {"Factors", "Categorical Factors", InputKind::AnyColumnList, false, "Comma-separated factor column names"},
            {"Covariates", "Quantitative Factors", InputKind::NumericColumnList, false, "Comma-separated continuous covariate column names"},
            {"RandomFactors", "Random Factors", InputKind::AnyColumnList, false,
             "Factors whose levels are a random sample of a population; must also be listed under Factors"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"MaxOrder", "Factor Interaction Order", OptionKind::Int, 1, 1, 2, true, {},
             "1 = main effects, 2 = include 2-way factor interactions; not used when Effects is filled in"},
            {"Effects", "Effects", OptionKind::String, "", 0.0, 0.0, false, {},
             "Optional list of effects, for example Drug, Subject(Drug), Time, Drug*Time. B(A) is B nested in A. The letters "
             "A, B, C, ... stand for the factors, then the covariates"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {},
             "Confidence level for coefficients and LS means"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"anova", "ANOVA Table", OutputKind::Table, true, {}},
            {"coefficients", "Model Coefficients", OutputKind::Table, true, {}},
            {"ems", "Expected Mean Squares (random factors)", OutputKind::Table, true, {}},
            {"f_denominators", "F-Test Denominators (random factors)", OutputKind::Table, true, {}},
            {"variance_components", "Variance Components (random factors)", OutputKind::Table, true, {}},
            {"ls_means", "Adjusted (Least Squares) Means", OutputKind::Table, true, {}},
            {"resid_vs_fitted", "Residuals vs Fitted", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"fitted", "Fitted Values", "FIT", "Predicted response"},
            {"residuals", "Residuals", "RESID", "Observed minus fitted"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        return run_linear_model(databook, req, job, {"GLM", "General Linear Model", 1, true, false, true});
    }
};

}  // namespace

void register_compare_anova(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<MultifactorAnovaProcedure>());
    registry.register_procedure(std::make_shared<VarCompsProcedure>());
    registry.register_procedure(std::make_shared<RmOneWayProcedure>());
    registry.register_procedure(std::make_shared<RmFactorialProcedure>());
    registry.register_procedure(std::make_shared<GlmProcedure>());
}

}  // namespace st::proc::detail
