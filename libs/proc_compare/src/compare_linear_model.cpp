// =============================================================================
//  compare_linear_model.cpp — design, tests and error terms of linear models
// =============================================================================

#include "compare_linear_model.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::cmp_detail {

using namespace st::engine;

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
double lay_out_terms(std::vector<TermSpec>& terms, const std::vector<FactorInfo>& factors, std::size_t n, bool constant) {
    double total = constant ? 1.0 : 0.0;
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

namespace {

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

}  // namespace

Eigen::VectorXd design_row(const LinearModelDesign& d, const std::vector<int>& level, const std::vector<double>& cov, bool* complete) {
    Eigen::VectorXd x0 = Eigen::VectorXd::Zero(d.X.cols());
    if (d.constant) x0(0) = 1.0;
    bool all = true;
    for (const auto& t : d.terms) all = code_term(t, level, cov, [&](int j, double v) { x0(j) = v; }) && all;
    if (complete != nullptr) *complete = all;
    return x0;
}

// Sum-to-zero design matrix: intercept, then the columns of every term. The terms must be laid out already.
LinearModelDesign build_linear_design(const std::vector<double>& y_vec, const LinearModelInput& in,
                                      std::vector<TermSpec> terms, int columns) {
    const auto& factors = in.factors;
    const auto& cov_names = in.cov_names;
    const auto& cov_cols = in.cov_cols;
    LinearModelDesign d;
    d.factors = factors;
    d.cov_cols = cov_cols;
    d.constant = in.constant;
    d.terms = std::move(terms);
    const std::size_t n = y_vec.size();
    d.y = Eigen::Map<const Eigen::VectorXd>(y_vec.data(), static_cast<Eigen::Index>(n));
    // Covariates are not centred, so coefficients are ordinary slopes; the means are kept for LS means.
    for (const auto& col : cov_cols) {
        d.cov_means.push_back(std::accumulate(col.begin(), col.end(), 0.0) / static_cast<double>(n));
    }

    d.X = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), columns);
    if (d.constant) d.X.col(0).setOnes();
    std::vector<double> cov(cov_cols.size());
    for (std::size_t i = 0; i < n; ++i) {
        const auto level = observed_levels(factors, i);
        for (std::size_t c = 0; c < cov_cols.size(); ++c) cov[c] = cov_cols[c][i];
        for (const auto& t : d.terms) {
            code_term(t, level, cov, [&](int j, double v) { d.X(static_cast<Eigen::Index>(i), j) = v; });
        }
    }
    if (!in.weights.empty()) {
        d.sqrt_w = Eigen::Map<const Eigen::VectorXd>(in.weights.data(), static_cast<Eigen::Index>(n)).cwiseSqrt();
        d.y = d.y.cwiseProduct(d.sqrt_w).eval();
        d.X = d.sqrt_w.asDiagonal() * d.X;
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

std::pair<std::vector<int>, std::vector<int>> term_key(const TermSpec& t) {
    std::vector<int> key_f = t.factors, nest = t.nest, key_c = t.covariates;
    std::sort(key_f.begin(), key_f.end());
    std::sort(nest.begin(), nest.end());
    key_f.push_back(-1);
    key_f.insert(key_f.end(), nest.begin(), nest.end());
    std::sort(key_c.begin(), key_c.end());
    return {key_f, key_c};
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
        if (!seen.insert(term_key(t)).second) return make_error(ErrorCode::InvalidArgument, "Effect entered twice: " + t.label);
        out.push_back(std::move(t));
    }
    if (out.empty()) return make_error(ErrorCode::InvalidArgument, "Effects does not name any effect");
    return out;
}

AnovaFitSummary compute_anova_table(const LinearModelDesign& d, st::core::JobContext& job, bool type1) {
    AnovaFitSummary res;
    res.type1 = type1;
    const int n = static_cast<int>(d.X.rows());
    const int p = static_cast<int>(d.X.cols());
    res.fit = fit_linear(d.X, d.y, true, job);
    const double y_max = d.y.cwiseAbs().maxCoeff();
    res.noise = ss_noise(n, y_max);
    res.sse = res.fit.sse;
    res.df_error = n - res.fit.rank;
    res.df_total = d.constant ? n - 1 : n;
    if (!d.constant) res.sst = d.y.squaredNorm();
    else if (d.sqrt_w.size() == 0) res.sst = (d.y.array() - d.y.mean()).square().sum();
    else res.sst = (d.y - d.sqrt_w * (d.sqrt_w.dot(d.y) / d.sqrt_w.squaredNorm())).squaredNorm();
    if (res.df_error > 0) res.mse = res.sse / res.df_error;
    if (res.sst > res.noise) {
        res.r_squared = std::clamp(1.0 - res.sse / res.sst, 0.0, 1.0);
        if (res.df_error > 0) res.adj_r_squared = 1.0 - res.mse / (res.sst / (n - 1));
    }
    res.overall = f_test(std::max(0.0, res.sst - res.sse), res.fit.rank - (d.constant ? 1.0 : 0.0), res.sse, res.df_error, res.noise);

    // Type I: squared projections of y, grouped by term
    std::vector<double> ss1(static_cast<std::size_t>(p), 0.0);
    std::vector<int> used(static_cast<std::size_t>(p), 0);
    for (std::size_t j = 0; j < res.fit.kept.size(); ++j) {
        const double e = res.fit.effects(static_cast<Eigen::Index>(j));
        ss1[static_cast<std::size_t>(res.fit.kept[j])] = e * e;
        used[static_cast<std::size_t>(res.fit.kept[j])] = 1;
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
        if (row.df > 0) row.ss_type3 = std::max(0.0, growth);
        if (type1) {
            row.df = 0;
            for (int ci : term.col_indices) row.df += used[static_cast<std::size_t>(ci)];
        }
        if (row.df > 0) {
            row.ss = type1 ? row.ss_type1 : row.ss_type3;
            row.ms = row.ss / row.df;
            row.test = f_test(row.ss, row.df, res.sse, res.df_error, res.noise);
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

TermSpaces::TermSpaces(const LinearModelDesign& d, const AnovaFitSummary& fit, const st::core::JobContext& job) : d_(d), fit_(fit) {
    const Eigen::Index r = fit.fit.rank;
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(subset_columns(d.X, fit.fit.kept));
    job.throw_if_cancelled();
    q_ = qr.householderQ() * Eigen::MatrixXd::Identity(d.X.rows(), r);
    if (fit.type1) return;
    if (fit.fit.aliased.empty()) {
        const Eigen::MatrixXd R = qr.matrixQR().topRows(r).template triangularView<Eigen::Upper>();
        dual_ = R.transpose().triangularView<Eigen::Lower>().solve(Eigen::MatrixXd::Identity(r, r));
    } else {
        reduced_ = q_.transpose() * d.X;
    }
}

Eigen::MatrixXd TermSpaces::basis(std::size_t term) const {
    const Eigen::Index r = fit_.fit.rank;
    const Eigen::Index df = fit_.rows[term].df;
    const auto& own = d_.terms[term].col_indices;
    if (df <= 0) return Eigen::MatrixXd(r, 0);
    if (fit_.type1) {  // sequential: the term's own columns of Q
        Eigen::MatrixXd out = Eigen::MatrixXd::Zero(r, df);
        const std::set<int> mine(own.begin(), own.end());
        Eigen::Index c = 0;
        for (Eigen::Index j = 0; j < r; ++j) {
            if (mine.count(fit_.fit.kept[static_cast<std::size_t>(j)]) > 0) out(j, c++) = 1.0;
        }
        return out;
    }
    if (fit_.fit.aliased.empty()) {
        const Eigen::HouseholderQR<Eigen::MatrixXd> h(subset_columns(dual_, own));
        return h.householderQ() * Eigen::MatrixXd::Identity(r, df);
    }
    const std::set<int> drop(own.begin(), own.end());
    std::vector<int> others;
    for (int j = 0; j < static_cast<int>(d_.X.cols()); ++j) {
        if (drop.count(j) == 0) others.push_back(j);
    }
    Eigen::MatrixXd last = Eigen::MatrixXd::Zero(r, df);
    last.bottomRows(df).setIdentity();
    if (others.empty()) return last;
    const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> h(subset_columns(reduced_, others));
    return h.householderQ() * last;
}

// The sum of squares of a term is y'By with B a projection of rank df. Applied to the columns z of a random term it
// gives the coefficient sum(z'Bz) / df of that term's variance in the expected mean square. A random term has one
// column per cell of its factors: the cell's indicator, times the covariates for a random slope.
ErrorTerms choose_error_terms(const LinearModelDesign& d, AnovaFitSummary& fit, const std::vector<ErrorChoice>& choices,
                              st::core::JobContext& job) {
    ErrorTerms out;
    const std::size_t n_terms = d.terms.size();
    for (std::size_t t = 0; t < n_terms; ++t) {
        if (d.terms[t].random) out.random.push_back(t);
    }
    const Eigen::Index n = d.X.rows();
    const Eigen::Index r = fit.fit.rank;
    const std::size_t k = out.random.size();
    const auto choice = [&](std::size_t t) { return t < choices.size() ? choices[t].term : ErrorChoice::Automatic; };

    out.ems.assign(n_terms, std::vector<double>(k, 0.0));
    if (k > 0) {
        const TermSpaces spaces(d, fit, job);
        std::vector<Eigen::MatrixXd> cells;  // Q'Z for every random term
        std::vector<double> size;            // squared length of Z
        for (std::size_t t : out.random) {
            std::map<std::vector<int>, Eigen::Index> index;
            std::vector<Eigen::Index> cell(static_cast<std::size_t>(n));
            for (Eigen::Index i = 0; i < n; ++i) {
                std::vector<int> key;
                for (int f : d.terms[t].all_factors()) key.push_back(d.factors[static_cast<std::size_t>(f)].obs_level[static_cast<std::size_t>(i)]);
                cell[static_cast<std::size_t>(i)] = index.emplace(key, static_cast<Eigen::Index>(index.size())).first->second;
            }
            Eigen::MatrixXd W = Eigen::MatrixXd::Zero(r, static_cast<Eigen::Index>(index.size()));
            double total = 0.0;
            for (Eigen::Index i = 0; i < n; ++i) {
                double z = d.root_weight(i);
                for (int c : d.terms[t].covariates) z *= d.cov_cols[static_cast<std::size_t>(c)][static_cast<std::size_t>(i)];
                W.col(cell[static_cast<std::size_t>(i)]) += z * spaces.Q().row(i).transpose();
                total += z * z;
            }
            cells.push_back(std::move(W));
            size.push_back(total);
            job.throw_if_cancelled();
        }
        for (std::size_t t = 0; t < n_terms; ++t) {
            job.throw_if_cancelled();
            if (fit.rows[t].df <= 0) continue;
            const Eigen::MatrixXd basis = spaces.basis(t);
            for (std::size_t q = 0; q < k; ++q) {
                const double coef = (basis.transpose() * cells[q]).squaredNorm() / fit.rows[t].df;
                out.ems[t][q] = coef > 1e-9 * size[q] ? coef : 0.0;
            }
        }
    }
    // Variances of slopes and of intercepts have different units; the equations below are solved in comparable ones.
    std::vector<double> unit(k, 1.0);
    for (std::size_t q = 0; q < k; ++q) {
        double top = 0.0;
        for (const auto& e : out.ems) top = std::max(top, e[q]);
        if (!d.terms[out.random[q]].covariates.empty() && top > 0.0) unit[q] = top;
    }

    // Mean squares that can serve as error terms: the testable random terms and the residual (last).
    std::vector<std::size_t> usable;
    for (std::size_t q = 0; q < k; ++q) {
        if (fit.rows[out.random[q]].df > 0) usable.push_back(q);
    }
    const std::size_t residual_number = n_terms + 1;
    out.denominator.assign(n_terms, "");
    out.single.assign(n_terms, ErrorChoice::None);
    for (std::size_t t = 0; t < n_terms; ++t) {
        auto& row = fit.rows[t];
        if (row.df <= 0) continue;
        row.den_ms = kNaN;
        row.den_df = 0.0;
        row.test = {};
        if (const int e = choice(t); e != ErrorChoice::Automatic) {
            if (e == ErrorChoice::None) {
                out.denominator[t] = "none";
                continue;
            }
            const bool residual = e == ErrorChoice::Residual;
            const auto ei = static_cast<std::size_t>(std::max(e, 0));
            if (!residual && fit.rows[ei].df <= 0) {
                out.denominator[t] = "none available";
                continue;
            }
            row.den_ms = residual ? fit.mse : fit.rows[ei].ms;
            row.den_df = residual ? fit.df_error : fit.rows[ei].df;
            row.test = f_test(row.ss, row.df, row.den_ms * row.den_df, row.den_df, fit.noise);
            out.denominator[t] = "(" + std::to_string(residual ? residual_number : ei + 1) + ")";
            out.single[t] = e;
            continue;
        }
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
            for (Eigen::Index j = 0; j < m; ++j) A(eq, j) = out.ems[out.random[sources[static_cast<std::size_t>(j)]]][q] / unit[q];
            if (out.random[q] != t) target(eq) = out.ems[t][q] / unit[q];
        }
        A.row(static_cast<Eigen::Index>(k)).setOnes();
        target(static_cast<Eigen::Index>(k)) = 1.0;
        const Eigen::VectorXd w = A.completeOrthogonalDecomposition().solve(target);
        if ((A * w - target).cwiseAbs().maxCoeff() > 1e-7 * std::max(1.0, target.cwiseAbs().maxCoeff())) {
            out.denominator[t] = "none available";
            continue;
        }
        double ms = 0.0, spread = 0.0;
        int parts = 0, last = ErrorChoice::None;
        bool combined = false;
        for (Eigen::Index j = 0; j < unknowns; ++j) {
            if (std::abs(w(j)) < 1e-7) continue;
            const bool is_residual = j == m;
            const std::size_t term = is_residual ? 0 : out.random[sources[static_cast<std::size_t>(j)]];
            const double part = w(j) * (is_residual ? fit.mse : fit.rows[term].ms);
            ms += part;
            spread += part * part / (is_residual ? fit.df_error : fit.rows[term].df);
            const std::string number = "(" + std::to_string(is_residual ? residual_number : term + 1) + ")";
            const bool one = std::abs(std::abs(w(j)) - 1.0) < 1e-7;
            out.denominator[t] += (w(j) < 0.0 ? "-" : (out.denominator[t].empty() ? "" : "+")) +
                                  (one ? "" : fmt_num(std::abs(w(j)), 5)) + number;
            ++parts;
            last = is_residual ? ErrorChoice::Residual : static_cast<int>(term);
            combined = combined || std::abs(w(j) - 1.0) >= 1e-7;
        }
        const bool single = parts == 1 && !combined;
        if (!(ms > 0.0) && !single) continue;  // a negative combination of mean squares cannot be an error term
        if (single) out.single[t] = last;
        row.den_ms = ms;
        row.den_df = !single ? ms * ms / spread  // Satterthwaite
                     : last == ErrorChoice::Residual ? fit.df_error : fit.rows[static_cast<std::size_t>(last)].df;
        row.test = f_test(row.ss, row.df, ms * row.den_df, row.den_df, fit.noise);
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
        for (Eigen::Index j = 0; j < u; ++j) {
            const std::size_t q = usable[static_cast<std::size_t>(j)];
            A(i, j) = out.ems[term][q] / unit[q];
        }
        for (std::size_t q = 0; q < k; ++q) {
            if (fit.rows[out.random[q]].df <= 0 && out.ems[term][q] > 0.0) determined = false;  // confounded component
        }
    }
    if (determined) {
        const Eigen::FullPivLU<Eigen::MatrixXd> lu(A);
        if (lu.isInvertible()) {
            const Eigen::VectorXd s = lu.solve(b);
            for (Eigen::Index i = 0; i < u; ++i) {
                const std::size_t q = usable[static_cast<std::size_t>(i)];
                out.component[q] = s(i) / unit[q];
            }
        }
    }
    return out;
}

// Adjusted mean of a term's level combination: every term made up only of its factors takes its value there, other
// factors are averaged over their levels, and covariates are at their means. NaN when the design does not determine
// it (for example a level that never occurs with some other level).
Eigen::VectorXd ls_mean_row(const LinearModelDesign& d, const AnovaFitSummary& fit, const TermSpec& term, const std::vector<int>& level) {
    Eigen::VectorXd x0 = Eigen::VectorXd::Zero(d.X.cols());
    if (d.constant) x0(0) = 1.0;
    const auto own = term.all_factors();
    for (const auto& t : d.terms) {
        const auto needed = t.all_factors();
        const bool inside = std::all_of(needed.begin(), needed.end(), [&](int f) { return std::find(own.begin(), own.end(), f) != own.end(); });
        if (inside && !code_term(t, level, d.cov_means, [&](int j, double v) { x0(j) = v; })) return {};
    }
    if (!fit.fit.estimable(x0)) return {};
    return x0;
}

LsMean ls_mean(const LinearModelDesign& d, const AnovaFitSummary& fit, std::size_t term, const std::vector<int>& level) {
    const Eigen::VectorXd x0 = ls_mean_row(d, fit, d.terms[term], level);
    if (x0.size() == 0) return {};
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

std::vector<std::size_t> ls_means_counts(const LinearModelDesign& d, bool interactions) {
    std::vector<std::size_t> out;
    for (const auto& term : d.terms) {
        const std::size_t crossed = term.factors.size();
        if (crossed == 0 || !term.covariates.empty() || crossed > (interactions ? 2U : 1U)) continue;
        // Rows by nesting levels, then crossed levels
        std::map<std::vector<int>, std::size_t> counts;
        const std::size_t n = d.factors[static_cast<std::size_t>(term.factors[0])].obs_level.size();
        for (std::size_t i = 0; i < n; ++i) {
            std::vector<int> key;
            for (int f : term.nest) key.push_back(d.factors[static_cast<std::size_t>(f)].obs_level[i]);
            for (int f : term.factors) key.push_back(d.factors[static_cast<std::size_t>(f)].obs_level[i]);
            ++counts[key];
        }
        const std::vector<int> single = {-1};
        for (const auto& g : term.groups) {
            for (int a : g.levels[0]) {
                for (int b : crossed == 2 ? g.levels[1] : single) {
                    auto key = g.nest_levels;
                    key.push_back(a);
                    if (b >= 0) key.push_back(b);
                    const auto it = counts.find(key);
                    out.push_back(it == counts.end() ? 0 : it->second);
                }
            }
        }
    }
    return out;
}

// Expected mean squares, error terms and variance components, numbered from (1) in table order; the residual is last.
void add_error_term_tables(ProcedureOutput& out, const ProcedureRequest& req, const LinearModelDesign& d,
                           const AnovaFitSummary& fit, const ErrorTerms& e, const std::string& suffix) {
    const std::string residual = "(" + std::to_string(d.terms.size() + 1) + ")";
    if (!e.random.empty() && req.output_enabled("ems")) {
        TableOutput t;
        t.key = "ems";
        t.title = "Expected Mean Squares" + suffix;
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
        t.title = "F-Test Denominators" + suffix;
        t.headers = {"Source", "DF", "Mean Square", "Denominator"};
        for (std::size_t i = 0; i < d.terms.size(); ++i) {
            const auto& r = fit.rows[i];
            t.rows.push_back({cell_str(r.label), r.den_df > 0.0 ? cell_num(r.den_df) : cell_blank(), cell_num(r.den_ms), cell_str(e.denominator[i])});
        }
        t.footnotes.push_back("Combined mean squares have approximate degrees of freedom (Satterthwaite).");
        out.tables.push_back(std::move(t));
    }
    if (e.random.empty()) return;
    bool negative = false, slopes = false;
    TableOutput t;
    t.key = "variance_components";
    t.title = "Variance Components" + suffix;
    t.headers = {"Source", "Estimate"};
    for (std::size_t q = 0; q < e.random.size(); ++q) {
        const auto& label = d.terms[e.random[q]].label;
        negative = negative || e.component[q] < 0.0;
        slopes = slopes || !d.terms[e.random[q]].covariates.empty();
        out.scalars["var_" + label + suffix] = e.component[q];
        t.rows.push_back({cell_str(label), cell_num(e.component[q])});
    }
    out.scalars["var_Residual" + suffix] = fit.mse;
    t.rows.push_back({cell_str("Residual"), cell_num(fit.mse)});
    t.footnotes.push_back("Method of moments: mean squares set equal to their expected values.");
    if (slopes) t.footnotes.push_back("For a term with a covariate this is the variance of its random slopes, taken as independent of the other random effects.");
    if (negative) t.footnotes.push_back("A negative estimate means the component is indistinguishable from zero.");
    if (req.output_enabled("variance_components")) out.tables.push_back(std::move(t));
}

}  // namespace st::proc::cmp_detail
