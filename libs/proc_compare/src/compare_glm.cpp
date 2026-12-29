// =============================================================================
//  compare_glm.cpp — GLM, and the linear model analysis it shares with ANOVA
// =============================================================================

#include "compare_glm_tools.hpp"
#include "compare_response_plots.hpp"

#include "st/core/number.hpp"
#include "st/math/timeseries.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::cmp_detail {

using namespace st::engine;
using st::core::ErrorCode;
using st::core::make_error;

namespace {

// A sheet row that takes no part in the fit: left out by Select, or without a response.
struct ExtraRow {
    std::size_t row{0};
    bool excluded{false};
    std::vector<int> level;  // -1 for a level the fitted rows do not have
    std::vector<double> cov;
    std::vector<double> y;   // per response, NaN when missing
};

struct GlmData {
    std::vector<std::string> y_names;
    std::vector<std::vector<double>> y;  // per response
    std::vector<std::size_t> rows;
    LinearModelInput in;
    std::vector<ExtraRow> extra;
    std::set<int> random;
};

// The fitted model of one response.
struct ResponseFit {
    std::string name;
    std::string suffix;  // " [name]" when there are several responses
    std::vector<double> y;
    BoxCox power;
    LinearModelDesign design;
    AnovaFitSummary fit;
    ErrorTerms errors;
    bool has_random{false};
    bool chosen_errors{false};
};

// "name = value; name = value"
st::core::Result<std::vector<std::pair<std::string, std::string>>> parse_assignments(const std::string& text, const std::string& option) {
    std::vector<std::pair<std::string, std::string>> out;
    for (const auto& item : split_outside(text, ";\n")) {
        const auto eq = item.find('=');
        const std::string left = eq == std::string::npos ? std::string{} : trimmed(item.substr(0, eq));
        const std::string right = eq == std::string::npos ? std::string{} : trimmed(item.substr(eq + 1));
        if (left.empty() || right.empty()) return make_error(ErrorCode::InvalidArgument, option + ": '" + item + "' must look like name = value");
        out.emplace_back(left, right);
    }
    return out;
}

std::string lower_case(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

// Position of an effect named in an option among the terms of the model.
st::core::Result<std::size_t> find_term(const std::string& text, const std::string& option, const std::vector<TermSpec>& terms,
                                        const LinearModelInput& in) {
    for (std::size_t t = 0; t < terms.size(); ++t) {
        if (terms[t].label == text) return t;
    }
    auto parsed = parse_effects(text, in.factors, in.cov_names);
    if (!parsed) return make_error(ErrorCode::InvalidArgument, option + ": " + parsed.error().message);
    if (parsed->size() == 1) {
        const auto key = term_key(parsed->front());
        for (std::size_t t = 0; t < terms.size(); ++t) {
            if (term_key(terms[t]) == key) return t;
        }
    }
    return make_error(ErrorCode::InvalidArgument, option + ": '" + text + "' is not an effect of the model");
}

st::core::Result<std::vector<ErrorChoice>> read_error_choices(const std::string& text, const std::vector<TermSpec>& terms, const LinearModelInput& in) {
    std::vector<ErrorChoice> out(terms.size());
    const auto items = parse_assignments(text, "ErrorTerms");
    if (!items) return items.error();
    std::set<std::size_t> given;
    for (const auto& [effect, error] : *items) {
        const auto t = find_term(effect, "ErrorTerms", terms, in);
        if (!t) return t.error();
        if (!given.insert(*t).second) return make_error(ErrorCode::InvalidArgument, "ErrorTerms: " + terms[*t].label + " is listed twice");
        const std::string word = lower_case(error);
        if (word == "automatic") {
            out[*t].term = ErrorChoice::Automatic;
        } else if (word == "none") {
            out[*t].term = ErrorChoice::None;
        } else if (word == "residual") {
            out[*t].term = ErrorChoice::Residual;
        } else {
            const auto e = find_term(error, "ErrorTerms", terms, in);
            if (!e) return e.error();
            if (*e == *t) return make_error(ErrorCode::InvalidArgument, "ErrorTerms: " + terms[*t].label + " cannot be its own error term");
            out[*t].term = static_cast<int>(*e);
        }
    }
    return out;
}

// Puts the listed levels first, in the order given.
st::core::Result<bool> apply_level_order(const std::string& text, std::vector<FactorInfo>& factors) {
    const auto items = parse_assignments(text, "LevelOrder");
    if (!items) return items.error();
    for (const auto& [name, list] : *items) {
        const auto f = std::find_if(factors.begin(), factors.end(), [&](const auto& x) { return st::model::Datasheet::name_eq(x.name, name); });
        if (f == factors.end()) return make_error(ErrorCode::InvalidArgument, "LevelOrder: " + name + " is not one of the Factors");
        std::vector<std::size_t> order;
        for (const auto& level : split_outside(list, ",")) {
            const auto at = static_cast<std::size_t>(std::find(f->levels.begin(), f->levels.end(), level) - f->levels.begin());
            if (at == f->levels.size()) return make_error(ErrorCode::InvalidArgument, "LevelOrder: " + name + " has no level '" + level + "' in the rows used");
            if (std::find(order.begin(), order.end(), at) == order.end()) order.push_back(at);
        }
        for (std::size_t i = 0; i < f->levels.size(); ++i) {
            if (std::find(order.begin(), order.end(), i) == order.end()) order.push_back(i);
        }
        std::vector<int> remap(order.size());
        std::vector<std::string> levels;
        for (std::size_t i = 0; i < order.size(); ++i) {
            remap[order[i]] = static_cast<int>(i);
            levels.push_back(f->levels[order[i]]);
        }
        f->levels = std::move(levels);
        for (int& lv : f->obs_level) lv = remap[static_cast<std::size_t>(lv)];
    }
    return true;
}

void add_anova_tables(ProcedureOutput& out, const ProcedureRequest& req, const ResponseFit& m) {
    const auto& fit = m.fit;
    std::string untestable, partial;
    for (const auto& r : fit.rows) {
        if (r.df == 0) untestable += (untestable.empty() ? "" : ", ") + r.label;
        else if (r.df < r.nominal_df) partial += (partial.empty() ? "" : ", ") + r.label;
        out.scalars["f_" + r.label + m.suffix] = r.test.f;
        out.scalars["p_" + r.label + m.suffix] = r.test.p;
        out.scalars["ss3_" + r.label + m.suffix] = r.ss_type3;
        out.scalars["df_" + r.label + m.suffix] = r.df;
        if (m.has_random || m.chosen_errors) {
            out.scalars["error_ms_" + r.label + m.suffix] = r.den_ms;
            out.scalars["error_df_" + r.label + m.suffix] = r.den_df;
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
        t.title = std::string("Analysis of Variance (Type ") + (fit.type1 ? "I" : "III") + " Sum of Squares)" + m.suffix;
        t.headers = {"Source", "Type III SS", "Type I SS", "DF", "Mean Square", "F-Ratio", "P-Value"};
        for (const auto& r : fit.rows) {
            t.rows.push_back({
                cell_str(r.label), cell_num(r.ss_type3), cell_num(r.ss_type1),
                cell_int(r.df), cell_num(r.ms), cell_num(r.test.f), cell_num(r.test.p)
            });
        }
        t.rows.push_back({cell_str("Residual"), cell_num(fit.sse), cell_num(fit.sse),
                          cell_int(fit.df_error), cell_num(fit.mse), cell_blank(), cell_blank()});
        t.rows.push_back({cell_str(m.design.constant ? "Total (corrected)" : "Total"), cell_num(fit.sst), cell_num(fit.sst),
                          cell_int(fit.df_total), cell_blank(), cell_blank(), cell_blank()});
        t.footnotes.push_back("R-squared = " + fmt_num(fit.r_squared * 100.0, 4) +
                              "%, Adj R-squared = " + fmt_num(fit.adj_r_squared * 100.0, 4) +
                              "%, Overall F = " + fmt_num(fit.overall.f, 4) +
                              " (p = " + fmt_pval(fit.overall.p) + ")");
        if (!untestable.empty()) t.footnotes.push_back("Not testable: " + untestable);
        if (m.has_random) t.footnotes.push_back("The model has random factors: each F-ratio uses the error term listed under F-Test Denominators.");
        else if (m.chosen_errors) t.footnotes.push_back("F-ratios use the error terms listed under F-Test Denominators.");
        if (fit.type1) t.footnotes.push_back("Mean squares and tests use the Type I (sequential) sums of squares.");
        if (m.power.active) t.footnotes.push_back("The analysis is of the Box-Cox transformed values of " + m.name + ".");
        out.tables.push_back(std::move(t));
    }
    if (m.has_random || m.chosen_errors) add_error_term_tables(out, req, m.design, fit, m.errors, m.suffix);
}

void add_box_cox_table(ProcedureOutput& out, const ProcedureRequest& req, const ResponseFit& m) {
    const auto& b = m.power;
    if (!b.active) return;
    out.scalars["lambda" + m.suffix] = b.lambda;
    if (b.at_limit) {
        out.warnings.push_back("The best power for " + m.name + " lies at the edge of the search range (-5 to 5); it is not a true optimum and has no confidence interval.");
    } else if (b.optimized && (std::isnan(b.ci_lower) || std::isnan(b.ci_upper))) {
        out.warnings.push_back("A confidence limit for the power of " + m.name + " lies outside the search range (-5 to 5) and is not shown.");
    }
    if (!req.output_enabled("box_cox")) return;
    TableOutput t;
    t.key = "box_cox";
    t.title = "Box-Cox Transformation of " + m.name;
    t.headers = {"Quantity", "Value"};
    t.rows = {{cell_str(b.optimized ? "Power (lambda1), optimized" : "Power (lambda1), specified"), cell_num(b.lambda)},
              {cell_str("Shift (lambda2)"), cell_num(b.shift)},
              {cell_str("Geometric mean"), cell_num(std::exp(b.log_g))}};
    if (b.optimized) {
        t.rows.push_back({cell_str("Approx. 95% confidence limit for power, lower"), cell_num(b.ci_lower)});
        t.rows.push_back({cell_str("Approx. 95% confidence limit for power, upper"), cell_num(b.ci_upper)});
    }
    t.footnotes.push_back("W = 1 + ((Y + shift)^power - 1) / (power g^(power - 1)), or 1 + g ln(Y + shift) for power 0; g is the geometric mean of Y + shift. "
                          "The tables show W; predictions are converted back to Y.");
    out.tables.push_back(std::move(t));
}

// Two-sided limits, or a one-sided bound with the other end left blank.
struct Interval {
    std::string kind{"two-sided"};
    double t{kNaN};
    Interval(const std::string& k, double conf_pct, double df)
        : kind(k), t(st::math::t_quantile(k == "two-sided" ? 0.5 + conf_pct / 200.0 : conf_pct / 100.0, df)) {}
    [[nodiscard]] double lower(double b, double se) const { return kind == "upper" ? kNaN : b - t * se; }
    [[nodiscard]] double upper(double b, double se) const { return kind == "lower" ? kNaN : b + t * se; }
};

void add_coefficients(ProcedureOutput& out, const ProcedureRequest& req, const ResponseFit& m, double conf_pct, const std::string& interval) {
    const auto& design = m.design;
    const auto& fit = m.fit;
    const Interval limits(interval, conf_pct, fit.df_error);
    const std::set<int> aliased(fit.fit.aliased.begin(), fit.fit.aliased.end());
    if (req.output_enabled("coefficients")) {
        TableOutput t;
        t.key = "coefficients";
        t.title = "Parameter Estimates" + m.suffix;
        t.headers = {"Parameter", "Estimate", "Std. Error", "T-Statistic", "P-Value", "Lower Limit", "Upper Limit", "V.I.F."};
        const Eigen::VectorXd root = design.sqrt_w.size() > 0 ? design.sqrt_w : Eigen::VectorXd::Ones(design.X.rows()).eval();
        for (Eigen::Index j = 0; j < fit.fit.beta.size(); ++j) {
            const std::string name = design.param_names[static_cast<std::size_t>(j)];
            if (aliased.count(static_cast<int>(j)) > 0) {
                t.rows.push_back({cell_str(name), cell_blank(), cell_blank(), cell_blank(), cell_blank(),
                                  cell_blank(), cell_blank(), cell_blank()});
                continue;
            }
            const double b = fit.fit.beta(j);
            const bool exact = fit.sse <= fit.noise;
            const double se = exact ? 0.0 : std::sqrt(fit.mse * fit.fit.xtx_inv(j, j));
            const double x_max = std::max(design.X.col(j).cwiseAbs().maxCoeff(), 1e-300);
            const double tv = t_ratio(b, se, exact ? 1e3 * max_abs(m.y) / x_max : 0.0);
            double vif = kNaN;
            if (!design.constant) {
                vif = fit.fit.xtx_inv(j, j) * design.X.col(j).squaredNorm();
            } else if (j > 0) {
                const Eigen::VectorXd centred = design.X.col(j) - root * (root.dot(design.X.col(j)) / root.squaredNorm());
                vif = fit.fit.xtx_inv(j, j) * centred.squaredNorm();
            }
            t.rows.push_back({
                cell_str(name), cell_num(b), cell_num(se), cell_num(tv),
                cell_num(p_from_t(tv, fit.df_error, Tail::TwoSided)),
                cell_num(limits.lower(b, se)), cell_num(limits.upper(b, se)), cell_num(vif)
            });
        }
        t.footnotes.push_back("Limits: " + fmt_num(conf_pct, 4) + "% confidence" + (interval == "two-sided" ? "." : ", one-sided."));
        if (!aliased.empty()) {
            t.footnotes.push_back("Blank: the column is a linear combination of the ones above it, so it has no separate estimate.");
        }
        out.tables.push_back(std::move(t));
    }
    if (req.output_enabled("correlations", false)) {
        const auto& kept = fit.fit.kept;
        if (kept.size() > 100) {
            out.warnings.push_back("The correlation matrix of the coefficients is not shown for more than 100 coefficients.");
            return;
        }
        TableOutput t;
        t.key = "correlations";
        t.title = "Correlations of the Coefficient Estimates" + m.suffix;
        t.headers = {"Parameter"};
        for (int j : kept) t.headers.push_back(design.param_names[static_cast<std::size_t>(j)]);
        const auto& V = fit.fit.xtx_inv;
        for (int i : kept) {
            std::vector<CellValue> row = {cell_str(design.param_names[static_cast<std::size_t>(i)])};
            for (int j : kept) row.push_back(cell_num(i == j ? 1.0 : V(i, j) / std::sqrt(V(i, i) * V(j, j))));
            t.rows.push_back(std::move(row));
        }
        out.tables.push_back(std::move(t));
    }
}

st::core::Result<bool> add_manova(ProcedureOutput& out, const ProcedureRequest& req, const std::vector<ResponseFit>& fits, st::core::JobContext& job) {
    const auto& d = fits[0].design;
    const auto& fit = fits[0].fit;
    const auto p = static_cast<Eigen::Index>(fits.size());
    const Eigen::Index n = d.X.rows();
    Eigen::MatrixXd Y(n, p), R(n, p);
    bool varies = true;
    for (Eigen::Index j = 0; j < p; ++j) {
        const auto& f = fits[static_cast<std::size_t>(j)];
        Y.col(j) = f.design.y;
        R.col(j) = f.fit.fit.residuals;
        varies = varies && f.fit.sse > f.fit.noise;
    }
    const Eigen::MatrixXd residual = R.transpose() * R;
    const TermSpaces spaces(d, fit, job);
    const Eigen::MatrixXd QY = spaces.Q().transpose() * Y;
    std::vector<Eigen::MatrixXd> H;
    for (std::size_t t = 0; t < d.terms.size(); ++t) {
        job.throw_if_cancelled();
        const Eigen::MatrixXd part = spaces.basis(t).transpose() * QY;
        H.push_back(part.transpose() * part);
    }

    TableOutput t;
    t.key = "manova";
    t.title = "Multivariate Analysis of Variance (MANOVA)";
    t.headers = {"Source", "Statistic", "Value", "F-Ratio", "Num. DF", "Den. DF", "P-Value", "s", "m", "n"};
    std::vector<TableOutput> matrices;
    const auto matrix_table = [&](const std::string& title, const Eigen::MatrixXd& M) {
        TableOutput mt;
        mt.key = "manova_matrices";
        mt.title = title;
        mt.headers = {"Response"};
        for (const auto& f : fits) mt.headers.push_back(f.name);
        for (Eigen::Index i = 0; i < p; ++i) {
            std::vector<CellValue> row = {cell_str(fits[static_cast<std::size_t>(i)].name)};
            for (Eigen::Index j = 0; j < p; ++j) row.push_back(cell_num(M(i, j)));
            mt.rows.push_back(std::move(row));
        }
        matrices.push_back(std::move(mt));
    };
    std::string missing;
    for (std::size_t k = 0; k < d.terms.size(); ++k) {
        const std::string& label = d.terms[k].label;
        const bool special = fits[0].has_random || fits[0].chosen_errors;
        const int error = special ? fits[0].errors.single[k] : ErrorChoice::Residual;
        ManovaTest r;
        if (fit.rows[k].df > 0 && error != ErrorChoice::None && varies) {
            const bool own = error != ErrorChoice::Residual;
            const auto e = static_cast<std::size_t>(std::max(error, 0));
            r = manova_test(H[k], own ? H[e] : residual, fit.rows[k].df, own ? fit.rows[e].df : fit.df_error);
            matrix_table("Hypothesis Matrix H for " + label, H[k]);
            if (own) matrix_table("Error Matrix E for " + label + " (" + d.terms[e].label + ")", H[e]);
        }
        if (std::isnan(r.wilks)) missing += (missing.empty() ? "" : ", ") + label;
        const auto add = [&](const char* name, double value, const ManovaTest::F& f) {
            t.rows.push_back({cell_str(label), cell_str(name), cell_num(value), cell_num(f.f), cell_num(f.df1), cell_num(f.df2), cell_num(f.p),
                              cell_num(r.s), cell_num(r.m), cell_num(r.n)});
        };
        add("Wilks' lambda", r.wilks, r.f_wilks);
        add("Pillai trace", r.pillai, r.f_pillai);
        add("Hotelling-Lawley trace", r.hotelling, r.f_hotelling);
        add("Roy's greatest root", r.roy_root / (1.0 + r.roy_root), r.f_roy);
        t.rows.push_back({cell_str(label), cell_str("Largest eigenvalue of H E^-1"), cell_num(r.roy_root), cell_blank(), cell_blank(), cell_blank(),
                          cell_blank(), cell_blank(), cell_blank(), cell_blank()});
        out.scalars["wilks_" + label] = r.wilks;
        out.scalars["pillai_" + label] = r.pillai;
        out.scalars["hotelling_" + label] = r.hotelling;
        out.scalars["roy_" + label] = r.roy_root / (1.0 + r.roy_root);
        out.scalars["wilks_p_" + label] = r.f_wilks.p;
        out.scalars["pillai_p_" + label] = r.f_pillai.p;
        out.scalars["hotelling_p_" + label] = r.f_hotelling.p;
    }
    t.footnotes.push_back("The F-tests are exact when s = 1, and for Wilks' lambda also when s = 2; otherwise they are approximate. For Roy's root with s > 1, "
                          "F is an upper bound, so its P-value is a lower bound.");
    if (!missing.empty()) {
        const std::string text = "MANOVA is not available for " + missing +
                                 ": it needs a testable effect, one mean square as error term with at least as many degrees of freedom as responses, "
                                 "and responses that are not linear combinations of each other.";
        t.footnotes.push_back(text);
        out.warnings.push_back(text);
    }
    matrix_table("Error Matrix E (Residual)", residual);
    if (req.output_enabled("manova")) out.tables.push_back(std::move(t));
    if (req.output_enabled("manova_matrices")) {
        for (auto& mt : matrices) out.tables.push_back(std::move(mt));
    }
    return true;
}

// ---- Prediction and residual tables ------------------------------------------

struct Prediction {
    double value{kNaN}, se_forecast{kNaN}, se_mean{kNaN};  // in the metric of the fit
    bool average{false};  // some effect was set to its average
};

Prediction predict(const ResponseFit& m, const std::vector<int>& level, const std::vector<double>& cov) {
    Prediction p;
    bool complete = true;
    const Eigen::VectorXd x0 = design_row(m.design, level, cov, &complete);
    p.average = !complete;
    if (!m.fit.fit.estimable(x0)) return p;
    const double q = std::max(0.0, x0.dot(m.fit.fit.xtx_inv * x0));
    p.value = x0.dot(m.fit.fit.beta);
    p.se_mean = std::sqrt(m.fit.mse * q);
    p.se_forecast = std::sqrt(m.fit.mse * (1.0 + q));
    return p;
}

// A pair of limits converted to the units of Y. W always rises with Y, so they stay in order.
std::pair<double, double> back(const BoxCox& b, double lo, double hi) { return {b.inverse(lo), b.inverse(hi)}; }

void add_statistics(ProcedureOutput& out, const ProcedureRequest& req, const GlmData& data, const ResponseFit& m, std::size_t response, const Diagnostics& g) {
    struct Errors {
        double n{0.0}, ss{0.0}, abs{0.0}, pct{0.0}, sum{0.0}, sum_pct{0.0};
        void add(double y, double e) {
            n += 1.0;
            ss += e * e;
            abs += std::abs(e);
            sum += e;
            pct += y != 0.0 ? 100.0 * std::abs(e / y) : kNaN;
            sum_pct += y != 0.0 ? 100.0 * e / y : kNaN;
        }
    } est, val;
    for (std::size_t i = 0; i < g.residual.size(); ++i) est.add(g.fitted[i] + g.residual[i], g.residual[i]);
    for (const auto& x : data.extra) {
        if (!x.excluded || std::isnan(x.y[response])) continue;
        const double y = m.power.apply(x.y[response]);
        const auto p = predict(m, x.level, x.cov);
        if (std::isfinite(y) && std::isfinite(p.value) && !p.average) val.add(y, y - p.value);
    }
    out.scalars["mae" + m.suffix] = g.mae;
    if (std::isfinite(g.durbin_watson)) out.scalars["durbin_watson" + m.suffix] = g.durbin_watson;
    if (std::isfinite(g.dw_p)) out.scalars["durbin_watson_p" + m.suffix] = g.dw_p;
    if (val.n > 1.0) {
        out.scalars["validation_n" + m.suffix] = val.n;
        out.scalars["validation_mse" + m.suffix] = val.ss / (val.n - 1.0);
    }
    if (!req.output_enabled("statistics")) return;
    TableOutput t;
    t.key = "statistics";
    t.title = "Model Statistics" + m.suffix;
    t.headers = {"Statistic", "Value"};
    t.rows = {{cell_str("R-Squared (%)"), cell_num(100.0 * m.fit.r_squared)},
              {cell_str("R-Squared adjusted for d.f. (%)"), cell_num(100.0 * m.fit.adj_r_squared)},
              {cell_str("Standard Error of Est."), cell_num(std::sqrt(m.fit.mse))},
              {cell_str("Mean Absolute Error"), cell_num(g.mae)},
              {cell_str("Durbin-Watson Statistic"), cell_num(g.durbin_watson)},
              {cell_str("Durbin-Watson P-Value"), cell_num(g.dw_p)}};
    out.tables.push_back(std::move(t));
    TableOutput r;
    r.key = "statistics";
    r.title = "Residual Analysis" + m.suffix;
    r.headers = {"", "Estimation", "Validation"};
    const auto row = [&](const char* name, double a, double b) { r.rows.push_back({cell_str(name), cell_num(a), val.n > 0.0 ? cell_num(b) : cell_blank()}); };
    r.rows.push_back({cell_str("N"), cell_int(static_cast<int64_t>(est.n)), val.n > 0.0 ? cell_int(static_cast<int64_t>(val.n)) : cell_blank()});
    row("MSE", m.fit.mse, val.n > 1.0 ? val.ss / (val.n - 1.0) : kNaN);
    row("MAE", g.mae, val.abs / val.n);
    row("MAPE", est.pct / est.n, val.pct / val.n);
    row("ME", est.sum / est.n, val.sum / val.n);
    row("MPE", est.sum_pct / est.n, val.sum_pct / val.n);
    r.footnotes.push_back("Validation: rows left out by Select or excluded, predicted by the fitted model.");
    out.tables.push_back(std::move(r));
}

st::core::Result<bool> add_reports(ProcedureOutput& out, const ProcedureRequest& req, const GlmData& data, const ResponseFit& m, std::size_t response,
                                   const Diagnostics& g, double conf_pct) {
    const auto which = choice_option(req, "ReportRows", "missing Y", {"missing Y", "all"});
    if (!which) return which.error();
    const bool all = *which == "all";
    if (!req.output_enabled("reports")) return true;
    const double tq = st::math::t_quantile(0.5 + conf_pct / 200.0, m.fit.df_error);
    TableOutput t;
    t.key = "reports";
    t.title = "Regression Results" + m.suffix;
    const std::string c = fmt_num(conf_pct, 4) + "% CL";
    t.headers = {"Row"};
    if (all) t.headers.insert(t.headers.end(), {"Observed", "Residual", "Studentized Residual"});
    t.headers.insert(t.headers.end(), {"Fitted Value", "Stnd. Error for Forecast", "Lower " + c + " for Forecast", "Upper " + c + " for Forecast",
                                       "Lower " + c + " for Mean", "Upper " + c + " for Mean"});
    bool averaged = false, blank = false;
    const auto add = [&](std::size_t row, const Prediction& p, double observed, double residual, double studentized) {
        std::vector<CellValue> r = {cell_int(static_cast<int64_t>(row + 1))};
        if (all) {
            for (double v : {observed, residual, studentized}) r.push_back(cell_num(v));
        }
        averaged = averaged || p.average;
        blank = blank || std::isnan(p.value);
        const auto f = back(m.power, p.value - tq * p.se_forecast, p.value + tq * p.se_forecast);
        const auto e = back(m.power, p.value - tq * p.se_mean, p.value + tq * p.se_mean);
        for (double v : {m.power.inverse(p.value), p.se_forecast, f.first, f.second, e.first, e.second}) r.push_back(cell_num(v));
        t.rows.push_back(std::move(r));
    };
    std::size_t next = 0;
    const auto add_fitted = [&](std::size_t before) {
        for (; all && next < data.rows.size() && data.rows[next] < before; ++next) {
            std::vector<double> cov;
            for (const auto& col : data.in.cov_cols) cov.push_back(col[next]);
            std::vector<int> level;
            for (const auto& f : m.design.factors) level.push_back(f.obs_level[next]);
            add(data.rows[next], predict(m, level, cov), data.y[response][next], g.residual[next], g.studentized[next]);
        }
    };
    for (const auto& x : data.extra) {
        add_fitted(x.row);
        if (x.excluded ? !all : !std::isnan(x.y[response])) continue;
        const auto p = predict(m, x.level, x.cov);
        const double w = std::isnan(x.y[response]) ? kNaN : m.power.apply(x.y[response]);
        add(x.row, p, x.y[response], w - p.value, kNaN);
    }
    add_fitted(static_cast<std::size_t>(-1));
    if (t.rows.empty()) return true;
    if (averaged) t.footnotes.push_back("A factor level or combination that the fitted rows do not have is set to the average effect.");
    if (blank) t.footnotes.push_back("Blank: the fitted rows do not determine this prediction.");
    if (m.power.active) t.footnotes.push_back("Predictions and limits are converted back to the units of " + m.name + "; standard errors and residuals are in the transformed metric.");
    out.tables.push_back(std::move(t));
    return true;
}

void add_influence(ProcedureOutput& out, const ProcedureRequest& req, const GlmData& data, const ResponseFit& m, const Diagnostics& g) {
    const double n = static_cast<double>(g.fitted.size());
    const double p = m.fit.fit.rank;
    if (req.output_enabled("unusual_residuals", false)) {
        TableOutput t;
        t.key = "unusual_residuals";
        t.title = "Unusual Residuals" + m.suffix;
        t.headers = {"Row", "Y", "Predicted Y", "Residual", "Studentized Residual"};
        for (std::size_t i = 0; i < g.fitted.size(); ++i) {
            if (!(std::abs(g.studentized[i]) >= 2.0)) continue;
            t.rows.push_back({cell_int(static_cast<int64_t>(data.rows[i] + 1)), cell_num(g.fitted[i] + g.residual[i]), cell_num(g.fitted[i]),
                              cell_num(g.residual[i]), cell_num(g.studentized[i])});
        }
        t.footnotes.push_back(t.rows.empty() ? "No Studentized residual is 2 or more in absolute value." : "Studentized residuals of 2 or more in absolute value.");
        out.scalars["n_unusual"] = static_cast<double>(t.rows.size());
        out.tables.push_back(std::move(t));
    }
    if (req.output_enabled("influential_points", false)) {
        TableOutput t;
        t.key = "influential_points";
        t.title = "Influential Points" + m.suffix;
        t.headers = {"Row", "Leverage", "Mahalanobis Distance", "DFITS", "Cook's Distance"};
        const double cook_limit = st::math::f_quantile(0.5, p, n - p);
        for (std::size_t i = 0; i < g.fitted.size(); ++i) {
            if (!(g.leverage[i] > 3.0 * p / n || std::abs(g.dfits[i]) > 2.0 * std::sqrt(p / n) || g.cooks[i] > cook_limit)) continue;
            t.rows.push_back({cell_int(static_cast<int64_t>(data.rows[i] + 1)), cell_num(g.leverage[i]), cell_num(g.mahalanobis[i]), cell_num(g.dfits[i]),
                              cell_num(g.cooks[i])});
        }
        t.footnotes.push_back("Average leverage of a single data point = " + fmt_num(p / n));
        t.footnotes.push_back("Listed: leverage above 3 times the average, |DFITS| above 2 sqrt(p/n), or Cook's distance above the median of F(p, n - p).");
        out.scalars["n_influential"] = static_cast<double>(t.rows.size());
        out.tables.push_back(std::move(t));
    }
}

// ---- Plots --------------------------------------------------------------------

PlotSeries points(const std::string& name, std::vector<double> x, std::vector<double> y, const char* color = "#2563EB") {
    PlotSeries s;
    s.name = name;
    s.kind = PlotKind::Scatter;
    s.color = color;
    s.x = std::move(x);
    s.y = std::move(y);
    return s;
}

PlotSeries line(const std::string& name, std::vector<double> x, std::vector<double> y, const char* color, const char* style = "solid") {
    PlotSeries s = points(name, std::move(x), std::move(y), color);
    s.kind = PlotKind::Line;
    s.line_style = style;
    s.show_line = true;
    s.show_markers = false;
    return s;
}

// Values of a factor (level numbers) or covariate for the horizontal axis.
struct Axis {
    std::string name;
    std::vector<double> values;
    std::vector<std::string> labels;  // per observation, factors only
    int factor{-1};
    int covariate{-1};
};

st::core::Result<Axis> find_axis(const std::string& name, const std::string& option, const LinearModelInput& in) {
    Axis a;
    const std::size_t nf = in.factors.size();
    std::size_t at = nf + in.cov_names.size();
    for (std::size_t i = 0; i < nf + in.cov_names.size() && at == nf + in.cov_names.size(); ++i) {
        const auto& candidate = i < nf ? in.factors[i].name : in.cov_names[i - nf];
        if (name.empty() || st::model::Datasheet::name_eq(candidate, name)) at = i;
    }
    if (at == nf + in.cov_names.size()) return make_error(ErrorCode::InvalidArgument, option + ": '" + name + "' is not one of the factors");
    if (at < nf) {
        const auto& f = in.factors[at];
        a.factor = static_cast<int>(at);
        a.name = f.name;
        for (int lv : f.obs_level) {
            a.values.push_back(lv + 1.0);
            a.labels.push_back(f.levels[static_cast<std::size_t>(lv)]);
        }
    } else {
        a.covariate = static_cast<int>(at - nf);
        a.name = in.cov_names[at - nf];
        a.values = in.cov_cols[at - nf];
    }
    return a;
}

const std::vector<std::string>& interval_kinds() {
    static const std::vector<std::string> k = {"Confidence", "LSD", "Tukey", "Scheffe", "Bonferroni"};
    return k;
}

// Half-width of the interval around each mean. Except for confidence intervals, two of them just touch when the
// means differ by the method's critical difference (equal standard errors, uncorrelated means).
double mean_multiplier(const std::string& kind, double conf_pct, const LevelMeans& m) {
    const double conf = conf_pct / 100.0;
    if (!(m.df > 0.0)) return kNaN;
    if (kind == "Confidence") return st::math::t_quantile(0.5 + 0.5 * conf, m.df);
    const int k = static_cast<int>(m.mean.size());
    return comparison_multiplier(kind, conf, k, m.df, 0.5 * k * (k - 1.0)) / std::sqrt(2.0);
}

std::string interval_title(const std::string& kind, double conf_pct) {
    return fmt_num(conf_pct, 4) + " Percent " + (kind == "Tukey" ? "Tukey HSD" : kind) + " Intervals";
}

// Term with exactly these factors and no covariates; nested: also inside the levels of other factors.
std::optional<std::size_t> means_term(const LinearModelDesign& d, std::vector<int> factors, bool nested = true) {
    std::sort(factors.begin(), factors.end());
    for (std::size_t t = 0; t < d.terms.size(); ++t) {
        auto own = d.terms[t].factors;
        std::sort(own.begin(), own.end());
        if (!d.terms[t].nest.empty() && !nested) continue;
        if (own == factors && d.terms[t].covariates.empty()) return t;
    }
    return std::nullopt;
}

// Numbers separated by commas; anything else is an error.
st::core::Result<std::vector<double>> parse_numbers(const std::string& text, const std::string& option) {
    std::vector<double> out;
    for (const auto& item : split_outside(text, ",")) {
        double v = 0.0;
        const auto r = st::core::from_chars(item.data(), item.data() + item.size(), v);
        if (r.ec != std::errc{} || r.ptr != item.data() + item.size() || !std::isfinite(v)) {
            return make_error(ErrorCode::InvalidArgument, option + ": '" + item + "' is not a number");
        }
        out.push_back(v);
    }
    return out;
}

// Plots of the fitted response over the ranges of two or three quantitative factors
st::core::Result<bool> add_response_plots(ProcedureOutput& out, const ProcedureRequest& req, const GlmData& data, const ResponseFit& m, st::core::JobContext& job) {
    const auto& in = data.in;
    const auto wanted = [&](const char* key) { return req.output_enabled(key, false); };
    const bool surface = wanted("surface"), contour = wanted("contour"), square = wanted("square"), cube = wanted("cube");
    const bool trellis = wanted("trellis"), contours_3d = wanted("contours_3d"), mesh_3d = wanted("mesh_3d");
    if (!surface && !contour && !square && !cube && !trellis && !contours_3d && !mesh_3d) return true;

    std::vector<std::size_t> axes;
    for (const auto& name : split_outside(req.option_str("SurfaceFactors"), ",;")) {
        const auto a = find_axis(name, "SurfaceFactors", in);
        if (!a) return a.error();
        if (a->covariate < 0) return make_error(ErrorCode::InvalidArgument, "SurfaceFactors: " + name + " is not a quantitative factor");
        const auto c = static_cast<std::size_t>(a->covariate);
        if (std::find(axes.begin(), axes.end(), c) != axes.end()) return make_error(ErrorCode::InvalidArgument, "SurfaceFactors: " + name + " is listed twice");
        axes.push_back(c);
    }
    if (axes.size() == 1 || axes.size() > 3) return make_error(ErrorCode::InvalidArgument, "SurfaceFactors needs two different quantitative factors, or three for a cube");
    if (in.cov_names.size() < 2) {
        out.warnings.push_back("Surface and contour plots need at least two quantitative factors.");
        return true;
    }
    for (std::size_t c = 0; axes.size() < 3 && c < in.cov_names.size(); ++c) {
        if (std::find(axes.begin(), axes.end(), c) == axes.end()) axes.push_back(c);
    }

    auto cov = m.design.cov_means;
    std::vector<int> level(m.design.factors.size(), -1);
    const auto holds = parse_assignments(req.option_str("Hold"), "Hold");
    if (!holds) return holds.error();
    for (const auto& [name, value] : *holds) {
        const auto a = find_axis(name, "Hold", in);
        if (!a) return a.error();
        if (a->covariate >= 0) {
            const auto v = parse_numbers(value, "Hold");
            if (!v) return v.error();
            if (v->size() != 1) return make_error(ErrorCode::InvalidArgument, "Hold: '" + value + "' is not a number");
            cov[static_cast<std::size_t>(a->covariate)] = v->front();
        } else {
            const auto& levels = m.design.factors[static_cast<std::size_t>(a->factor)].levels;
            const auto at = std::find(levels.begin(), levels.end(), value);
            if (at == levels.end()) return make_error(ErrorCode::InvalidArgument, "Hold: " + name + " has no level '" + value + "'");
            level[static_cast<std::size_t>(a->factor)] = static_cast<int>(at - levels.begin());
        }
    }

    // Range of every quantitative factor: that of the data unless given
    std::vector<ResponseAxis> range;
    std::vector<double> step(in.cov_names.size(), 0.0);
    for (std::size_t c = 0; c < in.cov_names.size(); ++c) {
        const auto [lo, hi] = std::minmax_element(in.cov_cols[c].begin(), in.cov_cols[c].end());
        range.push_back({in.cov_names[c], *lo, *hi});
    }
    const auto ranges = parse_assignments(req.option_str("Ranges"), "Ranges");
    if (!ranges) return ranges.error();
    for (const auto& [name, value] : *ranges) {
        const auto a = find_axis(name, "Ranges", in);
        if (!a) return a.error();
        if (a->covariate < 0) return make_error(ErrorCode::InvalidArgument, "Ranges: " + name + " is not a quantitative factor");
        const auto v = parse_numbers(value, "Ranges");
        if (!v) return v.error();
        if (v->size() < 2 || v->size() > 3 || !((*v)[0] < (*v)[1]) || (v->size() == 3 && !((*v)[2] > 0.0))) {
            return make_error(ErrorCode::InvalidArgument, "Ranges: '" + value + "' must be low, high or low, high, by with low < high and by > 0");
        }
        const auto c = static_cast<std::size_t>(a->covariate);
        range[c].low = (*v)[0];
        range[c].high = (*v)[1];
        if (v->size() == 3) step[c] = (*v)[2];
    }
    ContourRange contours;
    if (const std::string text = trimmed(req.option_str("Contours")); !text.empty()) {
        const auto v = parse_numbers(text, "Contours");
        if (!v) return v.error();
        if (v->size() != 3 || !((*v)[0] <= (*v)[1]) || !((*v)[2] > 0.0) || ((*v)[1] - (*v)[0]) / (*v)[2] > 100.0) {
            return make_error(ErrorCode::InvalidArgument, "Contours must be from, to, by with from <= to, by > 0 and no more than 100 steps");
        }
        contours = {(*v)[0], (*v)[1], (*v)[2]};
    }

    const int size = req.option_int("SurfaceResolution", 25);
    const std::size_t c1 = axes[0], c2 = axes[1];
    bool blank = false;
    const auto value = [&] {
        const double v = m.power.inverse(predict(m, level, cov).value);
        blank = blank || !std::isfinite(v);
        return v;
    };
    const auto grid = [&] {
        ResponseGrid g;
        for (int i = 0; i < size; ++i) {
            job.throw_if_cancelled();
            cov[c2] = range[c2].at(i / (size - 1.0));
            g.emplace_back();
            for (int j = 0; j < size; ++j) {
                cov[c1] = range[c1].at(j / (size - 1.0));
                g.back().push_back(value());
            }
        }
        return g;
    };
    const auto kept_cov = cov;
    const auto kept_level = level;

    if (surface || contour) {
        PlotSpec p;
        p.x_label = range[c1].name;
        p.y_label = range[c2].name;
        p.z_label = m.name;
        for (int i = 0; i < size; ++i) {
            p.row_labels.push_back(fmt_num(range[c2].at(i / (size - 1.0)), 4));
            p.col_labels.push_back(fmt_num(range[c1].at(i / (size - 1.0)), 4));
        }
        p.matrix = grid();
        if (blank) out.warnings.push_back("The surface is not shown: the data do not determine the model over the whole region.");
        if (surface && !blank) {
            p.key = "surface";
            p.title = "Estimated Response Surface";
            p.kind = PlotKind::Surface3D;
            out.plots.push_back(p);
        }
        if (contour && !blank) {
            p.key = "contour";
            p.title = "Contours of Estimated Response Surface";
            p.kind = PlotKind::Contour;
            out.plots.push_back(p);
        }
        cov = kept_cov;
    }
    blank = false;
    if (square) {
        std::array<double, 4> corner{};
        for (std::size_t i = 0; i < 4; ++i) {
            cov[c1] = i % 2 == 0 ? range[c1].low : range[c1].high;
            cov[c2] = i < 2 ? range[c2].low : range[c2].high;
            corner[i] = value();
        }
        out.plots.push_back(square_plot(m.name, {range[c1], range[c2]}, corner));
        cov = kept_cov;
    }
    if (cube || contours_3d || mesh_3d) {
        if (axes.size() < 3) {
            out.warnings.push_back("Cube, 3-D contour and 3-D mesh plots need at least three quantitative factors.");
        } else {
            const std::size_t c3 = axes[2];
            const std::array<ResponseAxis, 3> box = {range[c1], range[c2], range[c3]};
            const auto at = [&](double u, double v, double w) {
                job.throw_if_cancelled();
                cov[c1] = box[0].at(u);
                cov[c2] = box[1].at(v);
                cov[c3] = box[2].at(w);
                return value();
            };
            if (cube) {
                std::array<double, 8> corner{};
                for (std::size_t i = 0; i < 8; ++i) corner[i] = at(static_cast<double>(i % 2), static_cast<double>(i / 2 % 2), static_cast<double>(i / 4));
                out.plots.push_back(cube_plot(m.name, box, corner));
            }
            if (contours_3d) out.plots.push_back(contour_cube_plot(box, at, size, contours));
            if (mesh_3d) out.plots.push_back(mesh_cube_plot(box, at, std::min(size, 8)));
            cov = kept_cov;
        }
    }
    if (trellis) {
        std::vector<Axis> by;
        for (const auto& name : split_outside(req.option_str("TrellisFactors"), ",;")) {
            const auto a = find_axis(name, "TrellisFactors", in);
            if (!a) return a.error();
            const bool used = a->covariate >= 0 && (static_cast<std::size_t>(a->covariate) == c1 || static_cast<std::size_t>(a->covariate) == c2);
            if (used || (!by.empty() && by[0].name == a->name)) {
                return make_error(ErrorCode::InvalidArgument, "TrellisFactors: " + name + " is already used in the plot");
            }
            by.push_back(*a);
        }
        if (by.size() > 2) return make_error(ErrorCode::InvalidArgument, "TrellisFactors takes one or two factors");
        for (std::size_t f = 0; by.empty() && f < in.factors.size(); ++f) by.push_back(*find_axis(in.factors[f].name, "TrellisFactors", in));
        if (by.empty() && axes.size() > 2) by.push_back(*find_axis(in.cov_names[axes[2]], "TrellisFactors", in));
        if (by.empty()) {
            out.warnings.push_back("A trellis plot needs a factor besides the two on its axes.");
            return true;
        }
        // The settings of each segmenting factor: levels, or for a quantitative one its values or low to high by the step
        std::vector<std::vector<double>> settings;
        for (const auto& a : by) {
            std::vector<double> s;
            if (a.factor >= 0) {
                for (std::size_t lv = 0; lv < in.factors[static_cast<std::size_t>(a.factor)].levels.size(); ++lv) s.push_back(static_cast<double>(lv));
            } else {
                const auto c = static_cast<std::size_t>(a.covariate);
                if (step[c] > 0.0) {
                    for (int k = 0; k <= 100 && range[c].low + k * step[c] <= range[c].high + 1e-9 * step[c]; ++k) s.push_back(range[c].low + k * step[c]);
                } else {
                    for (double v : in.cov_cols[c]) {
                        if (v >= range[c].low && v <= range[c].high) s.push_back(v);
                    }
                    std::sort(s.begin(), s.end());
                    s.erase(std::unique(s.begin(), s.end()), s.end());
                }
            }
            settings.push_back(std::move(s));
        }
        const std::size_t first = settings[0].size(), second = by.size() > 1 ? settings[1].size() : 1;
        if (first > 100 || second > 100 || first * second > 100) {
            out.warnings.push_back("The trellis plot is not shown: it would have more than 100 panels. For a quantitative factor give low, high, by in Ranges.");
            return true;
        }
        if (first * second == 0) {
            out.warnings.push_back("The trellis plot is not shown: no value of the segmenting factor is in the range given.");
            return true;
        }
        const auto set = [&](std::size_t k, double s) {
            const auto& a = by[k];
            if (a.factor >= 0) {
                level[static_cast<std::size_t>(a.factor)] = static_cast<int>(s);
                return in.factors[static_cast<std::size_t>(a.factor)].levels[static_cast<std::size_t>(s)];
            }
            cov[static_cast<std::size_t>(a.covariate)] = s;
            return a.name + " = " + fmt_num(s, 4);
        };
        // One factor fills the rows in turn, unless they are to be a single row
        const bool one_row = req.option_bool("TrellisOneRow", false);
        const auto columns = by.size() > 1 || one_row ? first : static_cast<std::size_t>(std::ceil(std::sqrt(static_cast<double>(first))));
        std::vector<TrellisPanel> panels;
        for (std::size_t r = 0; r < second; ++r) {
            for (std::size_t c = 0; c < first; ++c) {
                TrellisPanel panel;
                panel.title = set(0, settings[0][c]);
                if (by.size() > 1) panel.title += ", " + set(1, settings[1][r]);
                panel.row = by.size() > 1 ? r : c / columns;
                panel.column = by.size() > 1 ? c : c % columns;
                panel.grid = grid();
                panels.push_back(std::move(panel));
            }
        }
        out.plots.push_back(trellis_plot(by.size() > 1 ? by[0].name + " and " + by[1].name : by[0].name, {range[c1], range[c2]}, panels, contours));
        cov = kept_cov;
        level = kept_level;
    }
    if (blank) out.warnings.push_back("Parts of the response plots are empty or marked n/a: the data do not determine the model there.");
    return true;
}

st::core::Result<bool> add_glm_plots(ProcedureOutput& out, const ProcedureRequest& req, const GlmData& data, const ResponseFit& m,
                                     const Diagnostics& g, double conf_pct, st::core::JobContext& job) {
    const auto& in = data.in;
    const std::string y_label = m.power.active ? m.name + " (transformed)" : m.name;

    if (req.output_enabled("scatterplot", false)) {
        const auto axis = find_axis(trimmed(req.option_str("PlotFactor")), "PlotFactor", in);
        if (!axis) return axis.error();
        PlotSpec p;
        p.key = "scatterplot";
        p.title = "Scatterplot for " + y_label;
        p.x_label = axis->name;
        p.y_label = y_label;
        auto s = points("Data", axis->values, m.y);
        s.labels = axis->labels;
        s.row_indices = data.rows;
        p.series.push_back(std::move(s));
        out.plots.push_back(std::move(p));
    }

    const auto kind = choice_option(req, "MeansIntervals", "LSD", interval_kinds());
    if (!kind) return kind.error();
    if (req.output_enabled("means_plot", false)) {
        const std::string wanted = trimmed(req.option_str("PlotFactor"));
        const auto axis = find_axis(wanted, "PlotFactor", in);
        if (!axis) return axis.error();
        if (axis->covariate >= 0) {
            // The fitted model against the covariate, everything else at its average
            const auto [lo, hi] = std::minmax_element(axis->values.begin(), axis->values.end());
            std::vector<double> x, y, lower, upper;
            auto cov = m.design.cov_means;
            const double tq = st::math::t_quantile(0.5 + conf_pct / 200.0, m.fit.df_error);
            for (int i = 0; i <= 60; ++i) {
                cov[static_cast<std::size_t>(axis->covariate)] = *lo + (*hi - *lo) * i / 60.0;
                const auto e = predict(m, std::vector<int>(m.design.factors.size(), -1), cov);
                if (std::isnan(e.value)) continue;
                x.push_back(cov[static_cast<std::size_t>(axis->covariate)]);
                y.push_back(e.value);
                lower.push_back(e.value - tq * e.se_mean);
                upper.push_back(e.value + tq * e.se_mean);
            }
            PlotSpec p;
            p.key = "means_plot";
            p.title = "Fitted Model for " + y_label;
            p.kind = PlotKind::Line;
            p.x_label = axis->name;
            p.y_label = y_label;
            p.series.push_back(line("Fitted", x, std::move(y), "#2563EB"));
            p.series.push_back(line("Lower limit", x, std::move(lower), "#DC2626", "dash"));
            p.series.push_back(line("Upper limit", x, std::move(upper), "#DC2626", "dash"));
            out.plots.push_back(std::move(p));
        } else if (const auto t = means_term(m.design, {axis->factor})) {
            const auto lm = level_means(m.design, m.fit, *t, job);
            const double mult = mean_multiplier(*kind, conf_pct, lm);
            std::vector<double> lo, hi;
            for (std::size_t i = 0; i < lm.mean.size(); ++i) {
                lo.push_back(lm.mean[i] - mult * lm.se[i]);
                hi.push_back(lm.mean[i] + mult * lm.se[i]);
            }
            auto labels = lm.labels;
            if (req.option_bool("GroupLabels", false) && lm.df > 0.0 && *kind != "Confidence") {
                const auto letters = homogeneous_groups(lm, *kind, conf_pct / 100.0);
                for (std::size_t i = 0; i < labels.size(); ++i) labels[i] += " [" + letters[i] + "]";
            }
            out.plots.push_back(make_means_interval_plot("means_plot", "Means and " + interval_title(*kind, conf_pct), lm.term, y_label, labels, lm.mean, lo, hi));
        } else if (!wanted.empty()) {
            return make_error(ErrorCode::InvalidArgument, "PlotFactor: the model has no effect of " + wanted + " alone, so it has no means to plot");
        }
    }

    if (req.output_enabled("interaction_plot", false)) {
        std::string wanted = trimmed(req.option_str("PlotInteraction"));
        std::vector<int> pair;
        if (!wanted.empty()) {
            const auto parsed = parse_effects(wanted, in.factors, in.cov_names);
            if (!parsed) return make_error(ErrorCode::InvalidArgument, "PlotInteraction: " + parsed.error().message);
            if (parsed->size() == 1 && parsed->front().nest.empty() && parsed->front().covariates.empty()) pair = parsed->front().factors;
            if (pair.size() != 2 || !means_term(m.design, pair, false)) {
                return make_error(ErrorCode::InvalidArgument, "PlotInteraction: '" + wanted + "' is not a two-factor interaction of the model");
            }
        } else {
            for (const auto& t : m.design.terms) {
                if (pair.empty() && t.factors.size() == 2 && t.nest.empty() && t.covariates.empty()) pair = t.factors;
            }
        }
        if (pair.empty()) {
            out.warnings.push_back("The interaction plot needs an interaction of two categorical factors in the model.");
        } else {
            const std::size_t t = *means_term(m.design, pair, false);
            const auto lm = level_means(m.design, m.fit, t, job);
            const double mult = mean_multiplier(*kind, conf_pct, lm);
            const auto& fx = in.factors[static_cast<std::size_t>(pair[0])];
            const auto& fz = in.factors[static_cast<std::size_t>(pair[1])];
            static constexpr std::array<const char*, 8> kColors = {"#2563EB", "#DC2626", "#16A34A", "#D97706", "#7C3AED", "#0891B2", "#DB2777", "#4B5563"};
            PlotSpec p;
            p.key = "interaction_plot";
            p.title = "Interactions and " + interval_title(*kind, conf_pct);
            p.kind = PlotKind::ErrorBar;
            p.x_label = fx.name;
            p.y_label = y_label;
            for (std::size_t z = 0; z < fz.levels.size(); ++z) {
                PlotSeries s = points(fz.name + " = " + fz.levels[z], {}, {}, kColors[z % kColors.size()]);
                s.kind = PlotKind::ErrorBar;
                s.show_line = true;
                for (std::size_t x = 0; x < fx.levels.size(); ++x) {
                    const bool swapped = m.design.terms[t].factors[0] != pair[0];
                    const std::string label = swapped ? fz.levels[z] + ", " + fx.levels[x] : fx.levels[x] + ", " + fz.levels[z];
                    const auto at = std::find(lm.labels.begin(), lm.labels.end(), label);
                    if (at == lm.labels.end()) continue;
                    const auto i = static_cast<std::size_t>(at - lm.labels.begin());
                    s.x.push_back(static_cast<double>(x + 1));
                    s.y.push_back(lm.mean[i]);
                    s.lower.push_back(lm.mean[i] - mult * lm.se[i]);
                    s.upper.push_back(lm.mean[i] + mult * lm.se[i]);
                    s.labels.push_back(fx.levels[x]);
                }
                p.series.push_back(std::move(s));
            }
            out.plots.push_back(std::move(p));
        }
    }

    if (req.output_enabled("observed_predicted", false)) {
        PlotSpec p;
        p.key = "observed_predicted";
        p.title = "Plot of " + y_label;
        p.x_label = "Predicted";
        p.y_label = "Observed";
        auto s = points("Data", g.fitted, m.y);
        s.row_indices = data.rows;
        p.series.push_back(std::move(s));
        double lo = kInf, hi = -kInf;
        for (double v : g.fitted) {  // NaN if the sums of squares overflow
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        if (lo <= hi) p.series.push_back(line("Observed = predicted", {lo, hi}, {lo, hi}, "#64748B"));
        out.plots.push_back(std::move(p));
    }

    const auto residual_kind = choice_option(req, "ResidualType", "residuals", {"residuals", "studentized"});
    if (!residual_kind) return residual_kind.error();
    const bool studentized = *residual_kind == "studentized";
    const auto& resid = studentized ? g.studentized : g.residual;
    const std::string r_label = studentized ? "Studentized Residual" : "Residual";
    if (req.output_enabled("resid_vs_factor", false)) {
        const std::string versus = trimmed(req.option_str("ResidualVersus", "row number"));
        Axis axis;
        axis.name = "Row Number";
        if (lower_case(versus) == "row number") {
            for (std::size_t r : data.rows) axis.values.push_back(static_cast<double>(r) + 1.0);
        } else {
            auto found = find_axis(versus, "ResidualVersus", in);
            if (!found) return found.error();
            axis = std::move(*found);
        }
        PlotSpec p;
        p.key = "resid_vs_factor";
        p.title = r_label + "s versus " + axis.name;
        p.x_label = axis.name;
        p.y_label = r_label;
        auto s = points(r_label + "s", axis.values, resid);
        s.labels = axis.labels;
        s.row_indices = data.rows;
        p.series.push_back(std::move(s));
        p.ref_lines.push_back({true, 0.0, "Zero", "#64748B", "dash"});
        out.plots.push_back(std::move(p));
    }
    std::vector<double> finite;
    for (double v : resid) {
        if (std::isfinite(v)) finite.push_back(v);
    }
    if (req.output_enabled("resid_probability", false) && finite.size() >= 3) {
        auto sorted = finite;
        std::sort(sorted.begin(), sorted.end());
        std::vector<double> z;
        for (std::size_t i = 0; i < sorted.size(); ++i) z.push_back(st::math::normal_quantile((static_cast<double>(i) + 0.5) / static_cast<double>(sorted.size())));
        PlotSpec p;
        p.key = "resid_probability";
        p.title = "Normal Probability Plot for " + y_label;
        p.kind = PlotKind::ProbabilityPlot;
        p.x_label = r_label;
        p.y_label = "Normal Quantile (Z)";
        p.series.push_back(points(r_label + "s", sorted, std::move(z)));
        // line through the quartiles
        const double q1 = st::math::percentile_sorted(sorted, 25.0), q3 = st::math::percentile_sorted(sorted, 75.0);
        if (q3 > q1) {
            const double z75 = st::math::normal_quantile(0.75);
            const auto on = [&](double x) { return (x - 0.5 * (q1 + q3)) / (0.5 * (q3 - q1)) * z75; };
            p.series.push_back(line("Quartile line", {sorted.front(), sorted.back()}, {on(sorted.front()), on(sorted.back())}, "#64748B"));
        }
        out.plots.push_back(std::move(p));
    }
    if (req.output_enabled("resid_autocorrelation", false) && finite.size() >= 4 && max_abs(finite) > 0.0) {
        const int lags = std::min(req.option_int("Lags", 24), static_cast<int>(finite.size()) - 2);
        const auto acf = st::math::autocorrelation(finite, lags);
        const double z = st::math::normal_quantile(0.5 + conf_pct / 200.0);
        std::vector<double> x, y, lo, hi;
        double sum = 0.0;
        for (std::size_t k = 1; k < acf.size(); ++k) {
            const double limit = z * std::sqrt((1.0 + 2.0 * sum) / static_cast<double>(finite.size()));  // Bartlett
            sum += acf[k] * acf[k];
            x.push_back(static_cast<double>(k));
            y.push_back(acf[k]);
            lo.push_back(-limit);
            hi.push_back(limit);
        }
        PlotSpec p;
        p.key = "resid_autocorrelation";
        p.title = "Residual Autocorrelations for " + y_label;
        p.kind = PlotKind::Bar;
        p.x_label = "Lag";
        p.y_label = "Autocorrelation";
        p.has_y_bounds = true;
        p.y_min = -1.0;
        p.y_max = 1.0;
        auto s = points("Autocorrelation", x, std::move(y));
        s.kind = PlotKind::Bar;
        p.series.push_back(std::move(s));
        p.series.push_back(line("Upper limit", x, std::move(hi), "#DC2626", "dash"));
        p.series.push_back(line("Lower limit", x, std::move(lo), "#DC2626", "dash"));
        out.plots.push_back(std::move(p));
    }

    return add_response_plots(out, req, data, m, job);
}

void save_glm_columns(ProcedureOutput& out, const GlmData& data, const ResponseFit& m, const Diagnostics& g, double conf_pct, std::size_t total_rows) {
    const auto save = [&](const char* key, const char* name, const std::vector<double>& v) {
        out.saveable_columns.push_back(make_saved(key, name, total_rows, data.rows, v));
    };
    const double tq = st::math::t_quantile(0.5 + conf_pct / 200.0, m.fit.df_error);
    std::vector<double> value, se_new, lo_new, hi_new, se_mean, lo_mean, hi_mean;
    for (std::size_t i = 0; i < g.fitted.size(); ++i) {
        const double root = m.design.root_weight(static_cast<Eigen::Index>(i));
        const double q = g.leverage[i] / (root * root);
        const double a = std::sqrt(m.fit.mse * (1.0 + q)), b = std::sqrt(m.fit.mse * q), f = g.fitted[i];
        value.push_back(m.power.inverse(f));
        se_new.push_back(a);
        lo_new.push_back(m.power.inverse(f - tq * a));
        hi_new.push_back(m.power.inverse(f + tq * a));
        se_mean.push_back(b);
        lo_mean.push_back(m.power.inverse(f - tq * b));
        hi_mean.push_back(m.power.inverse(f + tq * b));
    }
    save("fitted", "FIT", value);
    save("residuals", "RESID", g.residual);
    save("se_predictions", "SEPRED", se_new);
    save("lower_predictions", "LOWERPRED", lo_new);
    save("upper_predictions", "UPPERPRED", hi_new);
    save("se_means", "SEMEAN", se_mean);
    save("lower_means", "LOWERMEAN", lo_mean);
    save("upper_means", "UPPERMEAN", hi_mean);
    save("studentized", "SRESID", g.studentized);
    save("leverages", "LEVERAGE", g.leverage);
    save("dfits", "DFITS", g.dfits);
    save("mahalanobis", "MAHALANOBIS", g.mahalanobis);
    save("cooks", "COOKS", g.cooks);
    std::vector<double> beta(m.fit.fit.beta.data(), m.fit.fit.beta.data() + m.fit.fit.beta.size());
    for (int j : m.fit.fit.aliased) beta[static_cast<std::size_t>(j)] = kNaN;
    out.saveable_columns.push_back({"coefficients", st::model::Column::make_numeric("COEFFS", std::move(beta), "Coefficients in the order of the Model Coefficients table")});
}

}  // namespace

// ---- Shared analysis behind ANOVA and GLM ---------------------------------------

st::core::Result<ProcedureOutput> run_linear_model(const st::model::DataBook& databook,
                                                   const ProcedureRequest& req,
                                                   st::core::JobContext& job,
                                                   const LinearModelConfig& cfg) {
    if (job.is_cancelled()) return make_error(ErrorCode::Cancelled, "Cancelled");
    GlmData data;
    const std::string yname = req.input_str("Y", req.input_str("Data"));
    std::vector<const st::model::Column*> ycols;
    if (const auto* single = databook.resolve_column(yname)) {
        ycols.push_back(single);
    } else if (cfg.glm) {
        auto list = req.input_list("Y");
        if (list.empty()) list = req.input_list("Data");
        for (const auto& name : list) {
            const auto* c = databook.resolve_column(name);
            if (!c) return make_error(ErrorCode::InvalidArgument, "Dependent variable not found: " + name);
            if (std::find(ycols.begin(), ycols.end(), c) != ycols.end()) return make_error(ErrorCode::InvalidArgument, "Dependent variable entered twice: " + name);
            ycols.push_back(c);
        }
    }
    auto fnames = req.input_list("Factors");
    if (fnames.empty()) fnames = req.input_list("Groups");
    const auto cnames = req.input_list("Covariates");
    if (ycols.empty() || (fnames.empty() && cnames.empty())) {
        return make_error(ErrorCode::InvalidArgument,
                          cfg.id + " requires Y and at least one factor" + (cfg.glm ? " or covariate" : ""));
    }

    std::vector<const st::model::Column*> fcols, ccols;
    std::size_t x_rows = std::numeric_limits<std::size_t>::max();
    for (const auto& fn : fnames) {
        const auto* fc = databook.resolve_column(fn);
        if (!fc) return make_error(ErrorCode::InvalidArgument, "Factor column not found: " + fn);
        fcols.push_back(fc);
        x_rows = std::min(x_rows, fc->size());
    }
    for (const auto& cn : cnames) {
        const auto* cc = databook.resolve_column(cn);
        if (!cc) return make_error(ErrorCode::InvalidArgument, "Covariate column not found: " + cn);
        ccols.push_back(cc);
        data.in.cov_names.push_back(cc->name);
        x_rows = std::min(x_rows, cc->size());
    }
    const st::model::Column* wcol = nullptr;
    if (const std::string wname = cfg.glm ? req.input_str("Weights") : std::string{}; !wname.empty()) {
        wcol = databook.resolve_column(wname);
        if (!wcol) return make_error(ErrorCode::InvalidArgument, "Weight column not found: " + wname);
    }

    const std::size_t ny = ycols.size();
    for (const auto* c : ycols) data.y_names.push_back(c->name);
    data.y.resize(ny);
    data.in.cov_cols.resize(ccols.size());
    std::size_t other_missing = 0;
    for (std::size_t i = 0; i < x_rows; ++i) {
        const bool excluded = req.is_row_excluded(i);
        if (excluded && !cfg.glm) continue;
        bool ok = true;
        for (const auto* fc : fcols) ok = ok && !fc->is_missing(i);
        for (const auto* cc : ccols) ok = ok && st::core::is_finite_data(cc->as_double(i));
        if (!ok) continue;
        std::vector<double> y;
        std::size_t present = 0;
        for (const auto* c : ycols) {
            const double v = i < c->size() ? c->as_double(i) : kNaN;
            y.push_back(st::core::is_finite_data(v) ? v : kNaN);
            present += std::isnan(y.back()) ? 0U : 1U;
        }
        bool fitted = !excluded && present == ny;
        if (!excluded && present > 0 && present < ny) ++other_missing;
        if (wcol != nullptr && fitted) {
            const double w = i < wcol->size() ? wcol->as_double(i) : kNaN;
            if (w < 0.0) return make_error(ErrorCode::InvalidArgument, "Weights must not be negative (row " + std::to_string(i + 1) + ")");
            fitted = st::core::is_finite_data(w) && w > 0.0;
            if (fitted) data.in.weights.push_back(w);
        }
        std::vector<double> cov;
        for (const auto* cc : ccols) cov.push_back(cc->as_double(i));
        if (!fitted) {
            if (cfg.glm) data.extra.push_back({i, excluded, {}, std::move(cov), std::move(y)});
            continue;
        }
        for (std::size_t r = 0; r < ny; ++r) data.y[r].push_back(y[r]);
        data.rows.push_back(i);
        for (std::size_t c = 0; c < ccols.size(); ++c) data.in.cov_cols[c].push_back(cov[c]);
    }
    const std::size_t n = data.rows.size();
    if (n < 3) {
        return make_error(ErrorCode::InsufficientData,
                          "Only " + std::to_string(n) + " complete rows; at least 3 are needed");
    }

    auto fres = extract_factors(databook, fnames, data.rows);
    if (!fres) return fres.error();
    const std::string effects = cfg.glm ? trimmed(req.option_str("Effects")) : std::string{};
    ProcedureOutput out;
    if (other_missing > 0) {
        out.warnings.push_back(std::to_string(other_missing) + " rows have some of the dependent variables missing and were left out of every model.");
    }
    auto& factors = data.in.factors;
    std::vector<const st::model::Column*> kept_cols;
    for (std::size_t f = 0; f < fres->size(); ++f) {
        auto& fi = (*fres)[f];
        if (fi.levels.size() < 2 && effects.empty()) {
            out.warnings.push_back("Factor '" + fi.name + "' has only one level in the rows used and was left out.");
        } else {
            kept_cols.push_back(fcols[f]);
            factors.push_back(std::move(fi));
        }
    }
    if (factors.empty() && ccols.empty()) {
        return make_error(ErrorCode::InsufficientData, "Every factor has only one level in the rows used");
    }
    if (cfg.glm) {
        if (const auto ok = apply_level_order(req.option_str("LevelOrder"), factors); !ok) return ok.error();
        std::vector<std::map<std::string, int>> index(factors.size());
        for (std::size_t f = 0; f < factors.size(); ++f) {
            for (std::size_t lv = 0; lv < factors[f].levels.size(); ++lv) index[f][factors[f].levels[lv]] = static_cast<int>(lv);
        }
        for (auto& x : data.extra) {
            for (std::size_t f = 0; f < factors.size(); ++f) {
                const auto it = index[f].find(format_factor_value(*kept_cols[f], x.row));
                x.level.push_back(it == index[f].end() ? -1 : it->second);
            }
        }
        data.in.constant = req.option_bool("Constant", true);
    }

    const double conf_pct = get_confidence_pct(req);
    double main_cols = 1.0 + static_cast<double>(ccols.size());
    for (const auto& fi : factors) main_cols += static_cast<double>(fi.levels.size()) - 1.0;
    if (cfg.glm) {
        for (const auto& name : req.input_list("RandomFactors")) {
            const auto* col = databook.resolve_column(name);
            const auto it = std::find_if(factors.begin(), factors.end(), [&](const auto& f) { return col && f.name == col->name; });
            const bool dropped_factor = std::any_of(fcols.begin(), fcols.end(), [&](const auto* f) { return f == col; });
            if (it != factors.end()) data.random.insert(static_cast<int>(it - factors.begin()));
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
        terms = standard_terms(factors, data.in.cov_names, interactions);
    } else {
        interactions = false;
        auto parsed = parse_effects(effects, factors, data.in.cov_names);
        if (!parsed) return parsed.error();
        terms = std::move(*parsed);
    }
    double columns = lay_out_terms(terms, factors, n, data.in.constant);
    if (!effects.empty()) {
        if (columns > std::max(4.0 * static_cast<double>(n), 2000.0)) return make_error(ErrorCode::InsufficientData, no_error_df);
        for (const auto& t : terms) {
            if (t.col_indices.empty()) out.warnings.push_back("Effect '" + t.label + "' has only one level in the rows used and was left out.");
        }
        terms.erase(std::remove_if(terms.begin(), terms.end(), [](const auto& t) { return t.col_indices.empty(); }), terms.end());
        if (terms.empty()) return make_error(ErrorCode::InsufficientData, "Every effect has only one level in the rows used");
    }
    bool has_random = false;
    for (auto& t : terms) {
        const auto used = t.all_factors();
        t.random = std::any_of(used.begin(), used.end(), [&](int f) { return data.random.count(f) > 0; });
        has_random = has_random || t.random;
    }

    // Settings of the GLM options dialog
    bool type1 = false, optimize = false, manova = false, chosen_errors = false;
    double power = 1.0, shift = 0.0;
    std::string interval = "two-sided", selection = "none";
    std::string error_text;
    std::size_t display = 0;
    if (cfg.glm) {
        const auto ss = choice_option(req, "SumsOfSquares", "Type III", {"Type III", "Type I"});
        if (!ss) return ss.error();
        type1 = *ss == "Type I";
        const auto iv = choice_option(req, "IntervalType", "two-sided", {"two-sided", "lower", "upper"});
        if (!iv) return iv.error();
        interval = *iv;
        const auto sel = choice_option(req, "Stepwise", "none", {"none", "forward", "backward"});
        if (!sel) return sel.error();
        selection = *sel;
        power = req.option_double("BoxCoxPower", 1.0);
        shift = req.option_double("BoxCoxShift", 0.0);
        optimize = req.option_bool("BoxCoxOptimize", false);
        manova = req.option_bool("IncludeMANOVA", false);
        error_text = trimmed(req.option_str("ErrorTerms"));
        const auto choices = read_error_choices(error_text, terms, data.in);
        if (!choices) return choices.error();
        chosen_errors = std::any_of(choices->begin(), choices->end(), [](const auto& c) { return c.term != ErrorChoice::Automatic; });
        if (const std::string name = trimmed(req.option_str("Display")); !name.empty()) {
            while (display < ny && !st::model::Datasheet::name_eq(data.y_names[display], name)) ++display;
            if (display == ny) return make_error(ErrorCode::InvalidArgument, "Display: " + name + " is not one of the dependent variables");
        }
        if (manova && ny < 2) return make_error(ErrorCode::InvalidArgument, "MANOVA needs at least 2 dependent variables");
        if (selection != "none") {
            const char* conflict = manova ? "with a MANOVA" : (optimize || power != 1.0) ? "with a Box-Cox transformation"
                                   : has_random ? "for a model with random factors" : chosen_errors ? "with chosen error terms" : nullptr;
            if (conflict) return make_error(ErrorCode::InvalidArgument, std::string("Stepwise selection is not available ") + conflict);
        }
    }

    // Fit every response. Interactions are dropped once for all of them when nothing is left for the residual.
    auto design = build_linear_design(data.y[0], data.in, terms, static_cast<int>(columns));
    const auto drop_interactions = [&] {
        out.warnings.push_back(dropped);
        interactions = false;
        terms.erase(std::remove_if(terms.begin(), terms.end(), [](const auto& t) { return t.factors.size() > 1; }), terms.end());
        columns = lay_out_terms(terms, factors, n, data.in.constant);
        design = build_linear_design(data.y[0], data.in, terms, static_cast<int>(columns));
    };
    if (optimize || selection == "backward") {  // both start from the residual of the full model
        const auto saturated = [&] { return fit_linear(design.X, design.y, false, job).rank >= static_cast<int>(n); };
        if (saturated()) {
            if (interactions) drop_interactions();
            if (saturated()) return make_error(ErrorCode::InsufficientData, no_error_df);
        }
    }
    std::vector<ResponseFit> fits;
    for (std::size_t r = 0; r < ny; ++r) {
        job.throw_if_cancelled();
        ResponseFit m;
        m.name = data.y_names[r];
        if (ny > 1) m.suffix = " [" + m.name + "]";
        m.y = data.y[r];
        const auto set_response = [&] {
            m.design = design;
            m.design.y = Eigen::Map<const Eigen::VectorXd>(m.y.data(), static_cast<Eigen::Index>(n));
            if (design.sqrt_w.size() > 0) m.design.y = m.design.y.cwiseProduct(design.sqrt_w).eval();
        };
        set_response();
        if (optimize || power != 1.0) {
            const auto b = fit_box_cox(data.y[r], m.name, m.design, power, shift, optimize, job);
            if (!b) return b.error();
            m.power = *b;
            for (double& v : m.y) v = m.power.apply(v);
            set_response();
        }
        if (selection != "none") {
            StepwiseOptions o;
            o.forward = selection == "forward";
            o.p_enter = req.option_double("PToEnter", 0.05);
            o.p_remove = req.option_double("PToRemove", 0.05);
            o.max_steps = req.option_int("MaxSteps", 100);
            o.retain_lower = req.option_bool("RetainLowerOrder", false);
            auto s = select_terms(m.design, o, job);
            if (!s.warning.empty()) out.warnings.push_back(s.warning);
            out.scalars["stepwise_steps" + m.suffix] = s.count;
            if (req.option_bool("DisplaySteps", true) && req.output_enabled("stepwise")) {
                s.steps.title += m.suffix;
                out.tables.push_back(std::move(s.steps));
            }
            std::vector<TermSpec> chosen;
            for (std::size_t t : s.kept) chosen.push_back(terms[t]);
            if (chosen.empty() && !data.in.constant) {
                return make_error(ErrorCode::InsufficientData, "Stepwise selection left no effect in the model, and it has no constant");
            }
            if (chosen.empty()) out.warnings.push_back("Stepwise selection left no effect in the model" + m.suffix + "; it has only a constant.");
            const double width = lay_out_terms(chosen, factors, n, data.in.constant);
            m.design = build_linear_design(m.y, data.in, std::move(chosen), static_cast<int>(width));
        }
        m.fit = compute_anova_table(m.design, job, type1);
        if (m.fit.df_error == 0 && interactions && selection == "none") {
            drop_interactions();
            --r;  // again with the smaller model; every response has the same rows, so this happens for the first one
            continue;
        }
        if (job.is_cancelled()) return make_error(ErrorCode::Cancelled, "Cancelled");
        if (m.fit.df_error == 0) return make_error(ErrorCode::InsufficientData, no_error_df);
        m.has_random = std::any_of(m.design.terms.begin(), m.design.terms.end(), [](const auto& t) { return t.random; });
        std::vector<ErrorChoice> choices;
        if (chosen_errors) {
            auto c = read_error_choices(error_text, m.design.terms, data.in);  // again: terms may have been dropped
            if (!c) return c.error();
            choices = std::move(*c);
        }
        m.chosen_errors = chosen_errors;
        if (m.has_random || chosen_errors) m.errors = choose_error_terms(m.design, m.fit, choices, job);
        fits.push_back(std::move(m));
    }

    out.procedure_id = cfg.id;
    std::string y_names;
    for (const auto& name : data.y_names) y_names += (y_names.empty() ? "" : ", ") + name;
    out.title = cfg.title + ": " + y_names;
    for (const auto& m : fits) {
        add_box_cox_table(out, req, m);
        add_anova_tables(out, req, m);
    }
    if (manova) {
        if (const auto ok = add_manova(out, req, fits, job); !ok) return ok.error();
    }

    const ResponseFit& m = fits[display];
    const auto& fit = m.fit;
    const std::string y_label = m.power.active ? m.name + " (transformed)" : m.name;
    if (cfg.glm) add_coefficients(out, req, m, conf_pct, interval);

    if (req.output_enabled("ls_means") && !m.design.factors.empty()) {
        out.tables.push_back(compute_ls_means_table(m.design, fit, conf_pct, m.has_random || !effects.empty(), job));
        auto& table = out.tables.back();
        table.title += m.suffix;
        if (cfg.glm) {
            table.headers.push_back("Count");
            const auto counts = ls_means_counts(m.design, m.has_random || !effects.empty());
            for (std::size_t i = 0; i < table.rows.size(); ++i) table.rows[i].push_back(cell_int(static_cast<std::int64_t>(counts.at(i))));
            if (m.design.constant) {  // every effect averaged out, covariates at their means
                const auto grand = predict(m, std::vector<int>(m.design.factors.size(), -1), m.design.cov_means);
                const double t_crit = st::math::t_quantile(0.5 + conf_pct / 200.0, fit.df_error);
                table.rows.push_back({cell_str("GRAND MEAN"), cell_str(""), cell_num(grand.value), cell_num(grand.se_mean), cell_num(grand.value - t_crit * grand.se_mean),
                                      cell_num(grand.value + t_crit * grand.se_mean), cell_int(static_cast<std::int64_t>(n))});
            }
        }
    }

    if (!cfg.glm && req.output_enabled("means_plot") && !m.design.factors.empty()) {
        const double t_crit = st::math::t_quantile(0.5 + conf_pct / 200.0, fit.df_error);
        const auto& f0 = m.design.factors[0];
        std::vector<std::string> labels;
        std::vector<double> mean, lo, hi;
        for (std::size_t lv = 0; lv < f0.levels.size(); ++lv) {
            std::vector<int> level(m.design.factors.size(), 0);
            level[0] = static_cast<int>(lv);
            const auto est = ls_mean(m.design, fit, m.design.cov_means.size(), level);  // covariates come first
            if (std::isnan(est.mean)) continue;
            labels.push_back(f0.levels[lv]);
            mean.push_back(est.mean);
            lo.push_back(est.mean - t_crit * est.se);
            hi.push_back(est.mean + t_crit * est.se);
        }
        out.plots.push_back(make_means_interval_plot(
            "means_plot", "Means Plot: " + f0.name, f0.name, m.name, labels, mean, lo, hi, m.design.y.mean()));
    }

    Diagnostics g;
    if (cfg.glm) {
        g = glm_diagnostics(m.design, fit, job);
        for (std::size_t r = 0; r < ny; ++r) {
            const auto other = r == display ? g : glm_diagnostics(fits[r].design, fits[r].fit, job);
            add_statistics(out, req, data, fits[r], r, other);
        }
        if (const auto ok = add_reports(out, req, data, m, display, g, conf_pct); !ok) return ok.error();
        add_influence(out, req, data, m, g);
        if (req.output_enabled("multiple_range", false)) {
            const std::string wanted = trimmed(req.option_str("RangeFactor"));
            std::size_t term = m.design.terms.size();
            for (std::size_t t = 0; wanted.empty() && t < m.design.terms.size() && term == m.design.terms.size(); ++t) {
                if (m.design.terms[t].has_factors() && m.design.terms[t].covariates.empty()) term = t;
            }
            if (!wanted.empty()) {
                const auto t = find_term(wanted, "RangeFactor", m.design.terms, data.in);
                if (!t) return t.error();
                if (!m.design.terms[*t].has_factors() || !m.design.terms[*t].covariates.empty()) {
                    return make_error(ErrorCode::InvalidArgument, "RangeFactor: " + wanted + " is not an effect of categorical factors");
                }
                term = *t;
            }
            if (term < m.design.terms.size()) {
                const auto means = level_means(m.design, fit, term, job);
                if (const auto ok = add_multiple_range(out, req, means, conf_pct, m.suffix, job); !ok) {
                    if (ok.error().code != ErrorCode::InsufficientData) return ok.error();
                    out.warnings.push_back(ok.error().message);  // nothing to compare in these data; the rest still holds
                }
            } else {
                out.warnings.push_back("Multiple range tests need a categorical factor in the model.");
            }
        }
        if (const auto ok = add_glm_plots(out, req, data, m, g, conf_pct, job); !ok) return ok.error();
    } else {
        g.fitted.assign(fit.fit.fitted.data(), fit.fit.fitted.data() + fit.fit.fitted.size());
        g.residual.assign(fit.fit.residuals.data(), fit.fit.residuals.data() + fit.fit.residuals.size());
    }
    if (req.output_enabled("resid_vs_fitted")) {
        PlotSpec rp;
        rp.key = "resid_vs_fitted";
        rp.title = "Residuals vs Fitted" + m.suffix;
        rp.kind = PlotKind::Scatter;
        rp.x_label = "Fitted";
        rp.y_label = "Residual";
        const bool studentized = cfg.glm && lower_case(req.option_str("ResidualType")) == "studentized";
        if (studentized) rp.y_label = "Studentized Residual";
        PlotSeries pts = points("Residuals", g.fitted, studentized ? g.studentized : g.residual);
        pts.row_indices = data.rows;
        rp.series.push_back(std::move(pts));
        rp.ref_lines.push_back({true, 0.0, "Zero", "#64748B", "dash"});
        out.plots.push_back(std::move(rp));
    }

    std::size_t sheet = databook.active_sheet_index();
    std::size_t total_rows = 0;
    if (databook.resolve_column(ny > 1 ? data.y_names[0] : yname, &sheet) != nullptr) total_rows = databook.sheet(sheet).row_count();
    if (cfg.glm) {
        save_glm_columns(out, data, m, g, conf_pct, total_rows);
    } else {
        out.saveable_columns.push_back(make_saved("fitted", "FIT", total_rows, data.rows, g.fitted));
        out.saveable_columns.push_back(make_saved("residuals", "RESID", total_rows, data.rows, g.residual));
    }

    out.scalars["n"] = static_cast<double>(n);
    std::string summary;
    for (const auto& f : fits) {
        const std::string suffix = &f == &m ? "" : f.suffix;
        out.scalars["sse" + suffix] = f.fit.sse;
        out.scalars["mse" + suffix] = f.fit.mse;
        out.scalars["sst" + suffix] = f.fit.sst;
        out.scalars["df_error" + suffix] = f.fit.df_error;
        out.scalars["r_squared" + suffix] = f.fit.r_squared;
        out.scalars["adj_r_squared" + suffix] = f.fit.adj_r_squared;
        out.scalars["f_stat" + suffix] = f.fit.overall.f;
        out.scalars["p_value" + suffix] = f.fit.overall.p;
        summary += (summary.empty() ? "" : " ") + cfg.title + " (" + f.name + ", N=" + std::to_string(n) + "): R^2 = " +
                   fmt_num(f.fit.r_squared * 100.0, 4) + "%, MSE = " + fmt_num(f.fit.mse, 5) + ", F = " +
                   fmt_num(f.fit.overall.f, 4) + " (p = " + fmt_pval(f.fit.overall.p) + ").";
    }
    out.analysis_summary = summary;
    return out;
}

// -----------------------------------------------------------------------------
// 9. GLM — General Linear Models
// -----------------------------------------------------------------------------
namespace {

class GlmProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "GLM",
            "General Linear Models",
            "Compare/Analysis of Variance/General Linear Models",
            "Compare",
            "Fits a general linear model combining continuous covariates and categorical factors "
            "by rank-revealing least squares, with nested and random factors, random slopes, chosen error terms, MANOVA, stepwise selection and "
            "Box-Cox transformation, producing Type III & Type I ANOVA, parameter estimates, adjusted means, comparisons, predictions and residuals.",
            "General Linear Models.md",
            {"glm", "ancova", "covariate", "factor", "ols", "type iii", "nested", "random", "mixed", "expected mean squares", "manova", "stepwise", "box-cox"},
            {"GENERAL_LINEAR_MODEL", "ANCOVA"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variables", InputKind::NumericColumnList, true, "One or more numeric response columns; each gets its own model"},
            {"Factors", "Categorical Factors", InputKind::AnyColumnList, false, "Comma-separated factor column names"},
            {"Covariates", "Quantitative Factors", InputKind::NumericColumnList, false, "Comma-separated continuous covariate column names"},
            {"RandomFactors", "Random Factors", InputKind::AnyColumnList, false,
             "Factors whose levels are a random sample of a population; must also be listed under Factors"},
            {"Weights", "Weights", InputKind::NumericColumn, false, "Optional weights for the squared residuals, inversely proportional to the variances"}
        };
    }

    std::vector<OptionSpec> options() const override {
        const auto text = [](const char* key, const char* label, const char* help) {
            return OptionSpec{key, label, OptionKind::String, "", 0.0, 0.0, false, {}, help};
        };
        const auto flag = [](const char* key, const char* label, bool value, const char* help) {
            return OptionSpec{key, label, OptionKind::Bool, value, 0.0, 0.0, false, {}, help};
        };
        const auto choice = [](const char* key, const char* label, const char* value, std::vector<std::string> choices, const char* help) {
            return OptionSpec{key, label, OptionKind::Enum, value, 0.0, 0.0, false, std::move(choices), help};
        };
        return {
            {"MaxOrder", "Factor Interaction Order", OptionKind::Int, 1, 1, 2, true, {},
             "1 = main effects, 2 = include 2-way factor interactions; not used when Effects is filled in"},
            text("Effects", "Effects",
                 "Optional list of effects, for example Drug, Subject(Drug), Time, Drug*Time. B(A) is B nested in A. The letters "
                 "A, B, C, ... stand for the factors, then the covariates"),
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {},
             "Confidence level for coefficients, means, comparisons and predictions"},
            choice("SumsOfSquares", "Sums of Squares", "Type III", {"Type III", "Type I"}, "Type III tests each effect as if entered last, Type I in the order entered"),
            flag("Constant", "Constant in Model", true, "Off: fit through the origin"),
            text("Display", "Display", "Dependent variable shown in panes that show only one; empty = the first"),
            flag("IncludeMANOVA", "Include MANOVA", false, "Multivariate tests of every effect; needs at least 2 dependent variables"),
            text("ErrorTerms", "Error Terms",
                 "Denominators of the F-tests, for example Drug = Subject(Drug); Time = Residual; Drug*Time = None. Effects not listed are Automatic"),
            {"BoxCoxPower", "Box-Cox Power (Lambda1)", OptionKind::Double, 1.0, -5.0, 5.0, true, {}, "Power for the dependent variables; 1 = no transformation, 0 = logarithm"},
            {"BoxCoxShift", "Box-Cox Shift (Lambda2)", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Added to the data before the power is applied"},
            flag("BoxCoxOptimize", "Optimize Box-Cox Power", false, "Estimate the power that minimizes the mean squared error, instead of using the value above"),
            choice("Stepwise", "Stepwise Selection", "none", {"none", "forward", "backward"}, "Selects a subset of the effects"),
            {"PToEnter", "P-to-Enter", OptionKind::Double, 0.05, 0.0, 1.0, true, {}, "An effect enters if its P-value is no more than this"},
            {"PToRemove", "P-to-Remove", OptionKind::Double, 0.05, 0.0, 1.0, true, {}, "An effect is removed if its P-value is more than this"},
            {"MaxSteps", "Max. Steps", OptionKind::Int, 100, 1, 10000, true, {}, "Largest number of effects entered or removed"},
            flag("DisplaySteps", "Display All Steps", true, "Show every step of the selection"),
            flag("RetainLowerOrder", "Retain Lower Order Effects", false, "Keep A and B in the model while it has A*B"),
            text("LevelOrder", "Order of Factor Levels", "For example Drug = CONTROL, AX23; Time = T4, T3. Levels not listed follow in their usual order"),
            choice("IntervalType", "Type of Coefficient Interval", "two-sided", {"two-sided", "lower", "upper"}, "Two-sided limits or a one-sided bound for the coefficients"),
            text("RangeFactor", "Multiple Range: Effect", "Effect whose means are compared; empty = the first categorical one"),
            choice("RangeType", "Multiple Range: Type", "all pairs", {"all pairs", "versus control", "user-specified"}, "Contrasts to test"),
            choice("RangeMethod", "Multiple Range: Method", "LSD", glm_range_methods(), "Multiple comparison procedure"),
            {"ControlLevel", "Multiple Range: Control Level", OptionKind::Int, 1, 1, 100000, true, {}, "Number of the control level, for versus control"},
            text("Contrasts", "Multiple Range: Contrasts", "Coefficients for the levels in order, for example 0.5 0.5 -1; 1 -1 0. Each contrast must sum to 0"),
            text("PlotFactor", "Plots: Factor", "Factor on the axis of the scatterplot and means plot; empty = the first"),
            choice("MeansIntervals", "Plots: Intervals", "LSD", interval_kinds(), "Intervals in the means and interaction plots"),
            flag("GroupLabels", "Plots: Group Labels", false, "Label the means in the means plot with their homogeneous groups"),
            text("PlotInteraction", "Plots: Interaction", "Interaction to plot, for example Time*Drug; the first factor is on the axis"),
            choice("ReportRows", "Reports: Rows", "missing Y", {"missing Y", "all"}, "Predict the rows without Y, or list every row"),
            choice("ResidualType", "Residual Plots: Residuals", "residuals", {"residuals", "studentized"}, "Residuals to plot"),
            {"ResidualVersus", "Residual Plots: Versus", OptionKind::String, "row number", 0.0, 0.0, false, {}, "row number, or a factor"},
            {"Lags", "Residual Plots: Number of Lags", OptionKind::Int, 24, 1, 1000, true, {}, "Largest lag of the autocorrelations"},
            text("SurfaceFactors", "Response Plots: Factors", "Two quantitative factors, or three for the cube, 3-D contour and 3-D mesh plots; empty = the first ones"),
            text("Ranges", "Response Plots: Ranges", "Low and high of quantitative factors, for example Length = 140, 220; Width = 60, 78. Not listed = range of the data. "
                 "A third number is the step of a factor that segments the trellis plot"),
            text("Contours", "Response Plots: Contours", "From, to, by for the trellis and 3-D contour plots, for example 10, 45, 5; empty = automatic"),
            text("TrellisFactors", "Trellis Plot: Segmented By", "One factor, or two for columns and rows; empty = the first categorical factor"),
            flag("TrellisOneRow", "Trellis Plot: Use Only One Row", false, "With one segmenting factor, put all panels in one row"),
            text("Hold", "Response Plots: Hold", "Values of the other factors, for example Speed = 5; Type = A. Not listed = average"),
            {"SurfaceResolution", "Response Plots: Resolution", OptionKind::Int, 25, 5, 200, true, {}, "Grid points per axis"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"stepwise", "Stepwise Selection", OutputKind::Table, true, {}},
            {"box_cox", "Box-Cox Transformation", OutputKind::Table, true, {}},
            {"anova", "ANOVA Table", OutputKind::Table, true, {}},
            {"ems", "Expected Mean Squares (random factors)", OutputKind::Table, true, {}},
            {"f_denominators", "F-Test Denominators (random factors or chosen error terms)", OutputKind::Table, true, {}},
            {"variance_components", "Variance Components (random factors)", OutputKind::Table, true, {}},
            {"manova", "MANOVA", OutputKind::Table, true, {}},
            {"manova_matrices", "MANOVA Matrices H and E", OutputKind::Table, true, {}},
            {"coefficients", "Model Coefficients", OutputKind::Table, true, {}},
            {"correlations", "Correlations of the Coefficients", OutputKind::Table, false, {}},
            {"statistics", "Model Statistics and Residual Analysis", OutputKind::Table, true, {}},
            {"ls_means", "Adjusted (Least Squares) Means", OutputKind::Table, true, {}},
            {"multiple_range", "Multiple Range Tests", OutputKind::Table, false, {}},
            {"reports", "Reports (Predictions)", OutputKind::Table, true, {}},
            {"unusual_residuals", "Unusual Residuals", OutputKind::Table, false, {}},
            {"influential_points", "Influential Points", OutputKind::Table, false, {}},
            {"resid_vs_fitted", "Residuals vs Fitted", OutputKind::Plot, true, {}},
            {"resid_vs_factor", "Residuals vs Row or Factor", OutputKind::Plot, false, {}},
            {"resid_probability", "Residual Normal Probability Plot", OutputKind::Plot, false, {}},
            {"resid_autocorrelation", "Residual Autocorrelations", OutputKind::Plot, false, {}},
            {"observed_predicted", "Observed versus Predicted", OutputKind::Plot, false, {}},
            {"scatterplot", "Scatterplot", OutputKind::Plot, false, {}},
            {"means_plot", "Means Plot", OutputKind::Plot, false, {}},
            {"interaction_plot", "Interaction Plot", OutputKind::Plot, false, {}},
            {"surface", "Response Surface", OutputKind::Plot, false, {}},
            {"contour", "Response Contours", OutputKind::Plot, false, {}},
            {"square", "Square Plot", OutputKind::Plot, false, {}},
            {"cube", "Cube Plot", OutputKind::Plot, false, {}},
            {"contours_3d", "3-D Contour Plot", OutputKind::Plot, false, {}},
            {"mesh_3d", "3-D Mesh Plot", OutputKind::Plot, false, {}},
            {"trellis", "Trellis Plot", OutputKind::Plot, false, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"fitted", "Predicted Values", "FIT", "Predicted response"},
            {"residuals", "Residuals", "RESID", "Observed minus fitted"},
            {"se_predictions", "Standard Errors of Predictions", "SEPRED", "For a new observation"},
            {"lower_predictions", "Lower Limits for Predictions", "LOWERPRED", "For a new observation"},
            {"upper_predictions", "Upper Limits for Predictions", "UPPERPRED", "For a new observation"},
            {"se_means", "Standard Errors of Means", "SEMEAN", "For the mean response"},
            {"lower_means", "Lower Limits for Forecast Means", "LOWERMEAN", "For the mean response"},
            {"upper_means", "Upper Limits for Forecast Means", "UPPERMEAN", "For the mean response"},
            {"studentized", "Studentized Residuals", "SRESID", "Externally studentized"},
            {"leverages", "Leverages", "LEVERAGE", "Leverage of each observation"},
            {"dfits", "DFITS Statistics", "DFITS", "Change of the fit when the observation is left out"},
            {"mahalanobis", "Mahalanobis Distances", "MAHALANOBIS", "Distance from the centre of the factor settings"},
            {"cooks", "Cook's Distances", "COOKS", "Influence on the coefficients"},
            {"coefficients", "Coefficients", "COEFFS", "Estimated coefficients in table order"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        return run_linear_model(databook, req, job, {"GLM", "General Linear Model", 1, true});
    }
};

}  // namespace

void register_compare_glm(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<GlmProcedure>());
}

}  // namespace st::proc::cmp_detail
