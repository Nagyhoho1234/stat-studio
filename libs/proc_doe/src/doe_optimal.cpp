#include "doe_designs.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

// Exchange algorithms for computer-generated designs. All criteria are evaluated through
// rank-two updates of (X'X)^-1, so one candidate costs O(p^2) or less instead of a new
// factorization:  replacing row z by row x changes M = X'X to M + F C F' with F = [x z],
// C = diag(1, -1), and  (M + F C F')^-1 = D - D F (C + F' D F)^-1 F' D,  D = M^-1.

namespace st::proc::doe {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

enum class Criterion { D, A, I, G, Alias };

Criterion criterion_from(const std::string& s) {
    const std::string c = lower_copy(s);
    if (c == "d") return Criterion::D;
    if (c == "a") return Criterion::A;
    if (c == "i") return Criterion::I;
    if (c == "g") return Criterion::G;
    if (c == "alias") return Criterion::Alias;
    fail("Unknown optimality criterion '" + s + "'.");
}

// Current design and everything needed to score a one-row exchange. Larger scores are better.
class ExchangeState {
public:
    ExchangeState(Criterion crit, double alias_weight, Eigen::MatrixXd moments, Eigen::MatrixXd region)
        : crit_(crit), weight_(alias_weight), W_(std::move(moments)), region_(std::move(region)) {}

    // False when the design is singular.
    bool reset(Eigen::MatrixXd X, Eigen::MatrixXd X2) {
        X_ = std::move(X);
        X2_ = std::move(X2);
        return refresh();
    }

    bool refresh() {
        const Eigen::MatrixXd M = X_.transpose() * X_;
        const Eigen::LDLT<Eigen::MatrixXd> ldlt(M);
        if (ldlt.info() != Eigen::Success) return false;
        const Eigen::VectorXd d = ldlt.vectorD();
        if (d.minCoeff() <= 1e-9 * std::max(1.0, d.maxCoeff())) return false;
        logdet_ = d.array().log().sum();
        D_ = ldlt.solve(Eigen::MatrixXd::Identity(M.rows(), M.cols()));
        if (crit_ == Criterion::A || crit_ == Criterion::I) G_ = D_ * W_ * D_;
        if (crit_ == Criterion::Alias) S_ = X_.transpose() * X2_;
        if (crit_ == Criterion::G) {
            RD_ = region_ * D_;
            region_var_ = RD_.cwiseProduct(region_).rowwise().sum();
        }
        score_ = full_score();
        return true;
    }

    [[nodiscard]] double score() const { return score_; }
    [[nodiscard]] const Eigen::MatrixXd& X() const { return X_; }
    [[nodiscard]] const Eigen::MatrixXd& D() const { return D_; }
    [[nodiscard]] const Eigen::MatrixXd& G() const { return G_; }
    [[nodiscard]] double logdet() const { return logdet_; }
    [[nodiscard]] double trace_term() const { return (D_ * W_).trace(); }
    [[nodiscard]] Criterion criterion() const { return crit_; }

    // Score after replacing row i by model row x (x2 = its extra alias columns).
    [[nodiscard]] double score_if(Eigen::Index i, const Eigen::VectorXd& x, const Eigen::VectorXd& x2) const {
        const Eigen::VectorXd z = X_.row(i).transpose();
        const Eigen::VectorXd Dx = D_ * x;
        const Eigen::VectorXd Dz = D_ * z;
        const double dx = x.dot(Dx), dz = z.dot(Dz), dxz = x.dot(Dz);
        const double ratio = (1.0 + dx) * (1.0 - dz) + dxz * dxz;
        if (ratio <= 1e-10) return -kInf;
        // Inverse of [[1+dx, dxz], [dxz, dz-1]], whose determinant is -ratio
        const double q11 = (1.0 - dz) / ratio, q12 = dxz / ratio, q22 = -(1.0 + dx) / ratio;
        switch (crit_) {
            case Criterion::D:
                return logdet_ + std::log(ratio);
            case Criterion::A:
            case Criterion::I: {
                const Eigen::VectorXd Gx = G_ * x;
                const double drop = q11 * x.dot(Gx) + 2.0 * q12 * z.dot(Gx) + q22 * z.dot(G_ * z);
                return score_ + drop;
            }
            case Criterion::G: {
                const Eigen::ArrayXd u = (RD_ * x).array(), v = (RD_ * z).array();
                return -(region_var_.array() - q11 * u.square() - 2.0 * q12 * u * v - q22 * v.square()).maxCoeff();
            }
            case Criterion::Alias:
                break;
        }
        const Eigen::MatrixXd Dn = D_ - q11 * Dx * Dx.transpose() - q12 * (Dx * Dz.transpose() + Dz * Dx.transpose()) -
                                   q22 * Dz * Dz.transpose();
        double pen = 0.0;
        if (X2_.cols() > 0) {
            const Eigen::MatrixXd Sn = S_ + x * x2.transpose() - z * X2_.row(i);
            pen = (Dn * Sn).squaredNorm() / static_cast<double>(Sn.size());
        }
        return alias_score(logdet_ + std::log(ratio), pen);
    }

    // Returns false (and restores the row) if the exchange turns out to be numerically singular.
    bool accept(Eigen::Index i, const Eigen::VectorXd& x, const Eigen::VectorXd& x2) {
        const Eigen::RowVectorXd old = X_.row(i);
        const Eigen::RowVectorXd old2 = X2_.row(i);
        X_.row(i) = x.transpose();
        X2_.row(i) = x2.transpose();
        if (refresh()) return true;
        X_.row(i) = old;
        X2_.row(i) = old2;
        (void)refresh();
        return false;
    }

private:
    [[nodiscard]] double alias_score(double logdet, double pen) const {
        return (1.0 - weight_) * logdet / static_cast<double>(X_.cols()) - weight_ * pen;
    }
    [[nodiscard]] double full_score() const {
        switch (crit_) {
            case Criterion::D: return logdet_;
            case Criterion::A:
            case Criterion::I: return -(D_ * W_).trace();
            case Criterion::G: return -region_var_.maxCoeff();
            case Criterion::Alias: break;
        }
        return alias_score(logdet_, X2_.cols() > 0 ? (D_ * S_).squaredNorm() / static_cast<double>(S_.size()) : 0.0);
    }

    Criterion crit_;
    double weight_;
    Eigen::MatrixXd W_, region_;
    Eigen::MatrixXd X_, X2_, D_, G_, S_, RD_;
    Eigen::VectorXd region_var_;
    double logdet_{-kInf};
    double score_{-kInf};
};

// Extends `M` (kept nonsingular by a small ridge) by n rows of `cand_X`: a few random ones, then
// the ones with the largest prediction variance, which maximizes the determinant step by step.
std::vector<int> greedy_rows(const Eigen::MatrixXd& cand_X, Eigen::MatrixXd M, int n, int n_random,
                             std::mt19937& rng, const st::core::JobContext* job) {
    const Eigen::Index p = cand_X.cols();
    const int n_cand = static_cast<int>(cand_X.rows());
    M.diagonal().array() += 1e-6;
    Eigen::MatrixXd D = M.ldlt().solve(Eigen::MatrixXd::Identity(p, p));
    Eigen::VectorXd var = (cand_X * D).cwiseProduct(cand_X).rowwise().sum();
    std::uniform_int_distribution<int> any(0, n_cand - 1);
    std::vector<int> rows;
    for (int i = 0; i < n; ++i) {
        check_cancel(job);
        Eigen::Index c = any(rng);
        if (i >= n_random) {
            // Largest variance, with ties broken at random so that restarts differ
            const double top = var.maxCoeff() * (1.0 - 1e-9);
            int seen = 0;
            for (Eigen::Index r = 0; r < var.size(); ++r) {
                if (var(r) >= top && std::uniform_int_distribution<int>(0, seen++)(rng) == 0) c = r;
            }
        }
        rows.push_back(static_cast<int>(c));
        const Eigen::VectorXd Dx = D * cand_X.row(c).transpose();
        const double scale = 1.0 / (1.0 + cand_X.row(c).dot(Dx));
        D -= scale * Dx * Dx.transpose();
        var -= scale * (cand_X * Dx).cwiseAbs2();
    }
    return rows;
}

// Passes over the rows from `first` on, replacing each by its best candidate, until no change.
void point_exchange(ExchangeState& st, Eigen::MatrixXd& pts, const Eigen::MatrixXd& cand,
                    const Eigen::MatrixXd& cand_X, const Eigen::MatrixXd& cand_X2, Eigen::Index first,
                    const st::core::JobContext* job) {
    const bool fast = st.criterion() == Criterion::D || st.criterion() == Criterion::A || st.criterion() == Criterion::I;
    for (int pass = 0; pass < 50; ++pass) {
        bool improved = false;
        Eigen::VectorXd var, gvar;
        const auto prepare = [&]() {
            var = (cand_X * st.D()).cwiseProduct(cand_X).rowwise().sum();
            if (st.criterion() != Criterion::D) gvar = (cand_X * st.G()).cwiseProduct(cand_X).rowwise().sum();
        };
        if (fast) prepare();
        for (Eigen::Index i = first; i < pts.rows(); ++i) {
            check_cancel(job);
            Eigen::Index best = -1;
            double best_score = st.score() + 1e-9 * std::max(1.0, std::abs(st.score()));
            if (fast) {
                // Same formulas as score_if, for all candidates at once
                const Eigen::VectorXd z = st.X().row(i).transpose();
                const Eigen::ArrayXd dxz = (cand_X * (st.D() * z)).array();
                const double dz = z.dot(st.D() * z);
                const Eigen::ArrayXd ratio = (1.0 + var.array()) * (1.0 - dz) + dxz.square();
                Eigen::ArrayXd sc;
                if (st.criterion() == Criterion::D) {
                    sc = st.logdet() + ratio.max(1e-300).log();
                } else {
                    const Eigen::VectorXd Gz = st.G() * z;
                    sc = st.score() + ((1.0 - dz) * gvar.array() + 2.0 * dxz * (cand_X * Gz).array() -
                                       (1.0 + var.array()) * z.dot(Gz)) / ratio.max(1e-300);
                }
                for (Eigen::Index c = 0; c < sc.size(); ++c) {
                    if (ratio(c) > 1e-10 && sc(c) > best_score) {
                        best_score = sc(c);
                        best = c;
                    }
                }
            } else {
                for (Eigen::Index c = 0; c < cand_X.rows(); ++c) {
                    const double sc = st.score_if(i, cand_X.row(c).transpose(), cand_X2.row(c).transpose());
                    if (sc > best_score) {
                        best_score = sc;
                        best = c;
                    }
                }
            }
            if (best >= 0 && st.accept(i, cand_X.row(best).transpose(), cand_X2.row(best).transpose())) {
                pts.row(i) = cand.row(best);
                improved = true;
                if (fast) prepare();
            }
        }
        if (!improved) break;
    }
}

}  // namespace

DesignMatrix generate_optimal_design(const OptimalOptions& opt, const st::core::JobContext* job) {
    const int k = opt.k;
    const int order = opt.model_order;
    if (k < 2 || k > 12) fail("Optimal designs support 2 to 12 factors.");
    if (order < 1 || order > 3) fail("Optimal designs support main, 2fi and quadratic models.");
    const Criterion crit = criterion_from(opt.criterion);

    DesignMatrix dm;
    dm.is_mixture = opt.is_mixture;
    dm.default_model_order = order;
    dm.factor_names = opt.factor_names;
    for (int idx = static_cast<int>(dm.factor_names.size()); static_cast<int>(dm.factor_names.size()) < k; ++idx) {
        dm.factor_names.push_back(make_default_factor_name(idx));
    }
    if (static_cast<int>(dm.factor_names.size()) != k) fail("Too many factor names for this design.");
    if (!opt.is_mixture) {
        dm.low_vals = opt.low_vals;
        dm.high_vals = opt.high_vals;
    }
    fill_default_bounds(dm);

    const ModelTerms mt = build_terms(dm, order);
    const int p = mt.size();
    int n_runs = opt.n_runs;
    if (n_runs < p) {
        n_runs = p + 1;
        dm.warnings.push_back("The model has " + std::to_string(p) + " terms, so " + std::to_string(opt.n_runs) +
                              " runs cannot support it; the design was enlarged to " + std::to_string(n_runs) + " runs.");
    }
    check_run_count(n_runs, "This design");

    const bool quadratic = order >= 3 && !opt.is_mixture;
    const int levels = quadratic ? std::max(3, opt.levels_per_factor) : opt.levels_per_factor;
    if (levels != opt.levels_per_factor && !opt.is_mixture) {
        dm.notes.push_back("Three levels per factor were used because the quadratic model cannot be fitted with two.");
    }
    // Point exchange over the full grid while that is small, coordinate exchange otherwise
    const Eigen::MatrixXd cand = region_grid(k, levels, opt.is_mixture, 2500, opt.seed);
    const bool full_grid = opt.is_mixture || std::pow(levels, k) <= 2500.0;
    const bool vector_crit = crit == Criterion::D || crit == Criterion::A || crit == Criterion::I;
    const bool use_points = opt.is_mixture || (full_grid && vector_crit);

    // Alias criterion: two-factor interactions left out of the model
    ModelTerms extra;
    if (order < 2 && crit == Criterion::Alias) {
        const ModelTerms full = build_terms(dm, 2);
        extra.terms.assign(full.terms.begin() + p, full.terms.end());
    }
    const Eigen::MatrixXd cand_X = eval_terms(dm, mt, cand);
    const Eigen::MatrixXd cand_X2 = eval_terms(dm, extra, cand);
    const Eigen::MatrixXd W = (crit == Criterion::A) ? Eigen::MatrixXd(Eigen::MatrixXd::Identity(p, p))
                                                     : region_moments(dm, mt);
    Eigen::MatrixXd region;
    if (crit == Criterion::G) {
        region = eval_terms(dm, mt, region_grid(k, opt.is_mixture || quadratic ? 3 : 2, opt.is_mixture, 1000, opt.seed));
    }

    std::mt19937 rng(opt.seed);
    Eigen::MatrixXd best;
    double best_score = -kInf;
    for (int t = 0; t < opt.n_tries; ++t) {
        check_cancel(job);
        if (job != nullptr) job->report_progress(0.1 + 0.8 * t / opt.n_tries, "Optimal design search");
        const std::vector<int> start = greedy_rows(cand_X, Eigen::MatrixXd::Zero(p, p), n_runs,
                                                   std::max(1, p / 3), rng, job);
        Eigen::MatrixXd pts(n_runs, k);
        for (int i = 0; i < n_runs; ++i) pts.row(i) = cand.row(start[static_cast<size_t>(i)]);
        ExchangeState st(crit, opt.alias_weight, W, region);
        if (!st.reset(eval_terms(dm, mt, pts), eval_terms(dm, extra, pts))) continue;

        if (use_points) {
            point_exchange(st, pts, cand, cand_X, cand_X2, 0, job);
        } else {
            for (int pass = 0; pass < 100; ++pass) {
                bool improved = false;
                for (Eigen::Index i = 0; i < n_runs; ++i) {
                    check_cancel(job);
                    for (int j = 0; j < k; ++j) {
                        const double old = pts(i, j);
                        double best_level = old;
                        double top = st.score() + 1e-9 * std::max(1.0, std::abs(st.score()));
                        Eigen::MatrixXd row = pts.row(i);
                        for (int l = 0; l < levels; ++l) {
                            const double v = -1.0 + 2.0 * l / (levels - 1);
                            if (v == old) continue;
                            row(0, j) = v;
                            const double sc = st.score_if(i, eval_terms(dm, mt, row).row(0).transpose(),
                                                          eval_terms(dm, extra, row).row(0).transpose());
                            if (sc > top) {
                                top = sc;
                                best_level = v;
                            }
                        }
                        if (best_level == old) continue;
                        row(0, j) = best_level;
                        if (st.accept(i, eval_terms(dm, mt, row).row(0).transpose(),
                                      eval_terms(dm, extra, row).row(0).transpose())) {
                            pts(i, j) = best_level;
                            improved = true;
                        }
                    }
                }
                if (!improved) break;
            }
        }
        if (st.score() > best_score) {
            best_score = st.score();
            best = pts;
        }
    }
    if (best.rows() == 0) fail("No nonsingular design was found for this model; add runs or reduce the model.");

    const std::string label = (crit == Criterion::Alias) ? "Alias" : upper_copy(opt.criterion);
    dm.design_name = label + "-Optimal Computer-Generated Design (k=" + std::to_string(k) + ", N=" + std::to_string(n_runs) + ")";
    dm.design_type = label + "-Optimal (" + (use_points ? "Point" : "Coordinate") + " Exchange)";
    dm.coded = best;
    dm.std_order.resize(static_cast<size_t>(n_runs));
    dm.run_order.resize(static_cast<size_t>(n_runs));
    for (int i = 0; i < n_runs; ++i) {
        dm.std_order[static_cast<size_t>(i)] = i + 1;
        dm.run_order[static_cast<size_t>(i)] = i + 1;
        if (!opt.is_mixture && best.row(i).cwiseAbs().maxCoeff() < 1e-12) ++dm.n_center_points;
    }
    dm.block.assign(static_cast<size_t>(n_runs), 1);
    dm.point_type.assign(static_cast<size_t>(n_runs), "Optimal");
    dm.notes.push_back(std::string("Best of ") + std::to_string(opt.n_tries) + " random starts by " +
                       (use_points ? "point exchange over " + std::to_string(cand.rows()) + " candidate points."
                                   : "coordinate exchange with " + std::to_string(levels) + " levels per factor."));
    sync_natural_from_coded(dm);
    return dm;
}

Eigen::MatrixXd select_optimal_augmentation(
    const Eigen::MatrixXd& existing_coded,
    const std::vector<std::string>& factor_names,
    int n_add,
    int model_order,
    int levels_per_factor,
    uint32_t seed,
    const st::core::JobContext* job) {
    const int k = static_cast<int>(existing_coded.cols());
    if (n_add <= 0 || k <= 0) return Eigen::MatrixXd(0, k);

    DesignMatrix dm;
    dm.factor_names = factor_names;
    const ModelTerms mt = build_terms(dm, model_order);
    const Eigen::MatrixXd cand = region_grid(k, levels_per_factor, false, 2500, seed);
    const Eigen::MatrixXd cand_X = eval_terms(dm, mt, cand);
    const Eigen::MatrixXd X0 = eval_terms(dm, mt, existing_coded);
    const Eigen::Index n0 = X0.rows();

    std::mt19937 rng(seed);
    const std::vector<int> rows = greedy_rows(cand_X, X0.transpose() * X0, n_add, 0, rng, job);
    Eigen::MatrixXd pts(n0 + n_add, k);
    pts.topRows(n0) = existing_coded;
    for (int a = 0; a < n_add; ++a) pts.row(n0 + a) = cand.row(rows[static_cast<size_t>(a)]);

    // Improve the added rows only; the existing runs stay as they are
    ExchangeState st(Criterion::D, 0.0, Eigen::MatrixXd(), Eigen::MatrixXd());
    const Eigen::MatrixXd none(pts.rows(), 0);
    if (st.reset(eval_terms(dm, mt, pts), none)) {
        point_exchange(st, pts, cand, cand_X, Eigen::MatrixXd(cand_X.rows(), 0), n0, job);
    }
    return pts.bottomRows(n_add);
}

}  // namespace st::proc::doe
