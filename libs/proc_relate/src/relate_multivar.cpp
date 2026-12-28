// =============================================================================
//  relate_multivar.cpp — 10 Multivariate procedures
//  (PCA, FACTOR, CLUSTER, KMEANS, DISCRIM, CANONICAL, CORRESP, MCORRESP, MDS, MVNORM)
// =============================================================================

#include "relate_common.hpp"

#include <memory>

namespace st::proc::relate {

using namespace st::engine;
using namespace st::math;

namespace {

// Helper: Varimax orthogonal rotation on loadings matrix L (p x m)
Eigen::MatrixXd varimax_rotate(const Eigen::MatrixXd& L_in, int max_iter = 100, double tol = 1e-6) {
    const Eigen::Index p = L_in.rows();
    const Eigen::Index m = L_in.cols();
    if (m <= 1) return L_in;
    Eigen::VectorXd h = L_in.rowwise().norm();
    Eigen::MatrixXd L = L_in;
    for (Eigen::Index i = 0; i < p; ++i) {
        if (h(i) > 1e-12) L.row(i) /= h(i);
    }
    for (int iter = 0; iter < max_iter; ++iter) {
        double max_angle = 0.0;
        for (Eigen::Index j = 0; j < m; ++j) {
            for (Eigen::Index k = j + 1; k < m; ++k) {
                double A = 0.0, B = 0.0, C = 0.0, D = 0.0;
                for (Eigen::Index i = 0; i < p; ++i) {
                    const double x = L(i, j);
                    const double y = L(i, k);
                    const double u = x * x - y * y;
                    const double v = 2.0 * x * y;
                    A += u;
                    B += v;
                    C += u * u - v * v;
                    D += 2.0 * u * v;
                }
                const double num = D - 2.0 * A * B / static_cast<double>(p);
                const double den = C - (A * A - B * B) / static_cast<double>(p);
                const double phi = 0.25 * std::atan2(num, den);
                if (std::abs(phi) > max_angle) max_angle = std::abs(phi);
                if (std::abs(phi) > 1e-9) {
                    const double c = std::cos(phi);
                    const double s = std::sin(phi);
                    Eigen::VectorXd cj = c * L.col(j) + s * L.col(k);
                    Eigen::VectorXd ck = -s * L.col(j) + c * L.col(k);
                    L.col(j) = cj;
                    L.col(k) = ck;
                }
            }
        }
        if (max_angle < tol) break;
    }
    for (Eigen::Index i = 0; i < p; ++i) {
        if (h(i) > 1e-12) L.row(i) *= h(i);
    }
    return L;
}

// =============================================================================
// 20. PCA — Principal Components Analysis
// =============================================================================
class PcaProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("PCA", "Principal Components Analysis", "Relate/Multivariate Methods/Principal Components",
                         "Eigenvalue decomposition of the correlation or covariance matrix with scree plot, loadings, biplot scores, and saveable PCs.",
                         {"PCA", "eigenvalues", "scree", "dimensionality reduction"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Variables", "Data Variables", InputKind::NumericColumnList, true, "Numeric variables", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"standardize", "Use Correlation Matrix (Standardize)", OptionKind::Bool, true, 0, 0, false, {}, "True = correlation, False = covariance"},
            {"n_components", "Components to Retain (0 = Kaiser/all)", OptionKind::Int, 0, 0, 50, true, {}, "Number of PCs for scores"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"eigenvalues", "Eigenvalues & Variance Explained", OutputKind::Table, true, {}},
            {"loadings", "Component Weights (Loadings)", OutputKind::Table, true, {}},
            {"scree_plot", "Scree Plot", OutputKind::Plot, true, {}},
            {"scores_plot", "PC1 vs PC2 Biplot/Scores", OutputKind::Plot, true, {}}
        };
    }
    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"pc1", "PC1 Scores", "PC1", "First principal component"},
            {"pc2", "PC2 Scores", "PC2", "Second principal component"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto mres = extract_matrix(db, req, req.input_list("Variables"), 3);
        if (!mres) return mres.error();
        const auto& m = mres.value();
        const Eigen::Index n = m.X.rows();
        const Eigen::Index p = m.X.cols();
        if (p < 2) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "PCA requires at least 2 numeric variables.");
        }
        const bool stdize = req.option_bool("standardize", true);
        const Standardization sx = standardize_matrix(m.X);
        Eigen::MatrixXd M = stdize ? sx.Z : (m.X.rowwise() - m.X.colwise().mean()).eval();
        Eigen::MatrixXd S = stdize ? correlation_matrix(m.X) : covariance_matrix(m.X);

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(S);
        if (es.info() != Eigen::Success) {
            return st::core::make_error(st::core::ErrorCode::SingularMatrix, "Eigendecomposition failed in PCA.");
        }
        // Sort descending
        Eigen::VectorXd evals = es.eigenvalues().reverse().cwiseMax(0.0);
        Eigen::MatrixXd evecs = es.eigenvectors().rowwise().reverse();
        const double total_var = std::max(evals.sum(), 1e-15);

        int req_k = req.option_int("n_components", 0);
        int k_keep = req_k > 0 ? std::clamp(req_k, 1, static_cast<int>(p)) : static_cast<int>(p);

        TableOutput et;
        et.key = "eigenvalues";
        et.title = "Principal Components Eigenvalues";
        et.headers = {"Component", "Eigenvalue", "% of Variance", "Cumulative %"};
        double cum = 0.0;
        PlotSpec scree;
        scree.key = "scree_plot";
        scree.title = "Scree Plot";
        scree.kind = PlotKind::Line;
        scree.x_label = "Component Number";
        scree.y_label = "Eigenvalue";
        PlotSeries ss;
        ss.name = "Eigenvalue";
        ss.kind = PlotKind::Line;
        ss.show_line = true;
        ss.show_markers = true;
        for (Eigen::Index j = 0; j < p; ++j) {
            const double pct = 100.0 * evals(j) / total_var;
            cum += pct;
            et.rows.push_back({static_cast<int64_t>(j + 1), evals(j), pct, cum});
            ss.x.push_back(static_cast<double>(j + 1));
            ss.y.push_back(evals(j));
        }
        scree.series.push_back(std::move(ss));
        if (stdize) scree.ref_lines.push_back({true, 1.0, "Kaiser = 1.0", "#DC2626", "dash"});

        TableOutput lt;
        lt.key = "loadings";
        lt.title = "Table of Component Weights (Eigenvectors)";
        lt.headers.push_back("Variable");
        for (int j = 0; j < k_keep; ++j) lt.headers.push_back("PC" + std::to_string(j + 1));
        for (Eigen::Index i = 0; i < p; ++i) {
            std::vector<CellValue> row;
            row.push_back(m.names[static_cast<size_t>(i)]);
            for (int j = 0; j < k_keep; ++j) row.push_back(evecs(i, j));
            lt.rows.push_back(std::move(row));
        }

        Eigen::MatrixXd scores = M * evecs.leftCols(k_keep);

        PlotSpec sp;
        sp.key = "scores_plot";
        sp.title = "Principal Component Scores (PC1 vs PC2)";
        sp.kind = PlotKind::Scatter;
        sp.x_label = "PC1 (" + fmt_num(100.0 * evals(0) / total_var, 3) + "%)";
        sp.y_label = "PC2 (" + fmt_num(100.0 * evals(1) / total_var, 3) + "%)";
        PlotSeries pts;
        pts.name = "Scores";
        pts.kind = PlotKind::Scatter;
        pts.x = eigen_to_vec(scores.col(0));
        pts.y = eigen_to_vec(scores.col(1));
        sp.series.push_back(std::move(pts));

        ProcedureOutput out;
        out.procedure_id = "PCA";
        out.title = "Principal Components Analysis";
        out.scalars["eigenvalue_1"] = evals(0);
        out.scalars["eigenvalue_2"] = evals(1);
        out.scalars["pct_var_1"] = 100.0 * evals(0) / total_var;
        out.scalars["pct_var_2"] = 100.0 * evals(1) / total_var;
        out.scalars["cum_pct_2"] = 100.0 * (evals(0) + evals(1)) / total_var;
        out.scalars["n_obs"] = static_cast<double>(n);
        out.tables.push_back(std::move(et));
        out.tables.push_back(std::move(lt));
        out.plots.push_back(std::move(scree));
        out.plots.push_back(std::move(sp));
        out.saveable_columns.push_back(make_saved_numeric("pc1", "PC1", m.max_rows, m.rows, eigen_to_vec(scores.col(0)), "PCA Component 1"));
        if (k_keep >= 2) {
            out.saveable_columns.push_back(make_saved_numeric("pc2", "PC2", m.max_rows, m.rows, eigen_to_vec(scores.col(1)), "PCA Component 2"));
        }
        out.analysis_summary = out.title + ": PC1 = " + fmt_num(100.0 * evals(0) / total_var, 3) +
                               "%, PC1+PC2 = " + fmt_num(100.0 * (evals(0) + evals(1)) / total_var, 3) + "%";
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 21. FACTOR — Factor Analysis (Principal Factors + Varimax)
// =============================================================================
class FactorProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("FACTOR", "Factor Analysis", "Relate/Multivariate Methods/Factor Analysis",
                         "Principal-factor extraction with Varimax orthogonal rotation, communalities, uniqueness, and variance explained.",
                         {"factor", "varimax", "communality", "latent"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Variables", "Data Variables", InputKind::NumericColumnList, true, "Numeric variables", ""}};
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"n_factors", "Number of Factors (0 = auto)", OptionKind::Int, 2, 0, 20, true, {}, "Factors to extract"},
            {"rotate", "Varimax Rotation", OptionKind::Bool, true, 0, 0, false, {}, "Apply orthogonal Varimax rotation"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"loadings", "Factor Loadings & Communalities", OutputKind::Table, true, {}},
            {"variance", "Variance Explained", OutputKind::Table, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto mres = extract_matrix(db, req, req.input_list("Variables"), 5);
        if (!mres) return mres.error();
        const auto& m = mres.value();
        const Eigen::Index p = m.X.cols();
        if (p < 2) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "FACTOR requires at least 2 variables.");
        }
        Eigen::MatrixXd R = correlation_matrix(m.X);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es0(R);
        Eigen::VectorXd evals0 = es0.eigenvalues().reverse().cwiseMax(0.0);

        int nf = req.option_int("n_factors", 2);
        if (nf <= 0) {
            nf = 0;
            for (Eigen::Index j = 0; j < p; ++j) {
                if (evals0(j) >= 1.0) nf++;
            }
            nf = std::max(1, nf);
        }
        nf = std::clamp(nf, 1, static_cast<int>(p));

        // Iterative principal axis factoring (SMC initialization)
        Eigen::MatrixXd Rinv = pseudoinverse(R, 1e-8);
        Eigen::VectorXd h2(p);
        for (Eigen::Index j = 0; j < p; ++j) {
            h2(j) = (Rinv(j, j) > 1e-8) ? std::clamp(1.0 - 1.0 / Rinv(j, j), 0.1, 0.99) : 0.5;
        }
        Eigen::MatrixXd L(p, nf);
        for (int it = 0; it < 20; ++it) {
            Eigen::MatrixXd Rred = R;
            for (Eigen::Index j = 0; j < p; ++j) Rred(j, j) = h2(j);
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Rred);
            Eigen::VectorXd ev = es.eigenvalues().reverse().cwiseMax(0.0);
            Eigen::MatrixXd evec = es.eigenvectors().rowwise().reverse();
            for (int f = 0; f < nf; ++f) {
                L.col(f) = evec.col(f) * std::sqrt(ev(f));
            }
            Eigen::VectorXd new_h2 = L.rowwise().squaredNorm().cwiseMin(1.0);
            const double diff = (new_h2 - h2).lpNorm<Eigen::Infinity>();
            h2 = new_h2;
            if (diff < 1e-4) break;
        }

        const bool do_rot = req.option_bool("rotate", true) && nf > 1;
        if (do_rot) L = varimax_rotate(L);

        Eigen::VectorXd comm = L.rowwise().squaredNorm();
        TableOutput lt;
        lt.key = "loadings";
        lt.title = do_rot ? "Rotated Factor Loadings (Varimax)" : "Unrotated Factor Loadings";
        lt.headers.push_back("Variable");
        for (int f = 0; f < nf; ++f) lt.headers.push_back("Factor " + std::to_string(f + 1));
        lt.headers.push_back("Communality");
        lt.headers.push_back("Uniqueness");
        for (Eigen::Index i = 0; i < p; ++i) {
            std::vector<CellValue> row;
            row.push_back(m.names[static_cast<size_t>(i)]);
            for (int f = 0; f < nf; ++f) row.push_back(L(i, f));
            row.push_back(comm(i));
            row.push_back(std::max(0.0, 1.0 - comm(i)));
            lt.rows.push_back(std::move(row));
        }

        TableOutput vt;
        vt.key = "variance";
        vt.title = "Variance Explained by Factors";
        vt.headers = {"Factor", "SS Loadings", "% of Total Variance", "Cumulative %"};
        double cum = 0.0;
        for (int f = 0; f < nf; ++f) {
            const double ssf = L.col(f).squaredNorm();
            const double pct = 100.0 * ssf / static_cast<double>(p);
            cum += pct;
            vt.rows.push_back({static_cast<int64_t>(f + 1), ssf, pct, cum});
        }

        ProcedureOutput out;
        out.procedure_id = "FACTOR";
        out.title = "Factor Analysis (" + std::to_string(nf) + " factors)";
        out.scalars["n_factors"] = static_cast<double>(nf);
        out.scalars["total_variance_pct"] = cum;
        out.scalars["mean_communality"] = comm.mean();
        out.tables.push_back(std::move(lt));
        out.tables.push_back(std::move(vt));
        out.analysis_summary = out.title + ": Variance explained = " + fmt_num(cum, 3) + "%";
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 22. CLUSTER — Hierarchical Agglomerative Clustering
// =============================================================================
class ClusterProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("CLUSTER", "Cluster Analysis (Hierarchical)", "Relate/Multivariate Methods/Cluster Analysis",
                         "Hierarchical agglomerative clustering with Single, Complete, Average, or Ward linkage and Euclidean/Manhattan distance.",
                         {"cluster", "hierarchical", "ward", "dendrogram"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Variables", "Data Variables", InputKind::NumericColumnList, true, "Numeric variables", ""}};
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"n_clusters", "Number of Clusters", OptionKind::Int, 3, 2, 20, true, {}, "Cut tree at K clusters"},
            {"linkage", "Linkage Method", OptionKind::Enum, "ward", 0, 0, false,
             {"ward", "single", "complete", "average"}, "Agglomeration rule"},
            {"metric", "Distance Metric", OptionKind::Enum, "euclidean", 0, 0, false,
             {"euclidean", "manhattan"}, "Distance metric"},
            {"standardize", "Standardize Variables", OptionKind::Bool, true, 0, 0, false, {}, "Z-score columns"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"merges", "Agglomeration History", OutputKind::Table, true, {}},
            {"summary", "Cluster Summary", OutputKind::Table, true, {}},
            {"dendrogram", "Dendrogram Merge Distances", OutputKind::Plot, true, {}}
        };
    }
    std::vector<SaveItemSpec> save_items() const override {
        return {{"cluster", "Cluster ID", "HCLUST_ID", "Assigned cluster (1..K)"}};
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto mres = extract_matrix(db, req, req.input_list("Variables"), 3);
        if (!mres) return mres.error();
        const auto& m = mres.value();
        const size_t n = static_cast<size_t>(m.X.rows());
        if (n > 500) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "CLUSTER supports up to 500 observations; use KMEANS for larger datasets.");
        }
        const int K = std::clamp(req.option_int("n_clusters", 3), 2, static_cast<int>(n));
        const std::string linkage = to_lower_str(req.option_str("linkage", "ward"));
        const std::string metric = to_lower_str(req.option_str("metric", "euclidean"));
        const Eigen::MatrixXd X = req.option_bool("standardize", true) ? standardize_matrix(m.X).Z : m.X;

        // Pairwise distance matrix
        Eigen::MatrixXd D = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = i + 1; j < n; ++j) {
                const Eigen::VectorXd diff = (X.row(static_cast<Eigen::Index>(i)) - X.row(static_cast<Eigen::Index>(j))).transpose();
                const double d = (metric == "manhattan") ? diff.cwiseAbs().sum() : diff.norm();
                D(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = d;
                D(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(i)) = d;
            }
        }

        // Agglomerative clustering with active clusters
        std::vector<std::vector<size_t>> members(n);
        std::vector<bool> active(n, true);
        for (size_t i = 0; i < n; ++i) members[i] = {i};

        auto cluster_dist = [&](size_t a, size_t b) -> double {
            const double na = static_cast<double>(members[a].size());
            const double nb = static_cast<double>(members[b].size());
            if (linkage == "single") {
                double best = std::numeric_limits<double>::infinity();
                for (size_t ia : members[a]) for (size_t ib : members[b])
                    best = std::min(best, D(static_cast<Eigen::Index>(ia), static_cast<Eigen::Index>(ib)));
                return best;
            }
            if (linkage == "complete") {
                double worst = 0.0;
                for (size_t ia : members[a]) for (size_t ib : members[b])
                    worst = std::max(worst, D(static_cast<Eigen::Index>(ia), static_cast<Eigen::Index>(ib)));
                return worst;
            }
            if (linkage == "average") {
                double sum = 0.0;
                for (size_t ia : members[a]) for (size_t ib : members[b])
                    sum += D(static_cast<Eigen::Index>(ia), static_cast<Eigen::Index>(ib));
                return sum / (na * nb);
            }
            // Ward linkage using centroids
            Eigen::RowVectorXd ca = Eigen::RowVectorXd::Zero(X.cols());
            Eigen::RowVectorXd cb = Eigen::RowVectorXd::Zero(X.cols());
            for (size_t ia : members[a]) ca += X.row(static_cast<Eigen::Index>(ia));
            for (size_t ib : members[b]) cb += X.row(static_cast<Eigen::Index>(ib));
            ca /= na;
            cb /= nb;
            return std::sqrt((2.0 * na * nb / (na + nb)) * (ca - cb).squaredNorm());
        };

        TableOutput mt;
        mt.key = "merges";
        mt.title = "Agglomeration Schedule (" + linkage + ", " + metric + ")";
        mt.headers = {"Step", "Cluster A", "Cluster B", "Distance", "New Size", "Remaining Clusters"};
        std::vector<double> merge_steps, merge_dists;
        std::vector<int> assignments(n, 0);

        size_t active_cnt = n;
        for (size_t step = 1; step < n; ++step) {
            size_t bi = 0, bj = 0;
            double best_d = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < n; ++i) {
                if (!active[i]) continue;
                for (size_t j = i + 1; j < n; ++j) {
                    if (!active[j]) continue;
                    const double d = cluster_dist(i, j);
                    if (d < best_d) { best_d = d; bi = i; bj = j; }
                }
            }
            members[bi].insert(members[bi].end(), members[bj].begin(), members[bj].end());
            members[bj].clear();
            active[bj] = false;
            active_cnt--;
            merge_steps.push_back(static_cast<double>(step));
            merge_dists.push_back(best_d);
            if (step >= n - std::min<size_t>(n - 1, 25)) {
                mt.rows.push_back({static_cast<int64_t>(step), static_cast<int64_t>(bi + 1), static_cast<int64_t>(bj + 1),
                                   best_d, static_cast<int64_t>(members[bi].size()), static_cast<int64_t>(active_cnt)});
            }
            if (active_cnt == static_cast<size_t>(K)) {
                int cid = 1;
                for (size_t i = 0; i < n; ++i) {
                    if (active[i]) {
                        for (size_t idx : members[i]) assignments[idx] = cid;
                        cid++;
                    }
                }
            }
        }

        std::vector<int> counts(static_cast<size_t>(K), 0);
        std::vector<double> assign_dbl(n);
        for (size_t i = 0; i < n; ++i) {
            if (assignments[i] >= 1 && assignments[i] <= K) counts[static_cast<size_t>(assignments[i] - 1)]++;
            assign_dbl[i] = static_cast<double>(assignments[i]);
        }
        TableOutput sm;
        sm.key = "summary";
        sm.title = "Cluster Membership Summary (K = " + std::to_string(K) + ")";
        sm.headers = {"Cluster", "Count", "% of Observations"};
        for (int c = 0; c < K; ++c) {
            sm.rows.push_back({static_cast<int64_t>(c + 1), static_cast<int64_t>(counts[static_cast<size_t>(c)]),
                               100.0 * static_cast<double>(counts[static_cast<size_t>(c)]) / static_cast<double>(n)});
        }

        PlotSpec dp;
        dp.key = "dendrogram";
        dp.title = "Agglomeration Merge Distances (" + linkage + ")";
        dp.kind = PlotKind::Dendrogram;
        dp.x_label = "Merge Step";
        dp.y_label = "Distance";
        PlotSeries ds;
        ds.name = "Merge Distance";
        ds.kind = PlotKind::Line;
        ds.x = merge_steps;
        ds.y = merge_dists;
        ds.show_line = true;
        ds.show_markers = true;
        dp.series.push_back(std::move(ds));

        ProcedureOutput out;
        out.procedure_id = "CLUSTER";
        out.title = "Hierarchical Cluster Analysis (" + linkage + ")";
        out.scalars["n_clusters"] = static_cast<double>(K);
        out.scalars["max_distance"] = merge_dists.empty() ? 0.0 : merge_dists.back();
        out.tables.push_back(std::move(mt));
        out.tables.push_back(std::move(sm));
        out.plots.push_back(std::move(dp));
        out.saveable_columns.push_back(make_saved_numeric("cluster", "HCLUST_ID", m.max_rows, m.rows, assign_dbl));
        out.analysis_summary = out.title + ": K = " + std::to_string(K) + " clusters on " + std::to_string(n) + " observations";
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 23. KMEANS — K-Means Clustering (k-means++ init)
// =============================================================================
class KmeansProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("KMEANS", "K-Means Clustering", "Relate/Multivariate Methods/K-Means Clustering",
                         "Partitions observations into K clusters using k-means++ initialization with centroids, WCSS, silhouette score, and scatter plot.",
                         {"kmeans", "clustering", "silhouette", "unsupervised"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Variables", "Data Variables", InputKind::NumericColumnList, true, "Numeric variables", ""}};
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"k", "Number of Clusters (K)", OptionKind::Int, 3, 2, 25, true, {}, "Cluster count"},
            {"standardize", "Standardize Variables", OptionKind::Bool, true, 0, 0, false, {}, "Z-score columns"},
            {"n_init", "Random Restarts", OptionKind::Int, 10, 1, 50, true, {}, "Number of k-means++ restarts"},
            {"seed", "Random Seed", OptionKind::Int, 42, 0, 1000000, true, {}, "RNG seed"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"centroids", "Cluster Centroids", OutputKind::Table, true, {}},
            {"summary", "Cluster Summary & Silhouette", OutputKind::Table, true, {}},
            {"cluster_plot", "Cluster Scatter Plot", OutputKind::Plot, true, {}}
        };
    }
    std::vector<SaveItemSpec> save_items() const override {
        return {{"cluster", "Cluster Assignment", "KMEANS_ID", "Cluster index (1..K)"}};
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto mres = extract_matrix(db, req, req.input_list("Variables"), 3);
        if (!mres) return mres.error();
        const auto& m = mres.value();
        const Eigen::Index n = m.X.rows();
        const Eigen::Index p = m.X.cols();
        const int K = std::clamp(req.option_int("k", 3), 2, static_cast<int>(n));
        const int n_init = std::clamp(req.option_int("n_init", 10), 1, 50);
        const bool stdize = req.option_bool("standardize", true);
        const Eigen::MatrixXd X = stdize ? standardize_matrix(m.X).Z : m.X;

        std::mt19937_64 rng(static_cast<uint64_t>(std::max(0, req.option_int("seed", 42))));
        std::vector<int> best_labels(static_cast<size_t>(n), 0);
        Eigen::MatrixXd best_centers = Eigen::MatrixXd::Zero(K, p);
        double best_wcss = std::numeric_limits<double>::infinity();

        for (int run = 0; run < n_init; ++run) {
            Eigen::MatrixXd centers(K, p);
            std::uniform_int_distribution<Eigen::Index> uid(0, n - 1);
            centers.row(0) = X.row(uid(rng));
            // k-means++
            for (int c = 1; c < K; ++c) {
                std::vector<double> d2(static_cast<size_t>(n), 0.0);
                double sum_d2 = 0.0;
                for (Eigen::Index i = 0; i < n; ++i) {
                    double mn = std::numeric_limits<double>::infinity();
                    for (int j = 0; j < c; ++j) {
                        mn = std::min(mn, (X.row(i) - centers.row(j)).squaredNorm());
                    }
                    d2[static_cast<size_t>(i)] = mn;
                    sum_d2 += mn;
                }
                if (sum_d2 <= 1e-15) {
                    centers.row(c) = X.row(uid(rng));
                } else {
                    std::discrete_distribution<Eigen::Index> dd(d2.begin(), d2.end());
                    centers.row(c) = X.row(dd(rng));
                }
            }

            std::vector<int> labels(static_cast<size_t>(n), 0);
            for (int it = 0; it < 100; ++it) {
                bool changed = false;
                for (Eigen::Index i = 0; i < n; ++i) {
                    int bc = 0;
                    double bd = std::numeric_limits<double>::infinity();
                    for (int c = 0; c < K; ++c) {
                        const double d = (X.row(i) - centers.row(c)).squaredNorm();
                        if (d < bd) { bd = d; bc = c; }
                    }
                    if (labels[static_cast<size_t>(i)] != bc) {
                        labels[static_cast<size_t>(i)] = bc;
                        changed = true;
                    }
                }
                Eigen::MatrixXd new_c = Eigen::MatrixXd::Zero(K, p);
                std::vector<int> cnt(static_cast<size_t>(K), 0);
                for (Eigen::Index i = 0; i < n; ++i) {
                    const int c = labels[static_cast<size_t>(i)];
                    new_c.row(c) += X.row(i);
                    cnt[static_cast<size_t>(c)]++;
                }
                for (int c = 0; c < K; ++c) {
                    if (cnt[static_cast<size_t>(c)] > 0) new_c.row(c) /= static_cast<double>(cnt[static_cast<size_t>(c)]);
                    else new_c.row(c) = X.row(uid(rng));
                }
                centers = new_c;
                if (!changed) break;
            }
            double wcss = 0.0;
            for (Eigen::Index i = 0; i < n; ++i) {
                wcss += (X.row(i) - centers.row(labels[static_cast<size_t>(i)])).squaredNorm();
            }
            if (wcss < best_wcss) {
                best_wcss = wcss;
                best_labels = labels;
                best_centers = centers;
            }
        }

        const double sil = compute_silhouette(X, best_labels, K);

        // Compute original-scale centroids
        Eigen::MatrixXd orig_c = Eigen::MatrixXd::Zero(K, p);
        std::vector<int> cnt(static_cast<size_t>(K), 0);
        std::vector<double> assign_dbl(static_cast<size_t>(n));
        for (Eigen::Index i = 0; i < n; ++i) {
            const int c = best_labels[static_cast<size_t>(i)];
            orig_c.row(c) += m.X.row(i);
            cnt[static_cast<size_t>(c)]++;
            assign_dbl[static_cast<size_t>(i)] = static_cast<double>(c + 1);
        }
        TableOutput ct;
        ct.key = "centroids";
        ct.title = "Cluster Centroids (Original Scale)";
        ct.headers.push_back("Cluster");
        ct.headers.push_back("Count");
        for (const auto& nm : m.names) ct.headers.push_back(nm);
        for (int c = 0; c < K; ++c) {
            if (cnt[static_cast<size_t>(c)] > 0) orig_c.row(c) /= static_cast<double>(cnt[static_cast<size_t>(c)]);
            std::vector<CellValue> row = {static_cast<int64_t>(c + 1), static_cast<int64_t>(cnt[static_cast<size_t>(c)])};
            for (Eigen::Index j = 0; j < p; ++j) row.push_back(orig_c(c, j));
            ct.rows.push_back(std::move(row));
        }

        const double tss = (X.rowwise() - X.colwise().mean()).squaredNorm();
        const double bss_pct = (tss > 1e-15) ? 100.0 * std::clamp(1.0 - best_wcss / tss, 0.0, 1.0) : 0.0;
        TableOutput sm;
        sm.key = "summary";
        sm.title = "K-Means Fit Summary";
        sm.headers = {"Statistic", "Value"};
        sm.rows = {
            {"Clusters (K)", static_cast<int64_t>(K)},
            {"Within-Cluster SS (WCSS)", best_wcss},
            {"Between/Total SS (%)", bss_pct},
            {"Mean Silhouette Score", sil},
            {"Observations", static_cast<int64_t>(n)}
        };

        PlotSpec pl;
        pl.key = "cluster_plot";
        pl.title = "K-Means Clusters (K = " + std::to_string(K) + ", Silhouette = " + fmt_num(sil, 3) + ")";
        pl.kind = PlotKind::Scatter;
        pl.x_label = m.names[0];
        pl.y_label = (p >= 2) ? m.names[1] : m.names[0];
        for (int c = 0; c < K; ++c) {
            PlotSeries cs;
            cs.name = "Cluster " + std::to_string(c + 1);
            cs.kind = PlotKind::Scatter;
            for (Eigen::Index i = 0; i < n; ++i) {
                if (best_labels[static_cast<size_t>(i)] == c) {
                    cs.x.push_back(m.X(i, 0));
                    cs.y.push_back(p >= 2 ? m.X(i, 1) : 0.0);
                }
            }
            pl.series.push_back(std::move(cs));
        }

        ProcedureOutput out;
        out.procedure_id = "KMEANS";
        out.title = "K-Means Clustering (K = " + std::to_string(K) + ")";
        out.scalars["wcss"] = best_wcss;
        out.scalars["silhouette"] = sil;
        out.scalars["between_ss_pct"] = bss_pct;
        out.scalars["k"] = static_cast<double>(K);
        out.tables.push_back(std::move(ct));
        out.tables.push_back(std::move(sm));
        out.plots.push_back(std::move(pl));
        out.saveable_columns.push_back(make_saved_numeric("cluster", "KMEANS_ID", m.max_rows, m.rows, assign_dbl));
        out.analysis_summary = out.title + ": Silhouette = " + fmt_num(sil, 3) +
                               ", WCSS = " + fmt_num(best_wcss, 4) + ", Between/Total SS = " + fmt_num(bss_pct, 2) + "%";
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 24. DISCRIM — Linear Discriminant Analysis (LDA)
// =============================================================================
class DiscrimProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("DISCRIM", "Discriminant Analysis (LDA)", "Relate/Classification Models/Discriminant Analysis",
                         "Fits Linear Discriminant Analysis with pooled covariance, group centroids, classification functions, confusion matrix, and accuracy.",
                         {"LDA", "discriminant", "classification", "canonical"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Group", "Classification Factor (Group)", InputKind::AnyColumn, true, "Class label", ""},
            {"X", "Predictor Variables", InputKind::NumericColumnList, true, "Numeric predictors", ""}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"centroids", "Group Means", OutputKind::Table, true, {}},
            {"functions", "Linear Classification Functions", OutputKind::Table, true, {}},
            {"classification", "Classification Matrix", OutputKind::Table, true, {}},
            {"lda_plot", "Discriminant Projection", OutputKind::Plot, true, {}}
        };
    }
    std::vector<SaveItemSpec> save_items() const override {
        return {{"predicted_group", "Predicted Group", "LDA_CLASS", "Predicted class"}};
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto cxy_res = extract_class_xy(db, req, "Group", req.input_list("X"), 6);
        if (!cxy_res) return cxy_res.error();
        const auto& cxy = cxy_res.value();
        const Eigen::Index n = cxy.X.rows();
        const Eigen::Index p = cxy.X.cols();
        const size_t G = cxy.classes.size();
        if (G < 2) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "DISCRIM requires at least 2 groups.");
        }

        // Group means and pooled within-group covariance
        Eigen::MatrixXd means = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(G), p);
        std::vector<int> counts(G, 0);
        for (Eigen::Index i = 0; i < n; ++i) {
            const int g = cxy.y_idx[static_cast<size_t>(i)];
            means.row(g) += cxy.X.row(i);
            counts[static_cast<size_t>(g)]++;
        }
        for (size_t g = 0; g < G; ++g) {
            if (counts[g] > 0) means.row(static_cast<Eigen::Index>(g)) /= static_cast<double>(counts[g]);
        }
        Eigen::MatrixXd W = Eigen::MatrixXd::Zero(p, p);
        Eigen::MatrixXd B = Eigen::MatrixXd::Zero(p, p);
        Eigen::RowVectorXd grand = cxy.X.colwise().mean();
        for (Eigen::Index i = 0; i < n; ++i) {
            const int g = cxy.y_idx[static_cast<size_t>(i)];
            Eigen::VectorXd d = (cxy.X.row(i) - means.row(g)).transpose();
            W += d * d.transpose();
        }
        for (size_t g = 0; g < G; ++g) {
            Eigen::VectorXd d = (means.row(static_cast<Eigen::Index>(g)) - grand).transpose();
            B += static_cast<double>(counts[g]) * d * d.transpose();
        }
        Eigen::MatrixXd Sp = W / static_cast<double>(std::max<Eigen::Index>(1, n - static_cast<Eigen::Index>(G)));
        Sp.diagonal().array() += 1e-8 * std::max(1.0, Sp.diagonal().mean());
        Eigen::MatrixXd Sp_inv = pseudoinverse(Sp, 1e-10);

        // Linear classification function: score_g(x) = mu_g' Sp^-1 x - 0.5 mu_g' Sp^-1 mu_g + ln(prior_g)
        Eigen::MatrixXd coef(p, static_cast<Eigen::Index>(G));
        Eigen::VectorXd const_t(static_cast<Eigen::Index>(G));
        for (size_t g = 0; g < G; ++g) {
            const double prior = std::max(static_cast<double>(counts[g]) / static_cast<double>(n), 1e-6);
            Eigen::VectorXd mu = means.row(static_cast<Eigen::Index>(g)).transpose();
            coef.col(static_cast<Eigen::Index>(g)) = Sp_inv * mu;
            const_t(static_cast<Eigen::Index>(g)) = -0.5 * mu.dot(coef.col(static_cast<Eigen::Index>(g))) + std::log(prior);
        }

        std::vector<int> y_pred(static_cast<size_t>(n), 0);
        std::vector<std::string> pred_lbl(static_cast<size_t>(n));
        for (Eigen::Index i = 0; i < n; ++i) {
            Eigen::VectorXd sc = coef.transpose() * cxy.X.row(i).transpose() + const_t;
            Eigen::Index best_g = 0;
            sc.maxCoeff(&best_g);
            y_pred[static_cast<size_t>(i)] = static_cast<int>(best_g);
            pred_lbl[static_cast<size_t>(i)] = cxy.classes[static_cast<size_t>(best_g)];
        }
        double acc = 0.0;
        TableOutput cm = make_confusion_table("classification", "Classification Matrix (Resubstitution)",
                                              cxy.classes, cxy.y_idx, y_pred, acc);

        TableOutput mu_t;
        mu_t.key = "centroids";
        mu_t.title = "Group Means";
        mu_t.headers.push_back("Group");
        mu_t.headers.push_back("Count");
        for (const auto& nm : cxy.x_names) mu_t.headers.push_back(nm);
        for (size_t g = 0; g < G; ++g) {
            std::vector<CellValue> row = {cxy.classes[g], static_cast<int64_t>(counts[g])};
            for (Eigen::Index j = 0; j < p; ++j) row.push_back(means(static_cast<Eigen::Index>(g), j));
            mu_t.rows.push_back(std::move(row));
        }

        TableOutput fn_t;
        fn_t.key = "functions";
        fn_t.title = "Fisher Linear Classification Functions";
        fn_t.headers.push_back("Variable");
        for (const auto& cl : cxy.classes) fn_t.headers.push_back(cl);
        for (Eigen::Index j = 0; j < p; ++j) {
            std::vector<CellValue> row = {cxy.x_names[static_cast<size_t>(j)]};
            for (size_t g = 0; g < G; ++g) row.push_back(coef(j, static_cast<Eigen::Index>(g)));
            fn_t.rows.push_back(std::move(row));
        }
        {
            std::vector<CellValue> row = {"CONSTANT"};
            for (size_t g = 0; g < G; ++g) row.push_back(const_t(static_cast<Eigen::Index>(g)));
            fn_t.rows.push_back(std::move(row));
        }

        // Canonical projection via symmetric eigenproblem on Sp_inv^1/2 B Sp_inv^1/2
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> sp_es(Sp_inv);
        Eigen::VectorXd s_sqrt = sp_es.eigenvalues().cwiseMax(0.0).cwiseSqrt();
        Eigen::MatrixXd Sp_isqrt = sp_es.eigenvectors() * s_sqrt.asDiagonal() * sp_es.eigenvectors().transpose();
        Eigen::MatrixXd M = Sp_isqrt * B * Sp_isqrt;
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> m_es(M);
        Eigen::MatrixXd V = Sp_isqrt * m_es.eigenvectors().rowwise().reverse();
        Eigen::MatrixXd Z = (cxy.X.rowwise() - grand) * V;

        PlotSpec pl;
        pl.key = "lda_plot";
        pl.title = "Linear Discriminant Projection";
        pl.kind = PlotKind::Scatter;
        pl.x_label = "LD1";
        pl.y_label = (p >= 2) ? "LD2" : "Index";
        for (size_t g = 0; g < G; ++g) {
            PlotSeries gs;
            gs.name = cxy.classes[g];
            gs.kind = PlotKind::Scatter;
            for (Eigen::Index i = 0; i < n; ++i) {
                if (cxy.y_idx[static_cast<size_t>(i)] == static_cast<int>(g)) {
                    gs.x.push_back(Z(i, 0));
                    gs.y.push_back(p >= 2 ? Z(i, 1) : static_cast<double>(i));
                }
            }
            pl.series.push_back(std::move(gs));
        }

        ProcedureOutput out;
        out.procedure_id = "DISCRIM";
        out.title = "Linear Discriminant Analysis — " + cxy.y_name;
        out.scalars["accuracy"] = acc;
        out.scalars["n_groups"] = static_cast<double>(G);
        out.tables.push_back(std::move(mu_t));
        out.tables.push_back(std::move(fn_t));
        out.tables.push_back(std::move(cm));
        out.plots.push_back(std::move(pl));
        out.saveable_columns.push_back(make_saved_text("predicted_group", "LDA_CLASS", cxy.max_rows, cxy.rows, pred_lbl));
        out.analysis_summary = out.title + ": Classification Accuracy = " + fmt_num(100.0 * acc, 3) + "%";
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 25. CANONICAL — Canonical Correlation Analysis
// =============================================================================
class CanonicalProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("CANONICAL", "Canonical Correlation Analysis", "Relate/Multivariate Methods/Canonical Correlations",
                         "Computes canonical correlations between two variable sets X and Y using whitened SVD and Bartlett's Wilks' Lambda test.",
                         {"canonical", "CCA", "wilks lambda", "multivariate"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Set1", "First Variable Set (X)", InputKind::NumericColumnList, true, "Variables in set 1", ""},
            {"Set2", "Second Variable Set (Y)", InputKind::NumericColumnList, true, "Variables in set 2", ""}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"correlations", "Canonical Correlations & Wilks' Lambda", OutputKind::Table, true, {}},
            {"coef_x", "Coefficients for Set 1 (X)", OutputKind::Table, true, {}},
            {"coef_y", "Coefficients for Set 2 (Y)", OutputKind::Table, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        const auto x_names = req.input_list("Set1");
        const auto y_names = req.input_list("Set2");
        if (x_names.empty() || y_names.empty()) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "CANONICAL requires both Set1 and Set2 columns.");
        }
        std::vector<std::string> all = x_names;
        all.insert(all.end(), y_names.begin(), y_names.end());
        auto mres = extract_matrix(db, req, all, all.size() + 3);
        if (!mres) return mres.error();
        const auto& m = mres.value();
        const Eigen::Index n = m.X.rows();
        const Eigen::Index px = static_cast<Eigen::Index>(x_names.size());
        const Eigen::Index py = static_cast<Eigen::Index>(y_names.size());

        const Standardization sx = standardize_matrix(m.X.leftCols(px));
        const Standardization sy = standardize_matrix(m.X.rightCols(py));
        const double df_n = static_cast<double>(std::max<Eigen::Index>(1, n - 1));
        Eigen::MatrixXd Sxx = (sx.Z.transpose() * sx.Z) / df_n;
        Eigen::MatrixXd Syy = (sy.Z.transpose() * sy.Z) / df_n;
        Eigen::MatrixXd Sxy = (sx.Z.transpose() * sy.Z) / df_n;

        auto inv_sqrt = [](const Eigen::MatrixXd& A) -> Eigen::MatrixXd {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(A);
            Eigen::VectorXd ev = es.eigenvalues().cwiseMax(1e-10).cwiseSqrt().cwiseInverse();
            return es.eigenvectors() * ev.asDiagonal() * es.eigenvectors().transpose();
        };
        Eigen::MatrixXd Sxx_is = inv_sqrt(Sxx);
        Eigen::MatrixXd Syy_is = inv_sqrt(Syy);
        Eigen::MatrixXd K = Sxx_is * Sxy * Syy_is;
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(K, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const Eigen::VectorXd r = svd.singularValues().cwiseMin(1.0).cwiseMax(0.0);
        const Eigen::Index nc = r.size();

        Eigen::MatrixXd A = Sxx_is * svd.matrixU();
        Eigen::MatrixXd B = Syy_is * svd.matrixV();

        TableOutput ct;
        ct.key = "correlations";
        ct.title = "Canonical Correlations";
        ct.headers = {"Number", "Eigenvalue (r²)", "Canonical Corr (r)", "Wilks' Lambda", "Chi-Square", "Df", "P-Value"};
        for (Eigen::Index k = 0; k < nc; ++k) {
            double lam = 1.0;
            for (Eigen::Index j = k; j < nc; ++j) lam *= std::max(1e-12, 1.0 - r(j) * r(j));
            const double bart = -(static_cast<double>(n - 1) - 0.5 * static_cast<double>(px + py + 1)) * safe_log(lam);
            const double df = static_cast<double>((px - k) * (py - k));
            ct.rows.push_back({static_cast<int64_t>(k + 1), r(k) * r(k), r(k), lam, bart, static_cast<int64_t>(df), upper_chi2_p(bart, df)});
        }

        auto make_coef_t = [&](const std::string& key, const std::string& title,
                               const std::vector<std::string>& names, const Eigen::MatrixXd& C) {
            TableOutput t;
            t.key = key;
            t.title = title;
            t.headers.push_back("Variable");
            for (Eigen::Index k = 0; k < nc; ++k) t.headers.push_back("CV" + std::to_string(k + 1));
            for (size_t i = 0; i < names.size(); ++i) {
                std::vector<CellValue> row = {names[i]};
                for (Eigen::Index k = 0; k < nc; ++k) row.push_back(C(static_cast<Eigen::Index>(i), k));
                t.rows.push_back(std::move(row));
            }
            return t;
        };

        ProcedureOutput out;
        out.procedure_id = "CANONICAL";
        out.title = "Canonical Correlation Analysis";
        out.scalars["canonical_r1"] = nc > 0 ? r(0) : 0.0;
        out.scalars["canonical_r1_sq"] = nc > 0 ? r(0) * r(0) : 0.0;
        out.tables.push_back(std::move(ct));
        out.tables.push_back(make_coef_t("coef_x", "Standardized Coefficients for Set 1", x_names, A));
        out.tables.push_back(make_coef_t("coef_y", "Standardized Coefficients for Set 2", y_names, B));
        out.analysis_summary = out.title + ": First canonical correlation r1 = " + fmt_num(nc > 0 ? r(0) : 0.0, 4);
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 26. CORRESP — Correspondence Analysis (2-way Contingency Table)
// =============================================================================
class CorrespProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("CORRESP", "Correspondence Analysis", "Relate/Multivariate Methods/Correspondence Analysis",
                         "SVD decomposition of standardized residuals from a 2-way contingency table yielding inertia, singular values, and row/column map coordinates.",
                         {"correspondence", "contingency", "inertia", "SVD"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"RowVar", "Row Variable", InputKind::AnyColumn, true, "Categorical row variable", ""},
            {"ColVar", "Column Variable", InputKind::AnyColumn, true, "Categorical column variable", ""}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"inertia", "Inertia & Chi-Square Decomposition", OutputKind::Table, true, {}},
            {"row_coords", "Row Coordinates", OutputKind::Table, true, {}},
            {"col_coords", "Column Coordinates", OutputKind::Table, true, {}},
            {"map_plot", "Correspondence Map (Dim 1 vs Dim 2)", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto cr = get_col(db, req.input_str("RowVar"), "RowVar");
        auto cc = get_col(db, req.input_str("ColVar"), "ColVar");
        if (!cr) return cr.error();
        if (!cc) return cc.error();
        const size_t nrows = std::min(cr.value()->size(), cc.value()->size());
        std::set<std::string> rset, cset;
        std::vector<std::pair<std::string, std::string>> pairs;
        for (size_t i = 0; i < nrows; ++i) {
            if (req.is_row_excluded(i)) continue;
            if (cr.value()->is_missing(i) || cc.value()->is_missing(i)) continue;
            std::string rv = cr.value()->as_string(i);
            std::string cv = cc.value()->as_string(i);
            rset.insert(rv);
            cset.insert(cv);
            pairs.emplace_back(std::move(rv), std::move(cv));
        }
        std::vector<std::string> rlbls(rset.begin(), rset.end());
        std::vector<std::string> clbls(cset.begin(), cset.end());
        const Eigen::Index R = static_cast<Eigen::Index>(rlbls.size());
        const Eigen::Index C = static_cast<Eigen::Index>(clbls.size());
        if (R < 2 || C < 2 || pairs.empty()) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "CORRESP requires at least a 2x2 contingency table.");
        }
        std::unordered_map<std::string, Eigen::Index> rm, cm;
        for (Eigen::Index i = 0; i < R; ++i) rm[rlbls[static_cast<size_t>(i)]] = i;
        for (Eigen::Index j = 0; j < C; ++j) cm[clbls[static_cast<size_t>(j)]] = j;

        Eigen::MatrixXd N = Eigen::MatrixXd::Zero(R, C);
        for (const auto& [rv, cv] : pairs) N(rm[rv], cm[cv]) += 1.0;
        const double total = N.sum();
        Eigen::MatrixXd P = N / total;
        Eigen::VectorXd r_mass = P.rowwise().sum();
        Eigen::VectorXd c_mass = P.colwise().sum();
        Eigen::VectorXd dr_is = r_mass.cwiseMax(1e-12).cwiseSqrt().cwiseInverse();
        Eigen::VectorXd dc_is = c_mass.cwiseMax(1e-12).cwiseSqrt().cwiseInverse();
        Eigen::MatrixXd S = dr_is.asDiagonal() * (P - r_mass * c_mass.transpose()) * dc_is.asDiagonal();

        Eigen::JacobiSVD<Eigen::MatrixXd> svd(S, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const Eigen::VectorXd sv = svd.singularValues();
        const Eigen::Index ndim = std::max<Eigen::Index>(1, std::min(R, C) - 1);
        const Eigen::VectorXd inert = sv.head(ndim).array().square().matrix();
        const double tot_inert = std::max(inert.sum(), 1e-15);

        Eigen::MatrixXd rcoord = dr_is.asDiagonal() * svd.matrixU().leftCols(ndim) * sv.head(ndim).asDiagonal();
        Eigen::MatrixXd ccoord = dc_is.asDiagonal() * svd.matrixV().leftCols(ndim) * sv.head(ndim).asDiagonal();

        TableOutput it;
        it.key = "inertia";
        it.title = "Inertia and Chi-Square Decomposition";
        it.headers = {"Dimension", "Singular Value", "Inertia", "Chi-Square", "% Inertia", "Cumulative %"};
        double cum = 0.0;
        for (Eigen::Index d = 0; d < ndim; ++d) {
            const double pct = 100.0 * inert(d) / tot_inert;
            cum += pct;
            it.rows.push_back({static_cast<int64_t>(d + 1), sv(d), inert(d), inert(d) * total, pct, cum});
        }

        auto make_coord_t = [&](const std::string& key, const std::string& title,
                                const std::vector<std::string>& lbls, const Eigen::VectorXd& mass,
                                const Eigen::MatrixXd& coords) {
            TableOutput t;
            t.key = key;
            t.title = title;
            t.headers = {"Label", "Mass"};
            for (Eigen::Index d = 0; d < std::min<Eigen::Index>(ndim, 3); ++d) t.headers.push_back("Dim " + std::to_string(d + 1));
            for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(lbls.size()); ++i) {
                std::vector<CellValue> row = {lbls[static_cast<size_t>(i)], mass(i)};
                for (Eigen::Index d = 0; d < std::min<Eigen::Index>(ndim, 3); ++d) row.push_back(coords(i, d));
                t.rows.push_back(std::move(row));
            }
            return t;
        };

        PlotSpec mp;
        mp.key = "map_plot";
        mp.title = "Correspondence Map";
        mp.kind = PlotKind::Scatter;
        mp.x_label = "Dimension 1";
        mp.y_label = (ndim >= 2) ? "Dimension 2" : "0";
        PlotSeries rs, cs;
        rs.name = cr.value()->name;
        rs.kind = PlotKind::Scatter;
        for (Eigen::Index i = 0; i < R; ++i) {
            rs.x.push_back(rcoord(i, 0));
            rs.y.push_back(ndim >= 2 ? rcoord(i, 1) : 0.0);
            rs.labels.push_back(rlbls[static_cast<size_t>(i)]);
        }
        cs.name = cc.value()->name;
        cs.kind = PlotKind::Scatter;
        for (Eigen::Index j = 0; j < C; ++j) {
            cs.x.push_back(ccoord(j, 0));
            cs.y.push_back(ndim >= 2 ? ccoord(j, 1) : 0.0);
            cs.labels.push_back(clbls[static_cast<size_t>(j)]);
        }
        mp.series.push_back(std::move(rs));
        mp.series.push_back(std::move(cs));
        mp.ref_lines.push_back({true, 0.0, "", "#9CA3AF", "dot"});
        mp.ref_lines.push_back({false, 0.0, "", "#9CA3AF", "dot"});

        ProcedureOutput out;
        out.procedure_id = "CORRESP";
        out.title = "Correspondence Analysis — " + cr.value()->name + " x " + cc.value()->name;
        out.scalars["total_inertia"] = tot_inert;
        out.scalars["chi2"] = tot_inert * total;
        out.scalars["dim1_pct"] = 100.0 * inert(0) / tot_inert;
        out.tables.push_back(std::move(it));
        out.tables.push_back(make_coord_t("row_coords", "Row Coordinates", rlbls, r_mass, rcoord));
        out.tables.push_back(make_coord_t("col_coords", "Column Coordinates", clbls, c_mass, ccoord));
        out.plots.push_back(std::move(mp));
        out.analysis_summary = out.title + ": Total Inertia = " + fmt_num(tot_inert, 4) +
                               ", Chi² = " + fmt_num(tot_inert * total, 3);
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 27. MCORRESP — Multiple Correspondence Analysis (Indicator Matrix SVD)
// =============================================================================
class McorrespProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("MCORRESP", "Multiple Correspondence Analysis", "Relate/Multivariate Methods/Multiple Correspondence",
                         "Performs Multiple Correspondence Analysis on Q >= 2 categorical variables via SVD of the standardized indicator matrix.",
                         {"MCA", "multiple correspondence", "categorical", "SVD"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Variables", "Categorical Variables", InputKind::AnyColumnList, true, "Two or more categorical columns", ""}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"inertia", "Inertia & Eigenvalues", OutputKind::Table, true, {}},
            {"categories", "Category Coordinates", OutputKind::Table, true, {}},
            {"map_plot", "MCA Category Map", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        const auto names = req.input_list("Variables");
        if (names.size() < 2) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "MCORRESP requires at least 2 categorical columns.");
        }
        std::vector<const st::model::Column*> cols;
        size_t nrows = std::numeric_limits<size_t>::max();
        for (const auto& nm : names) {
            auto c = get_col(db, nm, "Variables");
            if (!c) return c.error();
            cols.push_back(c.value());
            nrows = std::min(nrows, c.value()->size());
        }
        std::vector<std::vector<std::string>> rows_data;
        for (size_t r = 0; r < nrows; ++r) {
            if (req.is_row_excluded(r)) continue;
            bool ok = true;
            std::vector<std::string> rec;
            for (const auto* c : cols) {
                if (c->is_missing(r)) { ok = false; break; }
                rec.push_back(c->as_string(r));
            }
            if (ok) rows_data.push_back(std::move(rec));
        }
        if (rows_data.size() < 4) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "MCORRESP needs at least 4 complete rows.");
        }
        // Build indicator matrix Z
        std::vector<std::string> cat_labels;
        std::vector<std::unordered_map<std::string, Eigen::Index>> maps(cols.size());
        Eigen::Index total_cats = 0;
        for (size_t q = 0; q < cols.size(); ++q) {
            std::set<std::string> uniq;
            for (const auto& rec : rows_data) uniq.insert(rec[q]);
            for (const auto& u : uniq) {
                maps[q][u] = total_cats++;
                cat_labels.push_back(cols[q]->name + ":" + u);
            }
        }
        const Eigen::Index n = static_cast<Eigen::Index>(rows_data.size());
        Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(n, total_cats);
        for (Eigen::Index i = 0; i < n; ++i) {
            for (size_t q = 0; q < cols.size(); ++q) {
                Z(i, maps[q][rows_data[static_cast<size_t>(i)][q]]) = 1.0;
            }
        }
        const double Q = static_cast<double>(cols.size());
        Eigen::MatrixXd P = Z / (static_cast<double>(n) * Q);
        Eigen::VectorXd r_mass = P.rowwise().sum();
        Eigen::VectorXd c_mass = P.colwise().sum();
        Eigen::VectorXd dr = r_mass.cwiseMax(1e-12).cwiseSqrt().cwiseInverse();
        Eigen::VectorXd dc = c_mass.cwiseMax(1e-12).cwiseSqrt().cwiseInverse();
        Eigen::MatrixXd S = dr.asDiagonal() * (P - r_mass * c_mass.transpose()) * dc.asDiagonal();
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(S, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const Eigen::Index ndim = std::max<Eigen::Index>(1, std::min<Eigen::Index>(5, total_cats - static_cast<Eigen::Index>(Q)));
        Eigen::VectorXd ev = svd.singularValues().head(ndim).array().square().matrix();
        const double tot_inert = std::max(ev.sum(), 1e-15);
        Eigen::MatrixXd ccoord = dc.asDiagonal() * svd.matrixV().leftCols(ndim) * svd.singularValues().head(ndim).asDiagonal();

        TableOutput it;
        it.key = "inertia";
        it.title = "MCA Eigenvalues & Inertia";
        it.headers = {"Dimension", "Singular Value", "Principal Inertia", "% Inertia", "Cumulative %"};
        double cum = 0.0;
        for (Eigen::Index d = 0; d < ndim; ++d) {
            const double pct = 100.0 * ev(d) / tot_inert;
            cum += pct;
            it.rows.push_back({static_cast<int64_t>(d + 1), svd.singularValues()(d), ev(d), pct, cum});
        }
        TableOutput ct;
        ct.key = "categories";
        ct.title = "Category Coordinates";
        ct.headers = {"Category", "Mass", "Dim 1", "Dim 2"};
        PlotSpec mp;
        mp.key = "map_plot";
        mp.title = "MCA Category Map";
        mp.kind = PlotKind::Scatter;
        mp.x_label = "Dim 1";
        mp.y_label = "Dim 2";
        PlotSeries s;
        s.name = "Categories";
        s.kind = PlotKind::Scatter;
        for (Eigen::Index j = 0; j < total_cats; ++j) {
            const double d1 = ccoord(j, 0);
            const double d2 = (ndim >= 2) ? ccoord(j, 1) : 0.0;
            ct.rows.push_back({cat_labels[static_cast<size_t>(j)], c_mass(j), d1, d2});
            s.x.push_back(d1);
            s.y.push_back(d2);
            s.labels.push_back(cat_labels[static_cast<size_t>(j)]);
        }
        mp.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = "MCORRESP";
        out.title = "Multiple Correspondence Analysis";
        out.scalars["total_inertia"] = tot_inert;
        out.scalars["dim1_pct"] = 100.0 * ev(0) / tot_inert;
        out.tables.push_back(std::move(it));
        out.tables.push_back(std::move(ct));
        out.plots.push_back(std::move(mp));
        out.analysis_summary = out.title + ": " + std::to_string(total_cats) + " categories, Total Inertia = " + fmt_num(tot_inert, 4);
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 28. MDS — Classical Multidimensional Scaling (Torgerson PCoA)
// =============================================================================
class MdsProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("MDS", "Multidimensional Scaling", "Relate/Multivariate Methods/Multidimensional Scaling",
                         "Classical Torgerson MDS / PCoA embedding of Euclidean or Manhattan pairwise distances with Kruskal stress and 2D map.",
                         {"MDS", "PCoA", "stress", "embedding"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Variables", "Data Variables", InputKind::NumericColumnList, true, "Numeric variables", ""}};
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"dimensions", "Target Dimensions", OptionKind::Int, 2, 2, 5, true, {}, "Embedding dimensions"},
            {"metric", "Distance Metric", OptionKind::Enum, "euclidean", 0, 0, false, {"euclidean", "manhattan"}, "Distance metric"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"eigenvalues", "MDS Eigenvalues", OutputKind::Table, true, {}},
            {"coordinates", "MDS Coordinates", OutputKind::Table, true, {}},
            {"mds_plot", "2D MDS Configuration", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto mres = extract_matrix(db, req, req.input_list("Variables"), 4);
        if (!mres) return mres.error();
        const auto& m = mres.value();
        const Eigen::Index n = m.X.rows();
        const int dim = std::clamp(req.option_int("dimensions", 2), 2, std::min(5, static_cast<int>(n) - 1));
        const std::string metric = to_lower_str(req.option_str("metric", "euclidean"));

        Eigen::MatrixXd D = Eigen::MatrixXd::Zero(n, n);
        for (Eigen::Index i = 0; i < n; ++i) {
            for (Eigen::Index j = i + 1; j < n; ++j) {
                Eigen::VectorXd dvec = (m.X.row(i) - m.X.row(j)).transpose();
                const double d = (metric == "manhattan") ? dvec.cwiseAbs().sum() : dvec.norm();
                D(i, j) = D(j, i) = d;
            }
        }
        // Double centering: B = -0.5 * H * D^2 * H
        Eigen::MatrixXd D2 = D.array().square().matrix();
        Eigen::MatrixXd H = Eigen::MatrixXd::Identity(n, n) - Eigen::MatrixXd::Constant(n, n, 1.0 / static_cast<double>(n));
        Eigen::MatrixXd B = -0.5 * H * D2 * H;

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(B);
        Eigen::VectorXd evals = es.eigenvalues().reverse();
        Eigen::MatrixXd evecs = es.eigenvectors().rowwise().reverse();
        double pos_sum = 0.0;
        for (Eigen::Index j = 0; j < n; ++j) if (evals(j) > 0.0) pos_sum += evals(j);
        pos_sum = std::max(pos_sum, 1e-15);

        Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(n, dim);
        for (int d = 0; d < dim; ++d) {
            coords.col(d) = evecs.col(d) * std::sqrt(std::max(0.0, evals(d)));
        }

        // Kruskal's Stress-1
        double num = 0.0, den = 0.0;
        for (Eigen::Index i = 0; i < n; ++i) {
            for (Eigen::Index j = i + 1; j < n; ++j) {
                const double dhat = (coords.row(i) - coords.row(j)).norm();
                const double diff = D(i, j) - dhat;
                num += diff * diff;
                den += D(i, j) * D(i, j);
            }
        }
        const double stress = (den > 1e-15) ? std::sqrt(num / den) : 0.0;

        TableOutput et;
        et.key = "eigenvalues";
        et.title = "Classical MDS Eigenvalues";
        et.headers = {"Dimension", "Eigenvalue", "% Positive Variance"};
        for (int d = 0; d < dim; ++d) {
            et.rows.push_back({static_cast<int64_t>(d + 1), evals(d), 100.0 * std::max(0.0, evals(d)) / pos_sum});
        }

        TableOutput ct;
        ct.key = "coordinates";
        ct.title = "MDS Configuration Coordinates (First 50)";
        ct.headers.push_back("Row");
        for (int d = 0; d < dim; ++d) ct.headers.push_back("Dim " + std::to_string(d + 1));
        for (Eigen::Index i = 0; i < std::min<Eigen::Index>(n, 50); ++i) {
            std::vector<CellValue> row = {static_cast<int64_t>(m.rows[static_cast<size_t>(i)] + 1)};
            for (int d = 0; d < dim; ++d) row.push_back(coords(i, d));
            ct.rows.push_back(std::move(row));
        }

        PlotSpec pl;
        pl.key = "mds_plot";
        pl.title = "MDS 2D Map (Stress = " + fmt_num(stress, 4) + ")";
        pl.kind = PlotKind::Scatter;
        pl.x_label = "Dimension 1";
        pl.y_label = "Dimension 2";
        PlotSeries s;
        s.name = "Observations";
        s.kind = PlotKind::Scatter;
        s.x = eigen_to_vec(coords.col(0));
        s.y = eigen_to_vec(coords.col(1));
        pl.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = "MDS";
        out.title = "Multidimensional Scaling (Torgerson PCoA)";
        out.scalars["stress"] = stress;
        out.scalars["eigenvalue_1"] = evals(0);
        out.scalars["eigenvalue_2"] = evals(1);
        out.tables.push_back(std::move(et));
        out.tables.push_back(std::move(ct));
        out.plots.push_back(std::move(pl));
        out.analysis_summary = out.title + ": Kruskal Stress-1 = " + fmt_num(stress, 4);
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 29. MVNORM — Multivariate Normality Test (Mardia's Skewness & Kurtosis)
// =============================================================================
class MvnormProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("MVNORM", "Multivariate Normality Test", "Relate/Multivariate Methods/Multivariate Normality",
                         "Tests multivariate normality using Mardia's skewness and kurtosis tests with Mahalanobis D² chi-square Q-Q plot.",
                         {"multivariate normality", "mardia", "mahalanobis", "QQ"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Variables", "Data Variables", InputKind::NumericColumnList, true, "Numeric variables", ""}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"tests", "Mardia's Multivariate Normality Tests", OutputKind::Table, true, {}},
            {"qq_plot", "Mahalanobis D² Chi-Square Q-Q Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto mres = extract_matrix(db, req, req.input_list("Variables"), 6);
        if (!mres) return mres.error();
        const auto& m = mres.value();
        const Eigen::Index n = m.X.rows();
        const Eigen::Index p = m.X.cols();
        const double nd = static_cast<double>(n);
        const double pd = static_cast<double>(p);

        Eigen::MatrixXd Xc = m.X.rowwise() - m.X.colwise().mean();
        Eigen::MatrixXd S = (Xc.transpose() * Xc) / nd; // MLE covariance for Mardia
        Eigen::MatrixXd Sinv = pseudoinverse(S, 1e-10);
        Eigen::MatrixXd G = Xc * Sinv * Xc.transpose(); // n x n Mahalanobis inner products

        // Mardia's b1,p (skewness) and b2,p (kurtosis)
        const double b1p = G.array().cube().sum() / (nd * nd);
        Eigen::VectorXd d2 = G.diagonal().cwiseMax(0.0);
        const double b2p = d2.array().square().sum() / nd;

        const double skew_stat = (nd / 6.0) * b1p;
        const double skew_df = pd * (pd + 1.0) * (pd + 2.0) / 6.0;
        const double skew_p = upper_chi2_p(skew_stat, skew_df);

        const double kurt_z = (b2p - pd * (pd + 2.0)) / std::sqrt(8.0 * pd * (pd + 2.0) / nd);
        const double kurt_p = two_sided_z_p(kurt_z);

        TableOutput tt;
        tt.key = "tests";
        tt.title = "Mardia's Tests of Multivariate Normality";
        tt.headers = {"Test", "Coefficient", "Statistic", "Df", "P-Value"};
        tt.rows.push_back({"Mardia Skewness (b1,p)", b1p, skew_stat, static_cast<int64_t>(skew_df), skew_p});
        tt.rows.push_back({"Mardia Kurtosis (b2,p)", b2p, kurt_z, std::monostate{}, kurt_p});

        // Chi-square Q-Q plot
        std::vector<double> d2_sorted = eigen_to_vec(d2);
        std::sort(d2_sorted.begin(), d2_sorted.end());
        std::vector<double> theo(static_cast<size_t>(n));
        for (Eigen::Index i = 0; i < n; ++i) {
            const double q = (static_cast<double>(i) + 0.5) / nd;
            theo[static_cast<size_t>(i)] = chi2_quantile(q, pd);
        }

        PlotSpec qq;
        qq.key = "qq_plot";
        qq.title = "Chi-Square Q-Q Plot of Squared Mahalanobis Distances";
        qq.kind = PlotKind::QuantilePlot;
        qq.x_label = "Theoretical Chi²(" + std::to_string(p) + ") Quantiles";
        qq.y_label = "Ordered Mahalanobis D²";
        PlotSeries pts;
        pts.name = "Observations";
        pts.kind = PlotKind::Scatter;
        pts.x = theo;
        pts.y = d2_sorted;
        const double mx = std::max(theo.back(), d2_sorted.back());
        PlotSeries ref;
        ref.name = "y = x";
        ref.kind = PlotKind::Line;
        ref.x = {0.0, mx};
        ref.y = {0.0, mx};
        ref.show_line = true;
        ref.show_markers = false;
        ref.line_style = "dash";
        qq.series.push_back(std::move(pts));
        qq.series.push_back(std::move(ref));

        ProcedureOutput out;
        out.procedure_id = "MVNORM";
        out.title = "Multivariate Normality Test";
        out.scalars["mardia_skewness"] = b1p;
        out.scalars["skewness_pvalue"] = skew_p;
        out.scalars["mardia_kurtosis"] = b2p;
        out.scalars["kurtosis_pvalue"] = kurt_p;
        out.alert_status = (skew_p < 0.05 || kurt_p < 0.05) ? "warning" : "ok";
        out.tables.push_back(std::move(tt));
        out.plots.push_back(std::move(qq));
        out.analysis_summary = out.title + ": Skewness p = " + fmt_num(skew_p, 4) +
                               ", Kurtosis p = " + fmt_num(kurt_p, 4);
        job.report_progress(1.0, "Done");
        return out;
    }
};

}  // namespace

void register_multivar_procedures(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<PcaProcedure>());
    registry.register_procedure(std::make_shared<FactorProcedure>());
    registry.register_procedure(std::make_shared<ClusterProcedure>());
    registry.register_procedure(std::make_shared<KmeansProcedure>());
    registry.register_procedure(std::make_shared<DiscrimProcedure>());
    registry.register_procedure(std::make_shared<CanonicalProcedure>());
    registry.register_procedure(std::make_shared<CorrespProcedure>());
    registry.register_procedure(std::make_shared<McorrespProcedure>());
    registry.register_procedure(std::make_shared<MdsProcedure>());
    registry.register_procedure(std::make_shared<MvnormProcedure>());
}

}  // namespace st::proc::relate
