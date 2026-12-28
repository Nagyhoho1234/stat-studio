// =============================================================================
//  relate_ml_text.cpp — 5 Machine Learning & Text Mining procedures
//  (CART, FOREST, SVM, NNCLASS, TEXTMINING)
// =============================================================================

#include "relate_common.hpp"

#include <memory>
#include <unordered_set>

namespace st::proc::relate {

using namespace st::engine;
using namespace st::math;

namespace {

// -----------------------------------------------------------------------------
// Shared CART Decision Tree engine (supports classification & regression)
// -----------------------------------------------------------------------------
struct TreeNode {
    bool is_leaf{true};
    int feature{-1};
    double threshold{0.0};
    int left{-1};
    int right{-1};
    int pred_class{0};
    double pred_value{0.0};
    size_t n_samples{0};
    double impurity{0.0};
};

struct DecisionTree {
    bool classification{true};
    int n_classes{2};
    std::vector<TreeNode> nodes;
    std::vector<double> importances;

    double gini(const std::vector<int>& counts, size_t n) const {
        if (n == 0) return 0.0;
        double sum_p2 = 0.0;
        const double nd = static_cast<double>(n);
        for (int c : counts) {
            const double p = static_cast<double>(c) / nd;
            sum_p2 += p * p;
        }
        return 1.0 - sum_p2;
    }

    int build_class(const Eigen::MatrixXd& X, const std::vector<int>& y,
                    const std::vector<size_t>& idx, int depth, int max_depth,
                    size_t min_leaf, int max_features, std::mt19937_64& rng) {
        const int node_id = static_cast<int>(nodes.size());
        nodes.emplace_back();
        TreeNode& nd = nodes[static_cast<size_t>(node_id)];
        nd.n_samples = idx.size();

        std::vector<int> counts(static_cast<size_t>(n_classes), 0);
        for (size_t i : idx) counts[static_cast<size_t>(y[i])]++;
        int best_c = 0;
        for (int c = 1; c < n_classes; ++c) {
            if (counts[static_cast<size_t>(c)] > counts[static_cast<size_t>(best_c)]) best_c = c;
        }
        nd.pred_class = best_c;
        nd.impurity = gini(counts, idx.size());

        if (depth >= max_depth || idx.size() < 2 * min_leaf || nd.impurity <= 1e-12) {
            return node_id;
        }

        const int p = static_cast<int>(X.cols());
        std::vector<int> feats(static_cast<size_t>(p));
        std::iota(feats.begin(), feats.end(), 0);
        if (max_features > 0 && max_features < p) {
            std::shuffle(feats.begin(), feats.end(), rng);
            feats.resize(static_cast<size_t>(max_features));
        }

        double best_gain = 0.0;
        int best_f = -1;
        double best_thr = 0.0;
        const double parent_imp = nd.impurity;
        const double n_tot = static_cast<double>(idx.size());

        for (int f : feats) {
            std::vector<size_t> order = idx;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return X(static_cast<Eigen::Index>(a), f) < X(static_cast<Eigen::Index>(b), f);
            });
            std::vector<int> lc(static_cast<size_t>(n_classes), 0);
            std::vector<int> rc = counts;
            for (size_t i = 0; i + 1 < order.size(); ++i) {
                const int cls = y[order[i]];
                lc[static_cast<size_t>(cls)]++;
                rc[static_cast<size_t>(cls)]--;
                const size_t nl = i + 1;
                const size_t nr = order.size() - nl;
                if (nl < min_leaf || nr < min_leaf) continue;
                const double x1 = X(static_cast<Eigen::Index>(order[i]), f);
                const double x2 = X(static_cast<Eigen::Index>(order[i + 1]), f);
                if (std::abs(x2 - x1) <= 1e-12) continue;
                const double wimp = (static_cast<double>(nl) * gini(lc, nl) +
                                     static_cast<double>(nr) * gini(rc, nr)) / n_tot;
                const double gain = parent_imp - wimp;
                if (gain > best_gain) {
                    best_gain = gain;
                    best_f = f;
                    best_thr = 0.5 * (x1 + x2);
                }
            }
        }

        if (best_f < 0 || best_gain <= 1e-12) return node_id;

        std::vector<size_t> li, ri;
        for (size_t i : idx) {
            if (X(static_cast<Eigen::Index>(i), best_f) <= best_thr) li.push_back(i);
            else ri.push_back(i);
        }
        if (li.empty() || ri.empty()) return node_id;

        importances[static_cast<size_t>(best_f)] += best_gain * n_tot;
        const int left_id = build_class(X, y, li, depth + 1, max_depth, min_leaf, max_features, rng);
        const int right_id = build_class(X, y, ri, depth + 1, max_depth, min_leaf, max_features, rng);
        TreeNode& ref = nodes[static_cast<size_t>(node_id)];
        ref.is_leaf = false;
        ref.feature = best_f;
        ref.threshold = best_thr;
        ref.left = left_id;
        ref.right = right_id;
        return node_id;
    }

    int build_reg(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                  const std::vector<size_t>& idx, int depth, int max_depth,
                  size_t min_leaf, int max_features, std::mt19937_64& rng) {
        const int node_id = static_cast<int>(nodes.size());
        nodes.emplace_back();
        TreeNode& nd = nodes[static_cast<size_t>(node_id)];
        nd.n_samples = idx.size();

        double sum_y = 0.0, sum_y2 = 0.0;
        for (size_t i : idx) {
            const double v = y(static_cast<Eigen::Index>(i));
            sum_y += v;
            sum_y2 += v * v;
        }
        const double n_tot = static_cast<double>(idx.size());
        const double mean_y = sum_y / std::max(n_tot, 1.0);
        const double sse_tot = std::max(0.0, sum_y2 - sum_y * mean_y);
        nd.pred_value = mean_y;
        nd.impurity = sse_tot / std::max(n_tot, 1.0);

        if (depth >= max_depth || idx.size() < 2 * min_leaf || sse_tot <= 1e-12) {
            return node_id;
        }

        const int p = static_cast<int>(X.cols());
        std::vector<int> feats(static_cast<size_t>(p));
        std::iota(feats.begin(), feats.end(), 0);
        if (max_features > 0 && max_features < p) {
            std::shuffle(feats.begin(), feats.end(), rng);
            feats.resize(static_cast<size_t>(max_features));
        }

        double best_gain = 0.0;
        int best_f = -1;
        double best_thr = 0.0;
        for (int f : feats) {
            std::vector<size_t> order = idx;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return X(static_cast<Eigen::Index>(a), f) < X(static_cast<Eigen::Index>(b), f);
            });
            double ls = 0.0, ls2 = 0.0;
            for (size_t i = 0; i + 1 < order.size(); ++i) {
                const double v = y(static_cast<Eigen::Index>(order[i]));
                ls += v;
                ls2 += v * v;
                const size_t nl = i + 1;
                const size_t nr = order.size() - nl;
                if (nl < min_leaf || nr < min_leaf) continue;
                const double x1 = X(static_cast<Eigen::Index>(order[i]), f);
                const double x2 = X(static_cast<Eigen::Index>(order[i + 1]), f);
                if (std::abs(x2 - x1) <= 1e-12) continue;
                const double rs = sum_y - ls;
                const double rs2 = sum_y2 - ls2;
                const double sse_l = std::max(0.0, ls2 - ls * ls / static_cast<double>(nl));
                const double sse_r = std::max(0.0, rs2 - rs * rs / static_cast<double>(nr));
                const double gain = sse_tot - (sse_l + sse_r);
                if (gain > best_gain) {
                    best_gain = gain;
                    best_f = f;
                    best_thr = 0.5 * (x1 + x2);
                }
            }
        }

        if (best_f < 0 || best_gain <= 1e-12) return node_id;

        std::vector<size_t> li, ri;
        for (size_t i : idx) {
            if (X(static_cast<Eigen::Index>(i), best_f) <= best_thr) li.push_back(i);
            else ri.push_back(i);
        }
        if (li.empty() || ri.empty()) return node_id;

        importances[static_cast<size_t>(best_f)] += best_gain;
        const int left_id = build_reg(X, y, li, depth + 1, max_depth, min_leaf, max_features, rng);
        const int right_id = build_reg(X, y, ri, depth + 1, max_depth, min_leaf, max_features, rng);
        TreeNode& ref = nodes[static_cast<size_t>(node_id)];
        ref.is_leaf = false;
        ref.feature = best_f;
        ref.threshold = best_thr;
        ref.left = left_id;
        ref.right = right_id;
        return node_id;
    }

    int predict_class(const Eigen::RowVectorXd& x) const {
        int id = 0;
        while (!nodes[static_cast<size_t>(id)].is_leaf) {
            const auto& nd = nodes[static_cast<size_t>(id)];
            id = (x(nd.feature) <= nd.threshold) ? nd.left : nd.right;
        }
        return nodes[static_cast<size_t>(id)].pred_class;
    }

    double predict_reg(const Eigen::RowVectorXd& x) const {
        int id = 0;
        while (!nodes[static_cast<size_t>(id)].is_leaf) {
            const auto& nd = nodes[static_cast<size_t>(id)];
            id = (x(nd.feature) <= nd.threshold) ? nd.left : nd.right;
        }
        return nodes[static_cast<size_t>(id)].pred_value;
    }

    void normalize_importances() {
        const double s = std::accumulate(importances.begin(), importances.end(), 0.0);
        if (s > 1e-15) {
            for (double& v : importances) v /= s;
        }
    }
};

PlotSpec make_importance_plot(const std::string& key, const std::string& title,
                              const std::vector<std::string>& names,
                              const std::vector<double>& imp) {
    PlotSpec p;
    p.key = key;
    p.title = title;
    p.kind = PlotKind::Bar;
    p.x_label = "Feature";
    p.y_label = "Relative Importance (%)";
    PlotSeries s;
    s.name = "Importance";
    s.kind = PlotKind::Bar;
    for (size_t i = 0; i < names.size() && i < imp.size(); ++i) {
        s.x.push_back(static_cast<double>(i + 1));
        s.y.push_back(100.0 * imp[i]);
        s.labels.push_back(names[i]);
    }
    p.series.push_back(std::move(s));
    return p;
}

// =============================================================================
// 30. CART — Classification and Regression Trees
// =============================================================================
class CartProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("CART", "Classification and Regression Trees", "Relate/Machine Learning/Classification & Regression Trees",
                         "Recursive binary decision tree (Gini impurity for classification, variance reduction for regression) with depth control and feature importance.",
                         {"CART", "decision tree", "gini", "classification", "regression"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Target Variable (Y)", InputKind::AnyColumn, true, "Class or numeric response", ""},
            {"X", "Predictor Variables", InputKind::NumericColumnList, true, "Numeric predictors", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"task", "Task Mode", OptionKind::Enum, "auto", 0, 0, false, {"auto", "classification", "regression"}, "Auto-detect from Y"},
            {"max_depth", "Maximum Depth", OptionKind::Int, 5, 1, 20, true, {}, "Max tree depth"},
            {"min_leaf", "Min Samples per Leaf", OptionKind::Int, 2, 1, 100, true, {}, "Minimum leaf size"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"importance", "Feature Importance", OutputKind::Table, true, {}},
            {"rules", "Tree Nodes", OutputKind::Table, true, {}},
            {"performance", "Performance / Confusion Matrix", OutputKind::Table, true, {}},
            {"importance_plot", "Feature Importance Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto y_res = get_col(db, req.input_str("Y"), "Y");
        if (!y_res) return y_res.error();
        const std::string task_opt = to_lower_str(req.option_str("task", "auto"));
        bool is_class = (task_opt == "classification");
        if (task_opt == "auto") {
            if (y_res.value()->type == st::model::ColumnType::Text) {
                is_class = true;
            } else {
                std::set<double> uniq;
                for (size_t i = 0; i < y_res.value()->size(); ++i) {
                    const double v = y_res.value()->as_double(i);
                    if (st::core::is_finite_data(v)) uniq.insert(v);
                }
                is_class = (uniq.size() <= 10);
            }
        }
        const int max_depth = std::clamp(req.option_int("max_depth", 5), 1, 20);
        const size_t min_leaf = static_cast<size_t>(std::max(1, req.option_int("min_leaf", 2)));
        std::mt19937_64 rng(42);

        ProcedureOutput out;
        out.procedure_id = "CART";
        DecisionTree tree;
        std::vector<std::string> x_names;

        if (is_class) {
            auto cxy_res = extract_class_xy(db, req, "Y", req.input_list("X"), 4);
            if (!cxy_res) return cxy_res.error();
            const auto& cxy = cxy_res.value();
            x_names = cxy.x_names;
            tree.classification = true;
            tree.n_classes = static_cast<int>(cxy.classes.size());
            tree.importances.assign(cxy.x_names.size(), 0.0);
            std::vector<size_t> all(static_cast<size_t>(cxy.X.rows()));
            std::iota(all.begin(), all.end(), 0);
            tree.build_class(cxy.X, cxy.y_idx, all, 0, max_depth, min_leaf, 0, rng);
            tree.normalize_importances();

            std::vector<int> preds(all.size());
            for (size_t i = 0; i < all.size(); ++i) {
                preds[i] = tree.predict_class(cxy.X.row(static_cast<Eigen::Index>(i)));
            }
            double acc = 0.0;
            TableOutput cm = make_confusion_table("performance", "Classification Matrix", cxy.classes, cxy.y_idx, preds, acc);
            out.title = "CART Classification Tree — " + cxy.y_name;
            out.scalars["accuracy"] = acc;
            out.scalars["n_nodes"] = static_cast<double>(tree.nodes.size());
            out.tables.push_back(std::move(cm));
            out.analysis_summary = out.title + ": Accuracy = " + fmt_num(100.0 * acc, 3) +
                                   "%, Nodes = " + std::to_string(tree.nodes.size());
        } else {
            auto xy_res = extract_xy(db, req, "Y", req.input_list("X"), 4);
            if (!xy_res) return xy_res.error();
            const auto& xy = xy_res.value();
            x_names = xy.x_names;
            tree.classification = false;
            tree.importances.assign(xy.x_names.size(), 0.0);
            std::vector<size_t> all(static_cast<size_t>(xy.X.rows()));
            std::iota(all.begin(), all.end(), 0);
            tree.build_reg(xy.X, xy.y, all, 0, max_depth, min_leaf, 0, rng);
            tree.normalize_importances();

            double sse = 0.0;
            const double ymean = xy.y.mean();
            const double sst = (xy.y.array() - ymean).square().sum();
            for (size_t i = 0; i < all.size(); ++i) {
                const double yh = tree.predict_reg(xy.X.row(static_cast<Eigen::Index>(i)));
                const double d = xy.y(static_cast<Eigen::Index>(i)) - yh;
                sse += d * d;
            }
            const double r2 = sst > 0.0 ? std::clamp(1.0 - sse / sst, 0.0, 1.0) : 0.0;
            const double rmse = std::sqrt(sse / static_cast<double>(all.size()));
            TableOutput pt;
            pt.key = "performance";
            pt.title = "Regression Tree Performance";
            pt.headers = {"Statistic", "Value"};
            pt.rows = {{"Observations", static_cast<int64_t>(all.size())},
                       {"R-squared (%)", 100.0 * r2}, {"RMSE", rmse},
                       {"Total Nodes", static_cast<int64_t>(tree.nodes.size())}};
            out.title = "CART Regression Tree — " + xy.y_name;
            out.scalars["r_squared"] = r2;
            out.scalars["rmse"] = rmse;
            out.scalars["n_nodes"] = static_cast<double>(tree.nodes.size());
            out.tables.push_back(std::move(pt));
            out.analysis_summary = out.title + ": R² = " + fmt_num(100.0 * r2, 3) +
                                   "%, RMSE = " + fmt_num(rmse, 4);
        }

        TableOutput it;
        it.key = "importance";
        it.title = "Variable Importance";
        it.headers = {"Variable", "Importance (%)"};
        for (size_t i = 0; i < x_names.size(); ++i) {
            it.rows.push_back({x_names[i], 100.0 * tree.importances[i]});
        }
        TableOutput rt;
        rt.key = "rules";
        rt.title = "Tree Structure";
        rt.headers = {"Node", "Type", "Split Variable", "Threshold", "Samples", "Impurity"};
        for (size_t i = 0; i < std::min<size_t>(tree.nodes.size(), 40); ++i) {
            const auto& nd = tree.nodes[i];
            rt.rows.push_back({static_cast<int64_t>(i), nd.is_leaf ? std::string("Leaf") : std::string("Split"),
                               nd.is_leaf ? std::string("-") : x_names[static_cast<size_t>(nd.feature)],
                               nd.is_leaf ? CellValue(std::monostate{}) : CellValue(nd.threshold),
                               static_cast<int64_t>(nd.n_samples), nd.impurity});
        }
        out.tables.push_back(std::move(it));
        out.tables.push_back(std::move(rt));
        out.plots.push_back(make_importance_plot("importance_plot", "Feature Importance (CART)", x_names, tree.importances));
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 31. FOREST — Random Forest Ensemble
// =============================================================================
class ForestProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("FOREST", "Random Forest", "Relate/Machine Learning/Random Forest",
                         "Ensemble of bagged randomized decision trees with out-of-bag (OOB) accuracy / R² and aggregated feature importance.",
                         {"random forest", "bagging", "ensemble", "OOB"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Target Variable (Y)", InputKind::AnyColumn, true, "Class or numeric response", ""},
            {"X", "Predictor Variables", InputKind::NumericColumnList, true, "Numeric predictors", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"task", "Task Mode", OptionKind::Enum, "auto", 0, 0, false, {"auto", "classification", "regression"}, "Auto-detect from Y"},
            {"n_trees", "Number of Trees", OptionKind::Int, 50, 5, 300, true, {}, "Ensemble size"},
            {"max_depth", "Max Depth", OptionKind::Int, 6, 1, 20, true, {}, "Tree depth"},
            {"seed", "Random Seed", OptionKind::Int, 42, 0, 1000000, true, {}, "RNG seed"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"importance", "Feature Importance", OutputKind::Table, true, {}},
            {"performance", "OOB & Train Performance", OutputKind::Table, true, {}},
            {"importance_plot", "Feature Importance Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto y_res = get_col(db, req.input_str("Y"), "Y");
        if (!y_res) return y_res.error();
        const std::string task_opt = to_lower_str(req.option_str("task", "auto"));
        bool is_class = (task_opt == "classification");
        if (task_opt == "auto") {
            if (y_res.value()->type == st::model::ColumnType::Text) is_class = true;
            else {
                std::set<double> uniq;
                for (size_t i = 0; i < y_res.value()->size(); ++i) {
                    const double v = y_res.value()->as_double(i);
                    if (st::core::is_finite_data(v)) uniq.insert(v);
                }
                is_class = (uniq.size() <= 10);
            }
        }
        const int n_trees = std::clamp(req.option_int("n_trees", 50), 5, 300);
        const int max_depth = std::clamp(req.option_int("max_depth", 6), 1, 20);
        std::mt19937_64 rng(static_cast<uint64_t>(std::max(0, req.option_int("seed", 42))));

        ProcedureOutput out;
        out.procedure_id = "FOREST";
        std::vector<std::string> x_names;
        std::vector<double> agg_imp;

        if (is_class) {
            auto cxy_res = extract_class_xy(db, req, "Y", req.input_list("X"), 6);
            if (!cxy_res) return cxy_res.error();
            const auto& cxy = cxy_res.value();
            const size_t n = static_cast<size_t>(cxy.X.rows());
            const size_t p = cxy.x_names.size();
            const int C = static_cast<int>(cxy.classes.size());
            const int mtry = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(p))));
            x_names = cxy.x_names;
            agg_imp.assign(p, 0.0);

            std::vector<std::vector<int>> oob_votes(n, std::vector<int>(static_cast<size_t>(C), 0));
            std::vector<std::vector<int>> tr_votes(n, std::vector<int>(static_cast<size_t>(C), 0));
            std::uniform_int_distribution<size_t> uid(0, n - 1);

            for (int t = 0; t < n_trees; ++t) {
                std::vector<size_t> boot(n);
                std::vector<bool> in_bag(n, false);
                for (size_t i = 0; i < n; ++i) {
                    const size_t idx = uid(rng);
                    boot[i] = idx;
                    in_bag[idx] = true;
                }
                DecisionTree dt;
                dt.classification = true;
                dt.n_classes = C;
                dt.importances.assign(p, 0.0);
                dt.build_class(cxy.X, cxy.y_idx, boot, 0, max_depth, 2, mtry, rng);
                dt.normalize_importances();
                for (size_t j = 0; j < p; ++j) agg_imp[j] += dt.importances[j];
                for (size_t i = 0; i < n; ++i) {
                    const int pr = dt.predict_class(cxy.X.row(static_cast<Eigen::Index>(i)));
                    tr_votes[i][static_cast<size_t>(pr)]++;
                    if (!in_bag[i]) oob_votes[i][static_cast<size_t>(pr)]++;
                }
            }
            for (double& v : agg_imp) v /= static_cast<double>(n_trees);

            std::vector<int> tr_pred(n, 0);
            size_t oob_ok = 0, oob_cnt = 0;
            for (size_t i = 0; i < n; ++i) {
                tr_pred[i] = static_cast<int>(std::distance(tr_votes[i].begin(),
                                std::max_element(tr_votes[i].begin(), tr_votes[i].end())));
                const int oob_tot = std::accumulate(oob_votes[i].begin(), oob_votes[i].end(), 0);
                if (oob_tot > 0) {
                    const int op = static_cast<int>(std::distance(oob_votes[i].begin(),
                                     std::max_element(oob_votes[i].begin(), oob_votes[i].end())));
                    if (op == cxy.y_idx[i]) oob_ok++;
                    oob_cnt++;
                }
            }
            double tr_acc = 0.0;
            TableOutput cm = make_confusion_table("performance", "Random Forest Classification Matrix", cxy.classes, cxy.y_idx, tr_pred, tr_acc);
            const double oob_acc = oob_cnt > 0 ? static_cast<double>(oob_ok) / static_cast<double>(oob_cnt) : tr_acc;
            cm.footnotes.push_back("OOB Accuracy: " + fmt_num(100.0 * oob_acc, 3) + "% (" +
                                   std::to_string(oob_ok) + "/" + std::to_string(oob_cnt) + ")");
            out.title = "Random Forest Classifier (" + std::to_string(n_trees) + " trees)";
            out.scalars["accuracy"] = tr_acc;
            out.scalars["oob_accuracy"] = oob_acc;
            out.tables.push_back(std::move(cm));
            out.analysis_summary = out.title + ": Train Acc = " + fmt_num(100.0 * tr_acc, 3) +
                                   "%, OOB Acc = " + fmt_num(100.0 * oob_acc, 3) + "%";
        } else {
            auto xy_res = extract_xy(db, req, "Y", req.input_list("X"), 6);
            if (!xy_res) return xy_res.error();
            const auto& xy = xy_res.value();
            const size_t n = static_cast<size_t>(xy.X.rows());
            const size_t p = xy.x_names.size();
            const int mtry = std::max(1, static_cast<int>(p / 3));
            x_names = xy.x_names;
            agg_imp.assign(p, 0.0);

            std::vector<double> tr_sum(n, 0.0), oob_sum(n, 0.0);
            std::vector<int> oob_cnt(n, 0);
            std::uniform_int_distribution<size_t> uid(0, n - 1);

            for (int t = 0; t < n_trees; ++t) {
                std::vector<size_t> boot(n);
                std::vector<bool> in_bag(n, false);
                for (size_t i = 0; i < n; ++i) {
                    const size_t idx = uid(rng);
                    boot[i] = idx;
                    in_bag[idx] = true;
                }
                DecisionTree dt;
                dt.classification = false;
                dt.importances.assign(p, 0.0);
                dt.build_reg(xy.X, xy.y, boot, 0, max_depth, 2, mtry, rng);
                dt.normalize_importances();
                for (size_t j = 0; j < p; ++j) agg_imp[j] += dt.importances[j];
                for (size_t i = 0; i < n; ++i) {
                    const double pr = dt.predict_reg(xy.X.row(static_cast<Eigen::Index>(i)));
                    tr_sum[i] += pr;
                    if (!in_bag[i]) { oob_sum[i] += pr; oob_cnt[i]++; }
                }
            }
            for (double& v : agg_imp) v /= static_cast<double>(n_trees);

            double sse_tr = 0.0, sse_oob = 0.0;
            size_t n_oob = 0;
            const double ymean = xy.y.mean();
            const double sst = (xy.y.array() - ymean).square().sum();
            for (size_t i = 0; i < n; ++i) {
                const double yi = xy.y(static_cast<Eigen::Index>(i));
                const double dt = yi - tr_sum[i] / static_cast<double>(n_trees);
                sse_tr += dt * dt;
                if (oob_cnt[i] > 0) {
                    const double d = yi - oob_sum[i] / static_cast<double>(oob_cnt[i]);
                    sse_oob += d * d;
                    n_oob++;
                }
            }
            const double r2 = sst > 0.0 ? std::clamp(1.0 - sse_tr / sst, 0.0, 1.0) : 0.0;
            const double oob_rmse = n_oob > 0 ? std::sqrt(sse_oob / static_cast<double>(n_oob)) : 0.0;
            TableOutput pt;
            pt.key = "performance";
            pt.title = "Random Forest Regression Performance";
            pt.headers = {"Statistic", "Value"};
            pt.rows = {{"Trees", static_cast<int64_t>(n_trees)}, {"Train R² (%)", 100.0 * r2},
                       {"Train RMSE", std::sqrt(sse_tr / static_cast<double>(n))}, {"OOB RMSE", oob_rmse}};
            out.title = "Random Forest Regressor (" + std::to_string(n_trees) + " trees)";
            out.scalars["r_squared"] = r2;
            out.scalars["oob_rmse"] = oob_rmse;
            out.tables.push_back(std::move(pt));
            out.analysis_summary = out.title + ": R² = " + fmt_num(100.0 * r2, 3) + "%, OOB RMSE = " + fmt_num(oob_rmse, 4);
        }

        TableOutput it;
        it.key = "importance";
        it.title = "Aggregated Feature Importance";
        it.headers = {"Variable", "Importance (%)"};
        for (size_t i = 0; i < x_names.size(); ++i) it.rows.push_back({x_names[i], 100.0 * agg_imp[i]});
        out.tables.push_back(std::move(it));
        out.plots.push_back(make_importance_plot("importance_plot", "Feature Importance (Random Forest)", x_names, agg_imp));
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 32. SVM — Support Vector Machine (Linear / RBF Kernel Pegasos)
// =============================================================================
class SvmProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("SVM", "Support Vector Machine", "Relate/Machine Learning/Support Vector Machine",
                         "Binary Support Vector Machine classifier with Linear or RBF kernel trained via Pegasos hinge subgradient optimization.",
                         {"SVM", "kernel", "RBF", "classification"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Binary Class Label (Y)", InputKind::AnyColumn, true, "Two-class label", ""},
            {"X", "Predictor Variables", InputKind::NumericColumnList, true, "Numeric predictors", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"kernel", "Kernel Type", OptionKind::Enum, "linear", 0, 0, false, {"linear", "rbf"}, "Kernel function"},
            {"C", "Cost (C)", OptionKind::Double, 1.0, 0.01, 1000.0, true, {}, "Regularization cost"},
            {"gamma", "RBF Gamma (0 = auto)", OptionKind::Double, 0.0, 0.0, 100.0, true, {}, "RBF width parameter"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "SVM Model Summary", OutputKind::Table, true, {}},
            {"classification", "Confusion Matrix", OutputKind::Table, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto cxy_res = extract_class_xy(db, req, "Y", req.input_list("X"), 6);
        if (!cxy_res) return cxy_res.error();
        const auto& cxy = cxy_res.value();
        if (cxy.classes.size() != 2) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "SVM requires a binary target with 2 classes.");
        }
        const Eigen::Index n = cxy.X.rows();
        const Eigen::Index p = cxy.X.cols();
        const Standardization sx = standardize_matrix(cxy.X);
        const std::string kernel = to_lower_str(req.option_str("kernel", "linear"));
        const double C = std::max(0.01, req.option_double("C", 1.0));
        const double lambda = 1.0 / (C * static_cast<double>(n));

        std::vector<double> ypm(static_cast<size_t>(n));
        for (Eigen::Index i = 0; i < n; ++i) ypm[static_cast<size_t>(i)] = cxy.y_idx[static_cast<size_t>(i)] == 1 ? 1.0 : -1.0;

        std::vector<int> y_pred(static_cast<size_t>(n), 0);
        int n_sv = 0;
        std::mt19937_64 rng(42);
        std::uniform_int_distribution<Eigen::Index> uid(0, n - 1);

        if (kernel == "rbf") {
            const double gamma = req.option_double("gamma", 0.0) > 0.0
                                     ? req.option_double("gamma", 0.0)
                                     : 1.0 / static_cast<double>(p);
            Eigen::MatrixXd K(n, n);
            for (Eigen::Index i = 0; i < n; ++i) {
                for (Eigen::Index j = i; j < n; ++j) {
                    const double v = std::exp(-gamma * (sx.Z.row(i) - sx.Z.row(j)).squaredNorm());
                    K(i, j) = K(j, i) = v;
                }
            }
            Eigen::VectorXd alpha = Eigen::VectorXd::Zero(n);
            double b = 0.0;
            const int T = 1500;
            for (int t = 1; t <= T; ++t) {
                const Eigen::Index i = uid(rng);
                const double yi = ypm[static_cast<size_t>(i)];
                const double f = (alpha.array() * vec_to_eigen(ypm).array() * K.col(i).array()).sum() /
                                     (lambda * static_cast<double>(t)) + b;
                if (yi * f < 1.0) {
                    alpha(i) += 1.0;
                    b += 0.05 * yi / std::sqrt(static_cast<double>(t));
                }
            }
            Eigen::VectorXd yv = vec_to_eigen(ypm);
            for (Eigen::Index i = 0; i < n; ++i) {
                const double f = (alpha.array() * yv.array() * K.col(i).array()).sum() /
                                     (lambda * static_cast<double>(T)) + b;
                y_pred[static_cast<size_t>(i)] = (f >= 0.0) ? 1 : 0;
                if (alpha(i) > 0.0) n_sv++;
            }
        } else {
            // Linear Pegasos
            Eigen::VectorXd w = Eigen::VectorXd::Zero(p);
            double b = 0.0;
            const int T = 2500;
            for (int t = 1; t <= T; ++t) {
                const Eigen::Index i = uid(rng);
                const double yi = ypm[static_cast<size_t>(i)];
                const double eta = 1.0 / (lambda * static_cast<double>(t));
                const double margin = yi * (sx.Z.row(i).dot(w) + b);
                w *= (1.0 - eta * lambda);
                if (margin < 1.0) {
                    w += eta * yi * sx.Z.row(i).transpose();
                    b += 0.1 * yi / std::sqrt(static_cast<double>(t));
                }
            }
            for (Eigen::Index i = 0; i < n; ++i) {
                const double f = sx.Z.row(i).dot(w) + b;
                y_pred[static_cast<size_t>(i)] = (f >= 0.0) ? 1 : 0;
                if (ypm[static_cast<size_t>(i)] * f <= 1.05) n_sv++;
            }
        }

        double acc = 0.0;
        TableOutput cm = make_confusion_table("classification", "SVM Classification Matrix", cxy.classes, cxy.y_idx, y_pred, acc);
        TableOutput sm;
        sm.key = "summary";
        sm.title = "SVM Summary";
        sm.headers = {"Parameter", "Value"};
        sm.rows = {
            {"Kernel", kernel == "rbf" ? std::string("RBF") : std::string("Linear")},
            {"Cost (C)", C},
            {"Observations", static_cast<int64_t>(n)},
            {"Support Vectors", static_cast<int64_t>(n_sv)},
            {"Training Accuracy (%)", 100.0 * acc}
        };

        ProcedureOutput out;
        out.procedure_id = "SVM";
        out.title = "Support Vector Machine (" + kernel + ") — " + cxy.y_name;
        out.scalars["accuracy"] = acc;
        out.scalars["n_support_vectors"] = static_cast<double>(n_sv);
        out.tables.push_back(std::move(sm));
        out.tables.push_back(std::move(cm));
        out.analysis_summary = out.title + ": Accuracy = " + fmt_num(100.0 * acc, 3) +
                               "%, Support Vectors = " + std::to_string(n_sv);
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 33. NNCLASS — Feed-Forward MLP Neural Network Classifier (tanh + softmax)
// =============================================================================
class NnclassProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("NNCLASS", "Neural Network Classifier", "Relate/Machine Learning/Neural Network Classifier",
                         "Single-hidden-layer MLP (tanh + softmax) trained with backpropagation and Adam optimizer, reporting loss curve and confusion matrix.",
                         {"neural network", "MLP", "deep learning", "classification"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Class Label (Y)", InputKind::AnyColumn, true, "Target class", ""},
            {"X", "Predictor Variables", InputKind::NumericColumnList, true, "Numeric predictors", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"hidden_units", "Hidden Layer Size", OptionKind::Int, 8, 2, 64, true, {}, "Number of tanh hidden units"},
            {"epochs", "Training Epochs", OptionKind::Int, 250, 20, 2000, true, {}, "Full-batch Adam epochs"},
            {"learning_rate", "Learning Rate", OptionKind::Double, 0.03, 0.0001, 0.5, true, {}, "Adam step size"},
            {"seed", "Random Seed", OptionKind::Int, 42, 0, 1000000, true, {}, "RNG seed"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Network Summary", OutputKind::Table, true, {}},
            {"classification", "Confusion Matrix", OutputKind::Table, true, {}},
            {"loss_plot", "Training Loss Curve", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto cxy_res = extract_class_xy(db, req, "Y", req.input_list("X"), 6);
        if (!cxy_res) return cxy_res.error();
        const auto& cxy = cxy_res.value();
        const Eigen::Index n = cxy.X.rows();
        const Eigen::Index D = cxy.X.cols();
        const Eigen::Index C = static_cast<Eigen::Index>(cxy.classes.size());
        if (C < 2) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "NNCLASS requires at least 2 classes.");
        }
        const Eigen::Index H = static_cast<Eigen::Index>(std::clamp(req.option_int("hidden_units", 8), 2, 64));
        const int epochs = std::clamp(req.option_int("epochs", 250), 20, 2000);
        const double lr = std::clamp(req.option_double("learning_rate", 0.03), 1e-4, 0.5);
        const Standardization sx = standardize_matrix(cxy.X);

        std::mt19937_64 rng(static_cast<uint64_t>(std::max(0, req.option_int("seed", 42))));
        std::normal_distribution<double> nd(0.0, 1.0);
        const double s1 = std::sqrt(1.0 / static_cast<double>(D));
        const double s2 = std::sqrt(1.0 / static_cast<double>(H));

        Eigen::MatrixXd W1(D, H), W2(H, C);
        for (Eigen::Index r = 0; r < D; ++r) for (Eigen::Index c = 0; c < H; ++c) W1(r, c) = nd(rng) * s1;
        for (Eigen::Index r = 0; r < H; ++r) for (Eigen::Index c = 0; c < C; ++c) W2(r, c) = nd(rng) * s2;
        Eigen::RowVectorXd b1 = Eigen::RowVectorXd::Zero(H);
        Eigen::RowVectorXd b2 = Eigen::RowVectorXd::Zero(C);

        // Adam moments
        Eigen::MatrixXd mW1 = Eigen::MatrixXd::Zero(D, H), vW1 = Eigen::MatrixXd::Zero(D, H);
        Eigen::MatrixXd mW2 = Eigen::MatrixXd::Zero(H, C), vW2 = Eigen::MatrixXd::Zero(H, C);
        Eigen::RowVectorXd mb1 = Eigen::RowVectorXd::Zero(H), vb1 = Eigen::RowVectorXd::Zero(H);
        Eigen::RowVectorXd mb2 = Eigen::RowVectorXd::Zero(C), vb2 = Eigen::RowVectorXd::Zero(C);

        std::vector<double> ep_x, loss_y;
        const double inv_n = 1.0 / static_cast<double>(n);
        const double wd = 1e-3;
        double final_loss = 0.0;

        for (int ep = 1; ep <= epochs; ++ep) {
            // Forward
            Eigen::MatrixXd A1 = ((sx.Z * W1).rowwise() + b1).array().tanh().matrix();
            Eigen::MatrixXd Logits = (A1 * W2).rowwise() + b2;
            Eigen::MatrixXd Probs(n, C);
            double loss = 0.0;
            for (Eigen::Index i = 0; i < n; ++i) {
                Eigen::VectorXd row = Logits.row(i).transpose();
                const double lse = log_sum_exp(row);
                for (Eigen::Index c = 0; c < C; ++c) Probs(i, c) = std::exp(row(c) - lse);
                loss -= safe_log(Probs(i, cxy.y_idx[static_cast<size_t>(i)]));
            }
            loss = loss * inv_n + 0.5 * wd * (W1.squaredNorm() + W2.squaredNorm());
            final_loss = loss;
            ep_x.push_back(static_cast<double>(ep));
            loss_y.push_back(loss);

            // Backward
            Eigen::MatrixXd dZ2 = Probs;
            for (Eigen::Index i = 0; i < n; ++i) dZ2(i, cxy.y_idx[static_cast<size_t>(i)]) -= 1.0;
            dZ2 *= inv_n;

            Eigen::MatrixXd gW2 = A1.transpose() * dZ2 + wd * W2;
            Eigen::RowVectorXd gb2 = dZ2.colwise().sum();
            Eigen::MatrixXd dA1 = dZ2 * W2.transpose();
            Eigen::MatrixXd dZ1 = (dA1.array() * (1.0 - A1.array().square())).matrix();
            Eigen::MatrixXd gW1 = sx.Z.transpose() * dZ1 + wd * W1;
            Eigen::RowVectorXd gb1 = dZ1.colwise().sum();

            const double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
            const double c1 = 1.0 - std::pow(beta1, static_cast<double>(ep));
            const double c2 = 1.0 - std::pow(beta2, static_cast<double>(ep));
            auto adam_mat = [&](Eigen::MatrixXd& P, Eigen::MatrixXd& M, Eigen::MatrixXd& V, const Eigen::MatrixXd& G) {
                M = beta1 * M + (1.0 - beta1) * G;
                V = beta2 * V + (1.0 - beta2) * G.array().square().matrix();
                P -= lr * ((M / c1).array() / ((V / c2).array().sqrt() + eps)).matrix();
            };
            auto adam_row = [&](Eigen::RowVectorXd& P, Eigen::RowVectorXd& M, Eigen::RowVectorXd& V, const Eigen::RowVectorXd& G) {
                M = beta1 * M + (1.0 - beta1) * G;
                V = beta2 * V + (1.0 - beta2) * G.array().square().matrix();
                P -= lr * ((M / c1).array() / ((V / c2).array().sqrt() + eps)).matrix();
            };
            adam_mat(W1, mW1, vW1, gW1);
            adam_mat(W2, mW2, vW2, gW2);
            adam_row(b1, mb1, vb1, gb1);
            adam_row(b2, mb2, vb2, gb2);
        }

        // Predictions
        Eigen::MatrixXd A1 = ((sx.Z * W1).rowwise() + b1).array().tanh().matrix();
        Eigen::MatrixXd Logits = (A1 * W2).rowwise() + b2;
        std::vector<int> y_pred(static_cast<size_t>(n), 0);
        for (Eigen::Index i = 0; i < n; ++i) {
            Eigen::Index best_c = 0;
            Logits.row(i).maxCoeff(&best_c);
            y_pred[static_cast<size_t>(i)] = static_cast<int>(best_c);
        }
        double acc = 0.0;
        TableOutput cm = make_confusion_table("classification", "Neural Network Confusion Matrix", cxy.classes, cxy.y_idx, y_pred, acc);

        TableOutput sm;
        sm.key = "summary";
        sm.title = "MLP Network Summary";
        sm.headers = {"Parameter", "Value"};
        sm.rows = {
            {"Architecture", std::to_string(D) + " -> " + std::to_string(H) + " (tanh) -> " + std::to_string(C) + " (softmax)"},
            {"Epochs", static_cast<int64_t>(epochs)},
            {"Final Cross-Entropy Loss", final_loss},
            {"Training Accuracy (%)", 100.0 * acc},
            {"Observations", static_cast<int64_t>(n)}
        };

        PlotSpec lp;
        lp.key = "loss_plot";
        lp.title = "Training Loss Curve";
        lp.kind = PlotKind::Line;
        lp.x_label = "Epoch";
        lp.y_label = "Cross-Entropy Loss";
        PlotSeries ls;
        ls.name = "Loss";
        ls.kind = PlotKind::Line;
        ls.x = ep_x;
        ls.y = loss_y;
        ls.show_line = true;
        ls.show_markers = false;
        lp.series.push_back(std::move(ls));

        ProcedureOutput out;
        out.procedure_id = "NNCLASS";
        out.title = "Neural Network Classifier — " + cxy.y_name;
        out.scalars["accuracy"] = acc;
        out.scalars["final_loss"] = final_loss;
        out.tables.push_back(std::move(sm));
        out.tables.push_back(std::move(cm));
        out.plots.push_back(std::move(lp));
        out.analysis_summary = out.title + ": Accuracy = " + fmt_num(100.0 * acc, 3) +
                               "%, Final Loss = " + fmt_num(final_loss, 4);
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 34. TEXTMINING — Term Frequency / TF-IDF Document Analysis
// =============================================================================
class TextminingProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("TEXTMINING", "Text Mining", "Relate/Machine Learning/Text Mining",
                         "Tokenizes text documents with stopword removal, computes term frequencies & TF-IDF weights, top terms bar plot, and document cosine similarity matrix.",
                         {"text mining", "TF-IDF", "NLP", "cosine similarity"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Text", "Document Text Column", InputKind::AnyColumn, true, "Text strings (one document per row)", ""}};
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"top_n", "Top Terms to Report", OptionKind::Int, 20, 3, 200, true, {}, "Number of ranked terms"},
            {"min_len", "Minimum Token Length", OptionKind::Int, 2, 1, 15, true, {}, "Filter short tokens"},
            {"remove_stopwords", "Remove Stopwords", OptionKind::Bool, true, 0, 0, false, {}, "Remove common English stopwords"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"terms", "Top Terms (TF & TF-IDF)", OutputKind::Table, true, {}},
            {"similarity", "Document Cosine Similarity", OutputKind::Table, true, {}},
            {"term_plot", "Top Terms Bar Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto col_res = get_col(db, req.input_str("Text"), "Text");
        if (!col_res) return col_res.error();
        const auto* col = col_res.value();

        const bool rm_stop = req.option_bool("remove_stopwords", true);
        const size_t min_len = static_cast<size_t>(std::max(1, req.option_int("min_len", 2)));
        const size_t top_n = static_cast<size_t>(std::clamp(req.option_int("top_n", 20), 3, 200));

        static const std::unordered_set<std::string> kStop = {
            "a","an","and","are","as","at","be","by","for","from","has","he","in","is","it",
            "its","of","on","that","the","to","was","were","will","with","this","but","not",
            "or","have","had","they","them","their","been","which","who","what","when","where",
            "there","can","all","we","our","you","your","if","no","do","did","so","up","out"
        };

        std::vector<std::unordered_map<std::string, int>> doc_tf;
        std::unordered_map<std::string, int> total_tf;
        std::unordered_map<std::string, int> doc_freq;
        size_t total_tokens = 0;

        for (size_t r = 0; r < col->size(); ++r) {
            if (req.is_row_excluded(r) || col->is_missing(r)) continue;
            const std::string s = col->as_string(r);
            std::unordered_map<std::string, int> tf;
            std::string tok;
            auto flush = [&]() {
                if (tok.size() >= min_len && (!rm_stop || kStop.find(tok) == kStop.end())) {
                    tf[tok]++;
                    total_tf[tok]++;
                    total_tokens++;
                }
                tok.clear();
            };
            for (char ch : s) {
                const unsigned char uch = static_cast<unsigned char>(ch);
                if (std::isalnum(uch)) tok.push_back(static_cast<char>(std::tolower(uch)));
                else flush();
            }
            flush();
            if (!tf.empty()) {
                for (const auto& [term, cnt] : tf) {
                    (void)cnt;
                    doc_freq[term]++;
                }
                doc_tf.push_back(std::move(tf));
            }
        }

        const size_t n_docs = doc_tf.size();
        if (n_docs == 0 || total_tf.empty()) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "TEXTMINING found no valid tokens in column.");
        }

        struct TermRow {
            std::string term;
            int tf{0};
            int df{0};
            double idf{0.0};
            double tfidf_sum{0.0};
        };
        std::vector<TermRow> terms;
        terms.reserve(total_tf.size());
        const double nd = static_cast<double>(n_docs);
        for (const auto& [term, tf] : total_tf) {
            const int df = doc_freq[term];
            const double idf = std::log((nd + 1.0) / (static_cast<double>(df) + 1.0)) + 1.0;
            terms.push_back({term, tf, df, idf, static_cast<double>(tf) * idf});
        }
        std::sort(terms.begin(), terms.end(), [](const TermRow& a, const TermRow& b) {
            if (a.tfidf_sum != b.tfidf_sum) return a.tfidf_sum > b.tfidf_sum;
            return a.tf > b.tf;
        });

        const size_t n_show = std::min(top_n, terms.size());
        TableOutput tt;
        tt.key = "terms";
        tt.title = "Top Terms by TF-IDF Weight";
        tt.headers = {"Rank", "Term", "Total TF", "Doc Freq", "IDF", "Total TF-IDF"};
        PlotSpec bp;
        bp.key = "term_plot";
        bp.title = "Top Terms (TF-IDF)";
        bp.kind = PlotKind::Bar;
        bp.x_label = "Term";
        bp.y_label = "Total TF-IDF";
        PlotSeries bs;
        bs.name = "TF-IDF";
        bs.kind = PlotKind::Bar;
        for (size_t i = 0; i < n_show; ++i) {
            const auto& tr = terms[i];
            tt.rows.push_back({static_cast<int64_t>(i + 1), tr.term, static_cast<int64_t>(tr.tf),
                               static_cast<int64_t>(tr.df), tr.idf, tr.tfidf_sum});
            bs.x.push_back(static_cast<double>(i + 1));
            bs.y.push_back(tr.tfidf_sum);
            bs.labels.push_back(tr.term);
        }
        bp.series.push_back(std::move(bs));

        // Document cosine similarity (up to first 20 docs)
        const size_t n_sim = std::min<size_t>(n_docs, 20);
        std::unordered_map<std::string, double> idf_map;
        for (const auto& tr : terms) idf_map[tr.term] = tr.idf;
        std::vector<double> norms(n_sim, 0.0);
        for (size_t i = 0; i < n_sim; ++i) {
            double s2 = 0.0;
            for (const auto& [term, cnt] : doc_tf[i]) {
                const double w = static_cast<double>(cnt) * idf_map[term];
                s2 += w * w;
            }
            norms[i] = std::sqrt(std::max(s2, 1e-15));
        }

        TableOutput sim;
        sim.key = "similarity";
        sim.title = "Document TF-IDF Cosine Similarity (First " + std::to_string(n_sim) + " Docs)";
        sim.headers.push_back("Document");
        for (size_t j = 0; j < n_sim; ++j) sim.headers.push_back("D" + std::to_string(j + 1));
        for (size_t i = 0; i < n_sim; ++i) {
            std::vector<CellValue> row = {"D" + std::to_string(i + 1)};
            for (size_t j = 0; j < n_sim; ++j) {
                double dot = 0.0;
                for (const auto& [term, cnt] : doc_tf[i]) {
                    if (auto it = doc_tf[j].find(term); it != doc_tf[j].end()) {
                        const double idf = idf_map[term];
                        dot += (static_cast<double>(cnt) * idf) * (static_cast<double>(it->second) * idf);
                    }
                }
                row.push_back(dot / (norms[i] * norms[j]));
            }
            sim.rows.push_back(std::move(row));
        }

        ProcedureOutput out;
        out.procedure_id = "TEXTMINING";
        out.title = "Text Mining — " + col->name;
        out.scalars["n_documents"] = static_cast<double>(n_docs);
        out.scalars["vocab_size"] = static_cast<double>(terms.size());
        out.scalars["total_tokens"] = static_cast<double>(total_tokens);
        out.tables.push_back(std::move(tt));
        out.tables.push_back(std::move(sim));
        out.plots.push_back(std::move(bp));
        out.analysis_summary = out.title + ": " + std::to_string(n_docs) + " docs, " +
                               std::to_string(terms.size()) + " unique terms, top term = '" + terms.front().term + "'";
        job.report_progress(1.0, "Done");
        return out;
    }
};

}  // namespace

void register_ml_text_procedures(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<CartProcedure>());
    registry.register_procedure(std::make_shared<ForestProcedure>());
    registry.register_procedure(std::make_shared<SvmProcedure>());
    registry.register_procedure(std::make_shared<NnclassProcedure>());
    registry.register_procedure(std::make_shared<TextminingProcedure>());
}

}  // namespace st::proc::relate
