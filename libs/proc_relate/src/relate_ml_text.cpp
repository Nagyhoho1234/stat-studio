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

// Midpoint of two neighbouring values; never rounds up to the right one.
double split_point(double left, double right) {
    const double mid = left + 0.5 * (right - left);
    return mid < right ? mid : left;
}

struct DecisionTree {
    bool classification{true};
    int n_classes{2};
    std::vector<TreeNode> nodes;
    std::vector<double> importances;
    const st::core::JobContext* job{nullptr};
    double root_sse{0.0};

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
        if (job) job->throw_if_cancelled();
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
                if (!(x1 < x2)) continue;
                const double wimp = (static_cast<double>(nl) * gini(lc, nl) +
                                     static_cast<double>(nr) * gini(rc, nr)) / n_tot;
                const double gain = parent_imp - wimp;
                if (gain > best_gain) {
                    best_gain = gain;
                    best_f = f;
                    best_thr = split_point(x1, x2);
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
        if (job) job->throw_if_cancelled();
        const int node_id = static_cast<int>(nodes.size());
        nodes.emplace_back();
        TreeNode& nd = nodes[static_cast<size_t>(node_id)];
        nd.n_samples = idx.size();

        // Sums of squares are taken about the node mean, so a large offset in Y does no harm, and
        // the stopping rules are relative to the root, so the scale of Y does not matter.
        const double n_tot = static_cast<double>(idx.size());
        double mean_y = 0.0;
        size_t seen = 0;
        for (size_t i : idx) mean_y += (y(static_cast<Eigen::Index>(i)) - mean_y) / static_cast<double>(++seen);
        double sum_y = 0.0, sum_y2 = 0.0;
        for (size_t i : idx) {
            const double v = y(static_cast<Eigen::Index>(i)) - mean_y;
            sum_y += v;
            sum_y2 += v * v;
        }
        const double sse_tot = std::max(0.0, sum_y2 - sum_y * sum_y / n_tot);
        nd.pred_value = mean_y;
        nd.impurity = sse_tot / n_tot;
        if (depth == 0) root_sse = sse_tot;
        const double negligible = 1e-12 * root_sse;

        if (depth >= max_depth || idx.size() < 2 * min_leaf || sse_tot <= negligible) {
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
                const double v = y(static_cast<Eigen::Index>(order[i])) - mean_y;
                ls += v;
                ls2 += v * v;
                const size_t nl = i + 1;
                const size_t nr = order.size() - nl;
                if (nl < min_leaf || nr < min_leaf) continue;
                const double x1 = X(static_cast<Eigen::Index>(order[i]), f);
                const double x2 = X(static_cast<Eigen::Index>(order[i + 1]), f);
                if (!(x1 < x2)) continue;
                const double rs = sum_y - ls;
                const double rs2 = sum_y2 - ls2;
                const double sse_l = std::max(0.0, ls2 - ls * ls / static_cast<double>(nl));
                const double sse_r = std::max(0.0, rs2 - rs * rs / static_cast<double>(nr));
                const double gain = sse_tot - (sse_l + sse_r);
                if (gain > best_gain) {
                    best_gain = gain;
                    best_f = f;
                    best_thr = split_point(x1, x2);
                }
            }
        }

        if (best_f < 0 || best_gain <= negligible) return node_id;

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
        if (s > 0.0) {
            for (double& v : importances) v /= s;
        }
    }
};

// Classification or regression, from the "task" option and the target column.
st::core::Result<bool> is_classification(const ProcedureRequest& req, const st::model::Column& y) {
    const std::string task = to_lower_str(req.option_str("task", "auto"));
    if (task == "classification") return true;
    if (task == "regression") return false;
    if (task != "auto") return invalid_argument("Unknown task \"" + task + "\"; use auto, classification or regression.");
    if (y.type == st::model::ColumnType::Text) return true;
    std::set<double> uniq;
    for (size_t i = 0; i < y.size(); ++i) {
        const double v = y.as_double(i);
        if (!req.is_row_excluded(i) && st::core::is_finite_data(v)) uniq.insert(v);
    }
    return uniq.size() <= 10;
}

std::vector<std::string> class_labels(const std::vector<int>& pred, const std::vector<std::string>& classes) {
    std::vector<std::string> out;
    out.reserve(pred.size());
    for (int c : pred) out.push_back(c >= 0 ? classes[static_cast<size_t>(c)] : std::string());
    return out;
}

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

    std::vector<SaveItemSpec> save_items() const override {
        return {{"predicted", "Predicted Values", "CART_PRED", "Prediction of the tree"}};
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto y_res = get_col(db, req.input_str("Y"), "Y");
        if (!y_res) return y_res.error();
        auto task = is_classification(req, *y_res.value());
        if (!task) return task.error();
        const bool is_class = task.value();
        const int max_depth = std::clamp(req.option_int("max_depth", 5), 1, 20);
        const size_t min_leaf = static_cast<size_t>(std::max(1, req.option_int("min_leaf", 2)));
        std::mt19937_64 rng(42);

        ProcedureOutput out;
        out.procedure_id = "CART";
        DecisionTree tree;
        tree.job = &job;
        std::vector<std::string> x_names;
        std::vector<std::string> class_names;

        if (is_class) {
            auto cxy_res = extract_class_xy(db, req, "Y", req.input_list("X"), 4);
            if (!cxy_res) return cxy_res.error();
            const auto& cxy = cxy_res.value();
            x_names = cxy.x_names;
            class_names = cxy.classes;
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
            out.saveable_columns.push_back(make_saved_text("predicted", "CART_PRED", cxy.max_rows, cxy.rows,
                                                           class_labels(preds, cxy.classes), "CART prediction"));
            out.scalars["accuracy"] = acc;
            out.scalars["n_nodes"] = static_cast<double>(tree.nodes.size());
            out.tables.push_back(std::move(cm));
            out.analysis_summary = out.title + ": Training Accuracy = " + fmt_num(100.0 * acc, 3) +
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
            std::vector<double> fitted(all.size());
            const double ymean = xy.y.mean();
            const double sst = (xy.y.array() - ymean).square().sum();
            for (size_t i = 0; i < all.size(); ++i) {
                const double yh = tree.predict_reg(xy.X.row(static_cast<Eigen::Index>(i)));
                const double d = xy.y(static_cast<Eigen::Index>(i)) - yh;
                fitted[i] = yh;
                sse += d * d;
            }
            const double r2 = sst > 0.0 ? 1.0 - sse / sst : std::numeric_limits<double>::quiet_NaN();
            if (!(sst > 0.0)) out.warnings.push_back(xy.y_name + " is constant; there is nothing to split.");
            out.saveable_columns.push_back(make_saved_numeric("predicted", "CART_PRED", xy.max_rows, xy.rows, fitted, "CART prediction"));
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
        rt.headers = {"Node", "Type", "Split Variable", "Threshold", "Samples", "Impurity",
                      "Left Child (<= Threshold)", "Right Child", "Prediction"};
        constexpr size_t kMaxNodes = 1000;
        for (size_t i = 0; i < std::min(tree.nodes.size(), kMaxNodes); ++i) {
            const auto& nd = tree.nodes[i];
            const CellValue none{std::monostate{}};
            rt.rows.push_back({static_cast<int64_t>(i), nd.is_leaf ? std::string("Leaf") : std::string("Split"),
                               nd.is_leaf ? std::string("-") : x_names[static_cast<size_t>(nd.feature)],
                               nd.is_leaf ? none : CellValue(nd.threshold),
                               static_cast<int64_t>(nd.n_samples), nd.impurity,
                               nd.is_leaf ? none : CellValue(static_cast<int64_t>(nd.left)),
                               nd.is_leaf ? none : CellValue(static_cast<int64_t>(nd.right)),
                               is_class ? CellValue(class_names[static_cast<size_t>(nd.pred_class)]) : CellValue(nd.pred_value)});
        }
        if (tree.nodes.size() > kMaxNodes) {
            rt.footnotes.push_back("First " + std::to_string(kMaxNodes) + " of " + std::to_string(tree.nodes.size()) + " nodes.");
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

    std::vector<SaveItemSpec> save_items() const override {
        return {{"oob_predicted", "Out-of-Bag Predictions", "FOREST_OOB", "Prediction by the trees that did not use the row"}};
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto y_res = get_col(db, req.input_str("Y"), "Y");
        if (!y_res) return y_res.error();
        auto task = is_classification(req, *y_res.value());
        if (!task) return task.error();
        const bool is_class = task.value();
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
                dt.job = &job;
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

            std::vector<int> tr_pred(n, 0), oob_pred(n, -1);
            const auto winner = [](const std::vector<int>& votes) {
                return static_cast<int>(std::distance(votes.begin(), std::max_element(votes.begin(), votes.end())));
            };
            size_t tr_ok = 0;
            for (size_t i = 0; i < n; ++i) {
                tr_pred[i] = winner(tr_votes[i]);
                if (tr_pred[i] == cxy.y_idx[i]) tr_ok++;
                if (std::accumulate(oob_votes[i].begin(), oob_votes[i].end(), 0) > 0) oob_pred[i] = winner(oob_votes[i]);
            }
            const double tr_acc = static_cast<double>(tr_ok) / static_cast<double>(n);
            double oob_acc = 0.0;
            TableOutput cm = make_confusion_table("performance", "Random Forest Classification Matrix (Out-of-Bag)",
                                                  cxy.classes, cxy.y_idx, oob_pred, oob_acc);
            cm.footnotes.push_back("Each row is predicted only by the trees that did not use it.");
            cm.footnotes.push_back("Training accuracy (optimistic): " + fmt_num(100.0 * tr_acc, 3) + "%");
            out.title = "Random Forest Classifier (" + std::to_string(n_trees) + " trees)";
            out.scalars["accuracy"] = tr_acc;
            out.scalars["oob_accuracy"] = oob_acc;
            out.tables.push_back(std::move(cm));
            out.saveable_columns.push_back(make_saved_text("oob_predicted", "FOREST_OOB", cxy.max_rows, cxy.rows,
                                                           class_labels(oob_pred, cxy.classes), "Out-of-bag prediction"));
            out.analysis_summary = out.title + ": OOB Accuracy = " + fmt_num(100.0 * oob_acc, 3) +
                                   "%, Training Accuracy = " + fmt_num(100.0 * tr_acc, 3) + "%";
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
                dt.job = &job;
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
            double sst_oob = 0.0;
            size_t n_oob = 0;
            const double ymean = xy.y.mean();
            const double sst = (xy.y.array() - ymean).square().sum();
            std::vector<double> oob_pred(n, std::numeric_limits<double>::quiet_NaN());
            for (size_t i = 0; i < n; ++i) {
                const double yi = xy.y(static_cast<Eigen::Index>(i));
                const double dt = yi - tr_sum[i] / static_cast<double>(n_trees);
                sse_tr += dt * dt;
                if (oob_cnt[i] > 0) {
                    oob_pred[i] = oob_sum[i] / static_cast<double>(oob_cnt[i]);
                    const double d = yi - oob_pred[i];
                    sst_oob += (yi - ymean) * (yi - ymean);
                    sse_oob += d * d;
                    n_oob++;
                }
            }
            constexpr double nan = std::numeric_limits<double>::quiet_NaN();
            const double r2 = sst > 0.0 ? 1.0 - sse_tr / sst : nan;
            const double oob_r2 = sst_oob > 0.0 ? 1.0 - sse_oob / sst_oob : nan;
            const double oob_rmse = n_oob > 0 ? std::sqrt(sse_oob / static_cast<double>(n_oob)) : nan;
            if (!(sst > 0.0)) out.warnings.push_back(xy.y_name + " is constant; there is nothing to split.");
            out.saveable_columns.push_back(make_saved_numeric("oob_predicted", "FOREST_OOB", xy.max_rows, xy.rows, oob_pred,
                                                              "Out-of-bag prediction"));
            TableOutput pt;
            pt.key = "performance";
            pt.title = "Random Forest Regression Performance";
            pt.headers = {"Statistic", "Value"};
            pt.rows = {{"Trees", static_cast<int64_t>(n_trees)}, {"OOB R² (%)", 100.0 * oob_r2}, {"OOB RMSE", oob_rmse},
                       {"Train R² (%)", 100.0 * r2}, {"Train RMSE", std::sqrt(sse_tr / static_cast<double>(n))}};
            pt.footnotes.push_back("OOB: each row is predicted only by the trees that did not use it.");
            out.title = "Random Forest Regressor (" + std::to_string(n_trees) + " trees)";
            out.scalars["r_squared"] = r2;
            out.scalars["oob_r_squared"] = oob_r2;
            out.scalars["oob_rmse"] = oob_rmse;
            out.tables.push_back(std::move(pt));
            out.analysis_summary = out.title + ": OOB R² = " + fmt_num(100.0 * oob_r2, 3) + "%, OOB RMSE = " + fmt_num(oob_rmse, 4);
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
// 32. SVM — Support Vector Machine (Linear / RBF Kernel, SMO)
// =============================================================================
// Upper limit of the work of one SVM fit, in rows visited; see row_cost.
constexpr double kSvmWork = 4e9;

class SvmProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("SVM", "Support Vector Machine", "Relate/Machine Learning/Support Vector Machine",
                         "Binary soft-margin support vector classifier with linear or RBF kernel, solved to optimality with sequential minimal optimization.",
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
            {"C", "Cost (C)", OptionKind::Double, 1.0, 1e-6, 1e6, true, {}, "Regularization cost"},
            {"gamma", "RBF Gamma (0 = auto)", OptionKind::Double, 0.0, 0.0, 100.0, true, {}, "RBF width parameter"},
            {"max_iter", "Maximum Optimizer Steps (0 = auto)", OptionKind::Int, 0, 0, 1000000000, true, {}, "Automatic: as many steps as take some seconds"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "SVM Model Summary", OutputKind::Table, true, {}},
            {"weights", "Linear Weights", OutputKind::Table, true, {}},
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
        const double C = req.option_double("C", 1.0);
        if (kernel != "linear" && kernel != "rbf") return invalid_argument("SVM: unknown kernel \"" + kernel + "\".");
        if (!(C > 0.0) || !std::isfinite(C)) return invalid_argument("SVM: the cost C must be positive.");
        const double gamma_opt = req.option_double("gamma", 0.0);
        if (!(gamma_opt >= 0.0) || !std::isfinite(gamma_opt)) return invalid_argument("SVM: gamma must not be negative.");

        Eigen::VectorXd y(n);
        for (Eigen::Index i = 0; i < n; ++i) y(i) = cxy.y_idx[static_cast<size_t>(i)] == 1 ? 1.0 : -1.0;
        const bool rbf = kernel == "rbf";
        const double gamma = gamma_opt > 0.0 ? gamma_opt : 1.0 / static_cast<double>(p);

        // Kernel rows are kept for small samples and computed when needed for large ones.
        const Eigen::VectorXd sq = sx.Z.rowwise().squaredNorm();
        const auto kernel_row = [&](Eigen::Index i) -> Eigen::VectorXd {
            Eigen::VectorXd k = sx.Z * sx.Z.row(i).transpose();
            if (rbf) k = (-gamma * (sq.array() + sq(i) - 2.0 * k.array()).max(0.0)).exp().matrix();
            return k;
        };
        Eigen::MatrixXd cache;
        if (n <= 3000) {
            cache.resize(n, n);
            for (Eigen::Index i = 0; i < n; ++i) cache.col(i) = kernel_row(i);
        }
        Eigen::VectorXd buffer_i, buffer_j;
        const auto column = [&](Eigen::Index i, Eigen::VectorXd& buffer) -> Eigen::Map<const Eigen::VectorXd> {
            if (cache.size() > 0) return {cache.col(i).data(), n};
            buffer = kernel_row(i);
            return {buffer.data(), n};
        };

        // Sequential minimal optimization for min 0.5 a'Qa - sum(a), 0 <= a <= C, y'a = 0, with
        // second-order selection of the working pair (Fan, Chen and Lin 2005).
        const Eigen::VectorXd diag = rbf ? Eigen::VectorXd(Eigen::VectorXd::Ones(n)) : sq;
        Eigen::VectorXd alpha = Eigen::VectorXd::Zero(n);
        // f_t = -y_t (Qa - 1)_t. At the optimum no row that may move up has a larger f than a row
        // that may move down. The masks are 0 for rows that may move and -infinity otherwise.
        constexpr double kInf = std::numeric_limits<double>::infinity();
        Eigen::ArrayXd f = y.array();
        Eigen::ArrayXd up(n), low(n);
        const auto set_masks = [&](Eigen::Index t) {
            up(t) = (y(t) > 0.0 ? alpha(t) < C : alpha(t) > 0.0) ? 0.0 : -kInf;
            low(t) = (y(t) > 0.0 ? alpha(t) > 0.0 : alpha(t) < C) ? 0.0 : -kInf;
        };
        for (Eigen::Index t = 0; t < n; ++t) set_masks(t);
        Eigen::ArrayXd work(n);
        const auto first_with = [&](double value) {
            Eigen::Index t = 0;
            while (t + 1 < n && work(t) != value) ++t;
            return t;
        };
        constexpr double kTolerance = 1e-4;
        // The number of steps is limited by the total work rather than by the clock, so that the
        // same data always give the same result. One unit is one row of one step.
        const double row_cost = cache.size() > 0 ? 1.0 : 1.5 + 0.2 * static_cast<double>(p) + (rbf ? 3.0 : 0.0);
        const double memory_cost = n > 50000 ? 2.5 : 1.0;  // the data no longer fit in the processor cache
        const int step_option = req.option_int("max_iter", 0);
        const int64_t max_iter =
            step_option > 0 ? step_option
                            : static_cast<int64_t>(std::max(100.0, kSvmWork / (memory_cost * row_cost * static_cast<double>(n))));
        bool converged = false;
        int64_t iterations = 0;
        double upper = 0.0, lower = 0.0;
        for (; iterations < max_iter; ++iterations) {
            if (iterations % 64 == 0) job.throw_if_cancelled();
            work = f + up;
            upper = work.maxCoeff();
            lower = (f - low).minCoeff();
            if (upper - lower <= kTolerance) {
                converged = true;
                break;
            }
            const Eigen::Index i = first_with(upper);
            const auto ki = column(i, buffer_i);
            work = (upper - f).max(0.0).square() / (diag(i) + diag.array() - 2.0 * ki.array()).max(1e-12) + low;
            const Eigen::Index j = first_with(work.maxCoeff());
            const auto kj = column(j, buffer_j);
            // Move alpha_i by y_i d and alpha_j by -y_j d, within the box.
            double d = (upper - f(j)) / std::max(diag(i) + diag(j) - 2.0 * ki(j), 1e-12);
            const double room_i = y(i) > 0.0 ? C - alpha(i) : alpha(i);
            const double room_j = y(j) > 0.0 ? alpha(j) : C - alpha(j);
            d = std::min({d, room_i, room_j});
            alpha(i) = d == room_i ? (y(i) > 0.0 ? C : 0.0) : alpha(i) + y(i) * d;
            alpha(j) = d == room_j ? (y(j) > 0.0 ? 0.0 : C) : alpha(j) - y(j) * d;
            set_masks(i);
            set_masks(j);
            f -= d * (ki - kj).array();
        }
        // Intercept from the free support vectors, or the middle of the feasible interval.
        double b_sum = 0.0;
        int n_free = 0, n_sv = 0;
        for (Eigen::Index t = 0; t < n; ++t) {
            if (!(alpha(t) > 0.0)) continue;
            n_sv++;
            if (alpha(t) < C) { b_sum += f(t); n_free++; }
        }
        const double b = n_free > 0 ? b_sum / n_free : 0.5 * (upper + lower);
        std::vector<int> y_pred(static_cast<size_t>(n), 0);
        // The decision value of row t is y_t (Qa)_t + b = y_t - f_t + b.
        for (Eigen::Index t = 0; t < n; ++t) y_pred[static_cast<size_t>(t)] = y(t) - f(t) + b >= 0.0 ? 1 : 0;
        const double objective = -0.5 * alpha.dot((y.array() * f + 1.0).matrix());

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
            {"Converged", converged ? std::string("Yes") : std::string("No")},
            {"Optimizer Steps", iterations},
            {"Intercept (Standardized X)", b},
            {"Training Accuracy (%)", 100.0 * acc}
        };

        if (rbf) sm.rows.insert(sm.rows.begin() + 2, {"Gamma", gamma});

        ProcedureOutput out;
        if (!converged) {
            out.warnings.push_back("The SVM did not converge: the optimizer reached its limit of " +
                                   std::to_string(iterations) + " steps (remaining optimality gap " +
                                   fmt_num(upper - lower, 3) + ", required " + fmt_num(kTolerance, 3) +
                                   "). The weights, support vectors and accuracy are approximate. " +
                                   "Use a smaller C, fewer rows or a higher maximum number of steps.");
        }
        if (!rbf) {
            const Eigen::VectorXd w = sx.Z.transpose() * (alpha.array() * y.array()).matrix();
            TableOutput wt;
            wt.key = "weights";
            wt.title = "Linear Weights (Standardized X)";
            wt.headers = {"Variable", "Weight"};
            for (Eigen::Index j = 0; j < p; ++j) {
                wt.rows.push_back({cxy.x_names[static_cast<size_t>(j)], w(j)});
                out.scalars["w_" + std::to_string(j + 1)] = w(j);
            }
            out.tables.push_back(std::move(wt));
        }
        out.scalars["intercept"] = b;
        out.scalars["objective"] = objective;
        out.scalars["iterations"] = static_cast<double>(iterations);
        out.scalars["converged"] = converged ? 1.0 : 0.0;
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
            {"holdout_pct", "Holdout for Testing (%)", OptionKind::Double, 0.0, 0.0, 50.0, true, {}, "Share of rows kept out of training and used to measure accuracy"},
            {"seed", "Random Seed", OptionKind::Int, 42, 0, 1000000, true, {}, "RNG seed"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Network Summary", OutputKind::Table, true, {}},
            {"classification", "Confusion Matrix", OutputKind::Table, true, {}},
            {"test_classification", "Holdout Confusion Matrix", OutputKind::Table, true, {}},
            {"loss_plot", "Training Loss Curve", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {{"predicted", "Predicted Class", "NN_PRED", "Predicted class"}};
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto cxy_res = extract_class_xy(db, req, "Y", req.input_list("X"), 6);
        if (!cxy_res) return cxy_res.error();
        const auto& cxy = cxy_res.value();
        const Eigen::Index n_all = cxy.X.rows();
        const Eigen::Index D = cxy.X.cols();
        const Eigen::Index C = static_cast<Eigen::Index>(cxy.classes.size());
        if (C < 2) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "NNCLASS requires at least 2 classes.");
        }
        const Eigen::Index H = static_cast<Eigen::Index>(std::clamp(req.option_int("hidden_units", 8), 2, 64));
        const int epochs = std::clamp(req.option_int("epochs", 250), 20, 2000);
        const double lr = std::clamp(req.option_double("learning_rate", 0.03), 1e-4, 0.5);
        std::mt19937_64 rng(static_cast<uint64_t>(std::max(0, req.option_int("seed", 42))));
        std::normal_distribution<double> nd(0.0, 1.0);

        // Rows held out for testing; the scaling comes from the training rows only.
        const double holdout = req.option_double("holdout_pct", 0.0);
        if (!(holdout >= 0.0 && holdout <= 50.0)) return invalid_argument("NNCLASS: the holdout must be between 0 and 50%.");
        std::vector<bool> held(static_cast<size_t>(n_all), false);
        std::vector<Eigen::Index> train(static_cast<size_t>(n_all));
        std::iota(train.begin(), train.end(), Eigen::Index{0});
        const auto n_test = static_cast<size_t>(std::llround(holdout / 100.0 * static_cast<double>(n_all)));
        if (n_test > 0) {
            std::mt19937_64 split_rng(rng());
            std::shuffle(train.begin(), train.end(), split_rng);
            for (size_t i = train.size() - n_test; i < train.size(); ++i) held[static_cast<size_t>(train[i])] = true;
            train.resize(train.size() - n_test);
            std::sort(train.begin(), train.end());
        }
        const Eigen::Index n = static_cast<Eigen::Index>(train.size());
        std::vector<int> y_train;
        for (Eigen::Index i : train) y_train.push_back(cxy.y_idx[static_cast<size_t>(i)]);
        if (std::set<int>(y_train.begin(), y_train.end()).size() < static_cast<size_t>(C)) {
            return invalid_argument("NNCLASS: a class has no rows left for training. Use a smaller holdout.");
        }
        const Standardization sx = standardize_matrix(cxy.X(train, Eigen::placeholders::all));
        const Eigen::MatrixXd Z_all = (cxy.X.rowwise() - sx.mean.transpose()).array().rowwise() / sx.sd.transpose().array();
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
            job.throw_if_cancelled();
            // Forward
            Eigen::MatrixXd A1 = ((sx.Z * W1).rowwise() + b1).array().tanh().matrix();
            Eigen::MatrixXd Logits = (A1 * W2).rowwise() + b2;
            Eigen::MatrixXd Probs(n, C);
            double loss = 0.0;
            for (Eigen::Index i = 0; i < n; ++i) {
                Eigen::VectorXd row = Logits.row(i).transpose();
                const double lse = log_sum_exp(row);
                for (Eigen::Index c = 0; c < C; ++c) Probs(i, c) = std::exp(row(c) - lse);
                loss -= row(y_train[static_cast<size_t>(i)]) - lse;
            }
            loss = loss * inv_n + 0.5 * wd * (W1.squaredNorm() + W2.squaredNorm());
            final_loss = loss;
            ep_x.push_back(static_cast<double>(ep));
            loss_y.push_back(loss);

            // Backward
            Eigen::MatrixXd dZ2 = Probs;
            for (Eigen::Index i = 0; i < n; ++i) dZ2(i, y_train[static_cast<size_t>(i)]) -= 1.0;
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
        Eigen::MatrixXd A1 = ((Z_all * W1).rowwise() + b1).array().tanh().matrix();
        Eigen::MatrixXd Logits = (A1 * W2).rowwise() + b2;
        std::vector<int> y_pred(static_cast<size_t>(n_all), 0);
        std::vector<int> train_pred(static_cast<size_t>(n_all), -1), test_pred(static_cast<size_t>(n_all), -1);
        for (Eigen::Index i = 0; i < n_all; ++i) {
            Eigen::Index best_c = 0;
            Logits.row(i).maxCoeff(&best_c);
            const auto r = static_cast<size_t>(i);
            y_pred[r] = static_cast<int>(best_c);
            (held[r] ? test_pred : train_pred)[r] = y_pred[r];
        }
        double acc = 0.0, test_acc = std::numeric_limits<double>::quiet_NaN();
        TableOutput cm = make_confusion_table("classification", "Neural Network Confusion Matrix (Training Rows)", cxy.classes, cxy.y_idx, train_pred, acc);
        TableOutput tm;
        if (n_test > 0) {
            tm = make_confusion_table("test_classification", "Neural Network Confusion Matrix (Holdout Rows)", cxy.classes, cxy.y_idx, test_pred, test_acc);
        } else {
            cm.footnotes.push_back("Accuracy on the training rows is optimistic. Set a holdout to test on unseen rows.");
        }

        TableOutput sm;
        sm.key = "summary";
        sm.title = "MLP Network Summary";
        sm.headers = {"Parameter", "Value"};
        sm.rows = {
            {"Architecture", std::to_string(D) + " -> " + std::to_string(H) + " (tanh) -> " + std::to_string(C) + " (softmax)"},
            {"Epochs", static_cast<int64_t>(epochs)},
            {"Final Cross-Entropy Loss", final_loss},
            {"Training Accuracy (%)", 100.0 * acc},
            {"Training Rows", static_cast<int64_t>(n)}
        };
        if (n_test > 0) {
            sm.rows.push_back({"Holdout Rows", static_cast<int64_t>(n_test)});
            sm.rows.push_back({"Holdout Accuracy (%)", 100.0 * test_acc});
        }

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
        if (n_test > 0) {
            out.scalars["test_accuracy"] = test_acc;
            out.tables.push_back(std::move(tm));
        }
        out.saveable_columns.push_back(make_saved_text("predicted", "NN_PRED", cxy.max_rows, cxy.rows,
                                                       class_labels(y_pred, cxy.classes), "Neural network prediction"));
        out.plots.push_back(std::move(lp));
        out.analysis_summary = out.title + (n_test > 0 ? ": Holdout Accuracy = " + fmt_num(100.0 * test_acc, 3) + "%"
                                                       : std::string(":")) +
                               (n_test > 0 ? ", " : " ") + "Training Accuracy = " + fmt_num(100.0 * acc, 3) +
                               "%, Final Loss = " + fmt_num(final_loss, 4);
        job.report_progress(1.0, "Done");
        return out;
    }
};

// -----------------------------------------------------------------------------
// UTF-8 tokenizer
// -----------------------------------------------------------------------------

// Next code point of s; an invalid byte is taken as Latin-1.
char32_t next_code_point(const std::string& s, size_t& pos) {
    const auto byte = [&](size_t i) { return static_cast<unsigned char>(s[i]); };
    const unsigned char lead = byte(pos);
    const size_t len = lead < 0x80 ? 1 : (lead >> 5) == 0x6 ? 2 : (lead >> 4) == 0xE ? 3 : (lead >> 3) == 0x1E ? 4 : 0;
    if (len == 0 || pos + len > s.size()) return static_cast<char32_t>(byte(pos++));
    char32_t cp = len == 1 ? lead : lead & (0xFFu >> (len + 1));
    for (size_t i = 1; i < len; ++i) {
        if ((byte(pos + i) & 0xC0) != 0x80) return static_cast<char32_t>(byte(pos++));
        cp = (cp << 6) | (byte(pos + i) & 0x3Fu);
    }
    pos += len;
    return cp;
}

void append_utf8(std::string& out, char32_t cp) {
    const auto put = [&](char32_t v) { out.push_back(static_cast<char>(static_cast<unsigned char>(v))); };
    if (cp < 0x80) {
        put(cp);
    } else if (cp < 0x800) {
        put(0xC0 | (cp >> 6));
        put(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        put(0xE0 | (cp >> 12));
        put(0x80 | ((cp >> 6) & 0x3F));
        put(0x80 | (cp & 0x3F));
    } else {
        put(0xF0 | (cp >> 18));
        put(0x80 | ((cp >> 12) & 0x3F));
        put(0x80 | ((cp >> 6) & 0x3F));
        put(0x80 | (cp & 0x3F));
    }
}

bool is_digit(char32_t c) { return c >= U'0' && c <= U'9'; }

// Everything outside ASCII is part of a word except punctuation, spaces and symbols.
bool is_word_char(char32_t c) {
    if (c < 0x80) return is_digit(c) || (c >= U'a' && c <= U'z') || (c >= U'A' && c <= U'Z');
    if (c < 0xC0) return c == 0xAA || c == 0xB5 || c == 0xBA;
    if (c == 0xD7 || c == 0xF7) return false;
    if (c >= 0x2000 && c <= 0x2BFF) return (c >= 0x2070 && c <= 0x209F) || (c >= 0x2100 && c <= 0x218F);
    if ((c >= 0x3000 && c <= 0x3004) || (c >= 0x3008 && c <= 0x3020)) return false;
    if ((c >= 0xE000 && c <= 0xF8FF) || (c >= 0xFE00 && c <= 0xFE6F) || c == 0xFEFF) return false;
    if ((c >= 0xFF00 && c <= 0xFF0F) || (c >= 0xFF1A && c <= 0xFF20) || c == 0xFFFD) return false;
    return c < 0x1F000 || c >= 0x20000;
}

// Lower case for Latin, Greek and Cyrillic letters.
char32_t to_lower(char32_t c) {
    if (c < 0x80) return c >= U'A' && c <= U'Z' ? c + 32 : c;
    if (c >= 0xC0 && c <= 0xDE) return c == 0xD7 ? c : c + 32;
    if (c == 0x130) return U'i';
    if (c == 0x178) return 0xFF;
    if ((c >= 0x139 && c <= 0x148) || (c >= 0x179 && c <= 0x17E)) return (c & 1u) ? c + 1 : c;
    if ((c >= 0x100 && c <= 0x137) || (c >= 0x14A && c <= 0x177)) return (c & 1u) ? c : c + 1;
    if (c == 0x218 || c == 0x21A) return c + 1;
    if (c == 0x386) return 0x3AC;
    if (c >= 0x388 && c <= 0x38A) return c + 37;
    if (c == 0x38C) return 0x3CC;
    if (c == 0x38E || c == 0x38F) return c + 63;
    if (c >= 0x391 && c <= 0x3AB && c != 0x3A2) return c + 32;
    if (c >= 0x400 && c <= 0x40F) return c + 80;
    if (c >= 0x410 && c <= 0x42F) return c + 32;
    if (c == 0x1E9E) return 0xDF;
    return c;
}

struct Token {
    std::string text;
    size_t length{0};  // in characters
};

// Lower-case words. An apostrophe inside a word ("don't") and a decimal point or comma inside a
// number ("1.5") belong to the token.
std::vector<Token> tokenize(const std::string& s) {
    std::vector<char32_t> cps;
    for (size_t pos = 0; pos < s.size();) cps.push_back(next_code_point(s, pos));
    std::vector<Token> tokens;
    Token tok;
    for (size_t i = 0; i < cps.size(); ++i) {
        char32_t c = cps[i];
        if (!is_word_char(c)) {
            const bool inside = tok.length > 0 && i + 1 < cps.size() && is_word_char(cps[i + 1]);
            const bool apostrophe = (c == U'\'' || c == 0x2019) && inside && !is_digit(cps[i - 1]) && !is_digit(cps[i + 1]);
            const bool decimal = (c == U'.' || c == U',') && inside && is_digit(cps[i - 1]) && is_digit(cps[i + 1]);
            if (!apostrophe && !decimal) {
                if (tok.length > 0) tokens.push_back(std::move(tok));
                tok = Token{};
                continue;
            }
            if (apostrophe) c = U'\'';
        }
        append_utf8(tok.text, to_lower(c));
        tok.length++;
    }
    if (tok.length > 0) tokens.push_back(std::move(tok));
    return tokens;
}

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
        std::vector<size_t> doc_row;
        std::unordered_map<std::string, int> total_tf;
        std::unordered_map<std::string, int> doc_freq;
        size_t total_tokens = 0;

        for (size_t r = 0; r < col->size(); ++r) {
            if (r % 1024 == 0) job.throw_if_cancelled();
            if (req.is_row_excluded(r) || col->is_missing(r)) continue;
            std::unordered_map<std::string, int> tf;
            for (const Token& tok : tokenize(col->as_string(r))) {
                if (tok.length < min_len || (rm_stop && kStop.contains(tok.text))) continue;
                tf[tok.text]++;
                total_tf[tok.text]++;
                total_tokens++;
            }
            if (!tf.empty()) {
                for (const auto& [term, cnt] : tf) {
                    (void)cnt;
                    doc_freq[term]++;
                }
                doc_tf.push_back(std::move(tf));
                doc_row.push_back(r + 1);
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
            if (a.tf != b.tf) return a.tf > b.tf;
            return a.term < b.term;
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
        for (size_t j = 0; j < n_sim; ++j) sim.headers.push_back("Row " + std::to_string(doc_row[j]));
        for (size_t i = 0; i < n_sim; ++i) {
            std::vector<CellValue> row = {"Row " + std::to_string(doc_row[i])};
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
