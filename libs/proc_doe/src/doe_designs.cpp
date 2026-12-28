#include "doe_designs.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>

namespace st::proc::doe {

namespace {

std::string mask_to_letters(uint32_t mask, const std::vector<std::string>& names) {
    std::string out;
    for (int b = 0; b < 32; ++b) {
        if (mask & (1u << b)) {
            if (!out.empty()) out += "*";
            if (static_cast<size_t>(b) < names.size()) out += names[static_cast<size_t>(b)];
            else out += make_default_factor_name(b);
        }
    }
    return out;
}

int popcount32(uint32_t x) {
    int c = 0;
    while (x != 0u) {
        x &= (x - 1u);
        ++c;
    }
    return c;
}

std::string roman_resolution(int r) {
    switch (r) {
        case 3: return "III";
        case 4: return "IV";
        case 5: return "V";
        case 6: return "VI";
        case 7: return "VII";
        case 8: return "VIII";
        default: return (r > 0) ? std::to_string(r) : "Full";
    }
}

void init_order_vectors(DesignMatrix& dm, const std::string& ptype = "Factorial") {
    const int n = dm.n_runs();
    dm.std_order.resize(static_cast<size_t>(n));
    dm.run_order.resize(static_cast<size_t>(n));
    dm.block.resize(static_cast<size_t>(n), 1);
    dm.point_type.resize(static_cast<size_t>(n), ptype);
    for (int i = 0; i < n; ++i) {
        dm.std_order[static_cast<size_t>(i)] = i + 1;
        dm.run_order[static_cast<size_t>(i)] = i + 1;
    }
}

void append_rows(DesignMatrix& dm, const Eigen::MatrixXd& extra, const std::string& ptype, int blk = 1) {
    const int old_n = dm.n_runs();
    const int add_n = static_cast<int>(extra.rows());
    if (add_n <= 0) return;
    const int k = static_cast<int>(extra.cols());
    Eigen::MatrixXd merged(old_n + add_n, k);
    if (old_n > 0) merged.topRows(old_n) = dm.coded;
    merged.bottomRows(add_n) = extra;
    dm.coded = std::move(merged);
    for (int i = 0; i < add_n; ++i) {
        dm.std_order.push_back(old_n + i + 1);
        dm.run_order.push_back(old_n + i + 1);
        dm.block.push_back(blk);
        dm.point_type.push_back(ptype);
    }
}

void append_center_points(DesignMatrix& dm, int n_center, int blk = 1) {
    if (n_center <= 0) return;
    const int k = dm.n_factors();
    Eigen::MatrixXd centers = Eigen::MatrixXd::Zero(n_center, k);
    if (dm.is_mixture && k > 0) {
        centers.setConstant(1.0 / static_cast<double>(k));
    }
    append_rows(dm, centers, "Center", blk);
    dm.n_center_points += n_center;
}

void replicate_design(DesignMatrix& dm, int reps) {
    if (reps <= 1) return;
    const int n = dm.n_runs();
    const int k = static_cast<int>(dm.coded.cols());
    Eigen::MatrixXd new_coded(n * reps, k);
    std::vector<int> new_std, new_run, new_blk;
    std::vector<std::string> new_pt;
    std::vector<std::vector<std::string>> new_txt(dm.text_values.size());

    int idx = 0;
    for (int r = 0; r < reps; ++r) {
        for (int i = 0; i < n; ++i) {
            new_coded.row(idx) = dm.coded.row(i);
            new_std.push_back(idx + 1);
            new_run.push_back(idx + 1);
            new_blk.push_back((static_cast<size_t>(i) < dm.block.size()) ? dm.block[static_cast<size_t>(i)] : 1);
            new_pt.push_back((static_cast<size_t>(i) < dm.point_type.size()) ? dm.point_type[static_cast<size_t>(i)] : "Run");
            for (size_t j = 0; j < dm.text_values.size(); ++j) {
                if (!dm.text_values[j].empty()) {
                    new_txt[j].push_back(dm.text_values[j][static_cast<size_t>(i)]);
                }
            }
            ++idx;
        }
    }
    dm.coded = std::move(new_coded);
    dm.std_order = std::move(new_std);
    dm.run_order = std::move(new_run);
    dm.block = std::move(new_blk);
    dm.point_type = std::move(new_pt);
    dm.text_values = std::move(new_txt);
}

bool is_prime(int q) {
    if (q < 2) return false;
    for (int d = 2; d * d <= q; ++d) {
        if (q % d == 0) return false;
    }
    return true;
}

Eigen::MatrixXd paley_conference_prime(int q) {
    const int m = q + 1;
    std::vector<int> chi(static_cast<size_t>(q), -1);
    chi[0] = 0;
    for (int a = 1; a < q; ++a) {
        chi[static_cast<size_t>((a * a) % q)] = 1;
    }
    Eigen::MatrixXd C = Eigen::MatrixXd::Zero(m, m);
    const double sgn = ((q % 4) == 1) ? 1.0 : -1.0;
    for (int j = 1; j < m; ++j) {
        C(0, j) = 1.0;
        C(j, 0) = sgn;
    }
    for (int i = 1; i < m; ++i) {
        for (int j = 1; j < m; ++j) {
            if (i != j) {
                const int diff = ((j - i) % q + q) % q;
                C(i, j) = static_cast<double>(chi[static_cast<size_t>(diff)]);
            }
        }
    }
    return C;
}

Eigen::MatrixXd conference_matrix_10() {
    // Verified GF(9) = GF(3)[x]/(x^2 + 1) Paley conference matrix of order 10
    static constexpr int kChi[9] = {0, 1, 1, 1, -1, -1, 1, -1, -1};
    Eigen::MatrixXd C = Eigen::MatrixXd::Zero(10, 10);
    for (int j = 1; j < 10; ++j) {
        C(0, j) = 1.0;
        C(j, 0) = 1.0;
    }
    for (int i = 0; i < 9; ++i) {
        const int ia = i / 3;
        const int ib = i % 3;
        for (int j = 0; j < 9; ++j) {
            if (i != j) {
                const int ja = j / 3;
                const int jb = j % 3;
                const int da = (ja - ia + 3) % 3;
                const int db = (jb - ib + 3) % 3;
                C(i + 1, j + 1) = static_cast<double>(kChi[da * 3 + db]);
            }
        }
    }
    return C;
}

void generate_simplex_tuples(int q, int remaining, int pos, std::vector<int>& cur,
                             std::vector<std::vector<int>>& out) {
    if (pos == q - 1) {
        cur[static_cast<size_t>(pos)] = remaining;
        out.push_back(cur);
        return;
    }
    for (int v = 0; v <= remaining; ++v) {
        cur[static_cast<size_t>(pos)] = v;
        generate_simplex_tuples(q, remaining - v, pos + 1, cur, out);
    }
}

void generate_mixed_product(const std::vector<int>& levels, size_t depth,
                            std::vector<int>& cur, std::vector<std::vector<int>>& out) {
    if (depth == levels.size()) {
        out.push_back(cur);
        return;
    }
    for (int v = 0; v < levels[depth]; ++v) {
        cur[depth] = v;
        generate_mixed_product(levels, depth + 1, cur, out);
    }
}

// Compute log det(X^T X) stably via LDLT / eigenvalue solver
double compute_log_det_xtx(const Eigen::MatrixXd& X, bool& ok) {
    const Eigen::MatrixXd XtX = X.transpose() * X;
    Eigen::LDLT<Eigen::MatrixXd> ldlt(XtX);
    if (ldlt.info() != Eigen::Success) {
        ok = false;
        return -std::numeric_limits<double>::infinity();
    }
    const Eigen::VectorXd D = ldlt.vectorD();
    double logdet = 0.0;
    for (Eigen::Index i = 0; i < D.size(); ++i) {
        if (D(i) <= 1e-12) {
            ok = false;
            return -std::numeric_limits<double>::infinity();
        }
        logdet += std::log(D(i));
    }
    ok = true;
    return logdet;
}

double compute_optimal_score(const Eigen::MatrixXd& X1,
                             const Eigen::MatrixXd& X2,
                             const std::string& criterion,
                             double alias_weight,
                             bool& ok) {
    const int p = static_cast<int>(X1.cols());
    const Eigen::MatrixXd XtX = X1.transpose() * X1;
    Eigen::LDLT<Eigen::MatrixXd> ldlt(XtX);
    if (ldlt.info() != Eigen::Success) {
        ok = false;
        return -std::numeric_limits<double>::infinity();
    }
    const Eigen::VectorXd D = ldlt.vectorD();
    double logdet = 0.0;
    for (Eigen::Index i = 0; i < D.size(); ++i) {
        if (D(i) <= 1e-12) {
            ok = false;
            return -std::numeric_limits<double>::infinity();
        }
        logdet += std::log(D(i));
    }
    ok = true;
    const std::string c = lower_copy(criterion);
    if (c == "d") {
        return logdet;
    }
    const Eigen::MatrixXd inv_XtX = ldlt.solve(Eigen::MatrixXd::Identity(p, p));
    if (c == "a") {
        return -inv_XtX.trace();
    }
    if (c == "i" || c == "g") {
        double sum_h = 0.0;
        double max_h = 0.0;
        for (Eigen::Index i = 0; i < X1.rows(); ++i) {
            const Eigen::VectorXd xi = X1.row(i).transpose();
            const double h = xi.dot(inv_XtX * xi);
            sum_h += h;
            if (h > max_h) max_h = h;
        }
        return (c == "g") ? -max_h : -(sum_h / static_cast<double>(X1.rows()));
    }
    // Alias-optimal: balance D-efficiency (logdet / p) and negative alias trace
    double alias_pen = 0.0;
    if (X2.cols() > 0) {
        const Eigen::MatrixXd A = inv_XtX * (X1.transpose() * X2);
        alias_pen = A.squaredNorm() / static_cast<double>(p * X2.cols());
    }
    return (1.0 - alias_weight) * (logdet / static_cast<double>(p)) - alias_weight * alias_pen;
}

Eigen::MatrixXd build_candidate_set(int k, int levels, bool is_mixture, uint32_t seed) {
    if (is_mixture) {
        const int deg = (k <= 4) ? 4 : ((k <= 6) ? 3 : 2);
        std::vector<int> cur(static_cast<size_t>(k), 0);
        std::vector<std::vector<int>> tuples;
        generate_simplex_tuples(k, deg, 0, cur, tuples);
        // Add centroid and axial points
        Eigen::MatrixXd cand(static_cast<Eigen::Index>(tuples.size() + 1 + k), k);
        for (size_t i = 0; i < tuples.size(); ++i) {
            for (int j = 0; j < k; ++j) {
                cand(static_cast<Eigen::Index>(i), j) = static_cast<double>(tuples[i][static_cast<size_t>(j)]) / static_cast<double>(deg);
            }
        }
        const Eigen::Index cen_row = static_cast<Eigen::Index>(tuples.size());
        cand.row(cen_row).setConstant(1.0 / static_cast<double>(k));
        for (int j = 0; j < k; ++j) {
            const Eigen::Index r = cen_row + 1 + j;
            cand.row(r).setConstant(0.5 / static_cast<double>(k));
            cand(r, j) += 0.5;
        }
        return cand;
    }

    const int lvl = std::clamp(levels, 2, 3);
    double total = std::pow(static_cast<double>(lvl), static_cast<double>(k));
    if (total <= 1200.0) {
        std::vector<int> lvls(static_cast<size_t>(k), lvl);
        std::vector<int> cur(static_cast<size_t>(k), 0);
        std::vector<std::vector<int>> grid;
        generate_mixed_product(lvls, 0, cur, grid);
        Eigen::MatrixXd cand(static_cast<Eigen::Index>(grid.size()), k);
        for (size_t i = 0; i < grid.size(); ++i) {
            for (int j = 0; j < k; ++j) {
                if (lvl == 2) {
                    cand(static_cast<Eigen::Index>(i), j) = (grid[i][static_cast<size_t>(j)] == 0) ? -1.0 : 1.0;
                } else {
                    cand(static_cast<Eigen::Index>(i), j) = static_cast<double>(grid[i][static_cast<size_t>(j)] - 1);
                }
            }
        }
        return cand;
    }

    // Large k: deterministic structured candidate set (random corners + axial + center + random interior)
    const int n_cand = 400;
    Eigen::MatrixXd cand(n_cand, k);
    std::mt19937 rng(seed + 1337u);
    std::uniform_int_distribution<int> dist(0, lvl - 1);
    cand.row(0).setZero();
    int r = 1;
    for (int j = 0; j < k && r + 1 < n_cand; ++j) {
        cand.row(r).setZero();
        cand(r, j) = -1.0;
        ++r;
        cand.row(r).setZero();
        cand(r, j) = 1.0;
        ++r;
    }
    for (; r < n_cand; ++r) {
        for (int j = 0; j < k; ++j) {
            const int v = dist(rng);
            cand(r, j) = (lvl == 2) ? (v == 0 ? -1.0 : 1.0) : static_cast<double>(v - 1);
        }
    }
    return cand;
}

}  // namespace

std::vector<uint32_t> classic_fractional_generators(int k, int p, int& out_resolution) {
    out_resolution = k;
    if (p <= 0) return {};

    // Standard minimum-aberration / maximum-resolution Box-Hunter-Hunter generators
    // Bit i represents base factor i (0='A', 1='B', ...).
    auto b = [](std::initializer_list<int> idx) -> uint32_t {
        uint32_t m = 0;
        for (int i : idx) m |= (1u << i);
        return m;
    };

    const int q = k - p;  // number of base factors
    std::vector<uint32_t> gens;

    if (k == 3 && p == 1)      gens = {b({0,1})};                          // III: C=AB
    else if (k == 4 && p == 1) gens = {b({0,1,2})};                        // IV: D=ABC
    else if (k == 5 && p == 1) gens = {b({0,1,2,3})};                      // V: E=ABCD
    else if (k == 5 && p == 2) gens = {b({0,1}), b({0,2})};                // III: D=AB, E=AC
    else if (k == 6 && p == 1) gens = {b({0,1,2,3,4})};                    // VI: F=ABCDE
    else if (k == 6 && p == 2) gens = {b({0,1,2}), b({1,2,3})};            // IV: E=ABC, F=BCD
    else if (k == 6 && p == 3) gens = {b({0,1}), b({0,2}), b({1,2})};      // III: D=AB, E=AC, F=BC
    else if (k == 7 && p == 1) gens = {b({0,1,2,3,4,5})};                  // VII
    else if (k == 7 && p == 2) gens = {b({0,1,2,3}), b({0,1,3,4})};        // IV
    else if (k == 7 && p == 3) gens = {b({0,1,2}), b({1,2,3}), b({0,2,3})};// IV
    else if (k == 7 && p == 4) gens = {b({0,1}), b({0,2}), b({1,2}), b({0,1,2})}; // III
    else if (k == 8 && p == 2) gens = {b({0,1,2,3}), b({0,1,4,5})};        // V
    else if (k == 8 && p == 3) gens = {b({0,1,2}), b({0,1,3}), b({1,2,3,4})}; // IV
    else if (k == 8 && p == 4) gens = {b({1,2,3}), b({0,2,3}), b({0,1,2}), b({0,1,3})}; // IV
    else if (k == 9 && p == 3) gens = {b({0,1,2,3}), b({0,1,4,5}), b({0,2,3,4,5})}; // IV
    else if (k == 9 && p == 4) gens = {b({1,2,3}), b({0,2,3}), b({0,1,3,4}), b({0,1,2,4})}; // IV
    else if (k == 9 && p == 5) gens = {b({0,1}), b({0,2}), b({1,2}), b({0,3}), b({1,3})}; // III
    else if (k == 10 && p == 5) gens = {b({0,1,2,3}), b({0,1,2,4}), b({0,1,3,4}), b({0,2,3,4}), b({1,2,3,4})}; // IV
    else if (k == 11 && p == 7) {
        gens = {b({0,1}), b({0,2}), b({1,2}), b({0,3}), b({1,3}), b({2,3}), b({0,1,2})}; // III
    } else {
        // General fallback: enumerate subsets of base factors of size >= 2, longest first
        std::vector<uint32_t> pool;
        const uint32_t max_m = (q < 16) ? (1u << q) : (1u << 16);
        for (uint32_t m = 1; m < max_m; ++m) {
            if (popcount32(m) >= 2) pool.push_back(m);
        }
        std::sort(pool.begin(), pool.end(), [](uint32_t x, uint32_t y) {
            return popcount32(x) > popcount32(y);
        });
        for (uint32_t m : pool) {
            if (static_cast<int>(gens.size()) >= p) break;
            gens.push_back(m);
        }
    }

    // Compute exact design resolution = minimum word length in defining relation group
    int min_word = k + 1;
    const int ng = static_cast<int>(gens.size());
    if (ng > 0 && ng <= 12) {
        const uint32_t total_words = 1u << ng;
        for (uint32_t s = 1; s < total_words; ++s) {
            uint32_t base_mask = 0;
            int gen_cnt = 0;
            for (int g = 0; g < ng; ++g) {
                if (s & (1u << g)) {
                    base_mask ^= gens[static_cast<size_t>(g)];
                    ++gen_cnt;
                }
            }
            const int word_len = popcount32(base_mask) + gen_cnt;
            if (word_len < min_word) min_word = word_len;
        }
    }
    out_resolution = (min_word <= k) ? min_word : k;
    return gens;
}

DesignMatrix generate_factorial_2level(const FactorialOptions& opt) {
    const int k = std::clamp(opt.k, 1, 14);
    int p = std::clamp(opt.p, 0, std::max(0, k - 2));
    if (k == 1) p = 0;
    const int q = k - p;
    const int n_base = 1 << q;

    DesignMatrix dm;
    dm.factor_names = opt.factor_names;
    while (static_cast<int>(dm.factor_names.size()) < k) {
        dm.factor_names.push_back(make_default_factor_name(static_cast<int>(dm.factor_names.size())));
    }
    dm.factor_names.resize(static_cast<size_t>(k));
    dm.low_vals = opt.low_vals;
    dm.high_vals = opt.high_vals;
    fill_default_bounds(dm);

    int res_num = 0;
    const auto gens = classic_fractional_generators(k, p, res_num);
    if (p == 0) {
        dm.design_name = "Full Factorial 2^" + std::to_string(k);
        dm.design_type = "Full 2^k Factorial";
        dm.resolution = "Full";
        dm.default_model_order = (k >= 2) ? 2 : 1;
    } else {
        dm.design_name = "Fractional Factorial 2^(" + std::to_string(k) + "-" + std::to_string(p) + ")";
        dm.design_type = "Fractional 2^(k-p) Factorial";
        dm.resolution = roman_resolution(res_num);
        dm.default_model_order = (res_num >= 5) ? 2 : 1;
        for (int g = 0; g < p; ++g) {
            dm.generators.push_back(dm.factor_names[static_cast<size_t>(q + g)] + " = " +
                                    mask_to_letters(gens[static_cast<size_t>(g)], dm.factor_names));
            const uint32_t w = gens[static_cast<size_t>(g)] | (1u << (q + g));
            dm.defining_relation.push_back("I = " + mask_to_letters(w, dm.factor_names));
        }
        // Discover main-effect aliases with 2FI for fractional designs
        if (k <= 11 && res_num <= 4) {
            for (int f = 0; f < k; ++f) {
                std::string rhs;
                const uint32_t fm = 1u << f;
                for (int a = 0; a < k; ++a) {
                    if (a == f) continue;
                    for (int b = a + 1; b < k; ++b) {
                        if (b == f) continue;
                        const uint32_t pair = (1u << a) | (1u << b);
                        const uint32_t word = fm ^ pair;
                        // Check if word belongs to defining relation subgroup
                        for (uint32_t s = 1; s < (1u << p); ++s) {
                            uint32_t gw = 0;
                            for (int g = 0; g < p; ++g) {
                                if (s & (1u << g)) gw ^= (gens[static_cast<size_t>(g)] | (1u << (q + g)));
                            }
                            if (gw == word) {
                                if (!rhs.empty()) rhs += " + ";
                                rhs += dm.factor_names[static_cast<size_t>(a)] + "*" + dm.factor_names[static_cast<size_t>(b)];
                                break;
                            }
                        }
                    }
                }
                if (!rhs.empty()) {
                    dm.alias_lines.push_back("[" + dm.factor_names[static_cast<size_t>(f)] + "] = " +
                                             dm.factor_names[static_cast<size_t>(f)] + " + " + rhs);
                }
            }
        }
    }

    dm.coded.resize(n_base, k);
    for (int i = 0; i < n_base; ++i) {
        for (int j = 0; j < q; ++j) {
            dm.coded(i, j) = ((i >> j) & 1) ? 1.0 : -1.0;
        }
        for (int g = 0; g < p; ++g) {
            double prod = 1.0;
            const uint32_t m = gens[static_cast<size_t>(g)];
            for (int j = 0; j < q; ++j) {
                if (m & (1u << j)) prod *= dm.coded(i, j);
            }
            dm.coded(i, q + g) = prod;
        }
    }
    init_order_vectors(dm, "Factorial");

    // Confound blocks with highest-order interaction when blocking requested
    const int n_blocks = std::clamp(opt.blocks, 1, std::max(1, n_base / 2));
    if (n_blocks == 2 && k >= 2) {
        for (int i = 0; i < n_base; ++i) {
            double prod = 1.0;
            for (int j = 0; j < k; ++j) prod *= dm.coded(i, j);
            dm.block[static_cast<size_t>(i)] = (prod > 0.0) ? 1 : 2;
        }
    } else if (n_blocks > 1) {
        assign_balanced_blocks(dm, n_blocks);
    }

    replicate_design(dm, std::max(1, opt.replicates));
    if (opt.center_points > 0) {
        if (n_blocks > 1) {
            for (int b = 1; b <= n_blocks; ++b) {
                append_center_points(dm, opt.center_points, b);
            }
        } else {
            append_center_points(dm, opt.center_points, 1);
        }
    }
    sync_natural_from_coded(dm);
    if (opt.randomize) randomize_design(dm, opt.seed);
    return dm;
}

DesignMatrix generate_plackett_burman(int k,
                                      int center_points,
                                      bool randomize,
                                      uint32_t seed,
                                      const std::vector<std::string>& names) {
    k = std::clamp(k, 2, 23);
    int N = 8;
    std::vector<int> gen;
    if (k <= 7) {
        N = 8;
        gen = {1, 1, 1, -1, 1, -1, -1};
    } else if (k <= 11) {
        N = 12;
        gen = {1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1};
    } else if (k <= 15) {
        N = 16;
        gen = {1, 1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, -1, -1};
    } else if (k <= 19) {
        N = 20;
        gen = {1, 1, -1, -1, 1, 1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, 1, 1, -1};
    } else {
        N = 24;
        gen = {1, 1, 1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, -1, -1, -1};
    }
    const int m = N - 1;

    DesignMatrix dm;
    dm.design_name = "Plackett-Burman (N=" + std::to_string(N) + ", k=" + std::to_string(k) + ")";
    dm.design_type = "Plackett-Burman Screening";
    dm.resolution = "III";
    dm.default_model_order = 1;
    dm.factor_names = names;
    while (static_cast<int>(dm.factor_names.size()) < k) {
        dm.factor_names.push_back(make_default_factor_name(static_cast<int>(dm.factor_names.size())));
    }
    dm.factor_names.resize(static_cast<size_t>(k));
    fill_default_bounds(dm);

    dm.coded.resize(N, k);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < k; ++j) {
            const int idx = (j - i + m) % m;
            dm.coded(i, j) = static_cast<double>(gen[static_cast<size_t>(idx)]);
        }
    }
    for (int j = 0; j < k; ++j) {
        dm.coded(m, j) = -1.0;
    }
    init_order_vectors(dm, "Screening");
    append_center_points(dm, center_points, 1);
    dm.notes.push_back("Main effects are orthogonal to each other and partially aliased with 2-factor interactions.");
    sync_natural_from_coded(dm);
    if (randomize) randomize_design(dm, seed);
    return dm;
}

Eigen::MatrixXd build_conference_matrix(int min_k) {
    const int k = std::clamp(min_k, 4, 24);
    int m = (k % 2 == 0) ? k : (k + 1);
    while (m <= 24) {
        if (m == 10) return conference_matrix_10();
        const int q = m - 1;
        if (is_prime(q)) return paley_conference_prime(q);
        m += 2;
    }
    return paley_conference_prime(23);
}

DesignMatrix generate_dsd(int k,
                          int extra_center_points,
                          bool randomize,
                          uint32_t seed,
                          const std::vector<std::string>& names) {
    k = std::clamp(k, 4, 24);
    const Eigen::MatrixXd C = build_conference_matrix(k);
    const int m = static_cast<int>(C.rows());
    const int total_runs = 2 * m + 1;

    DesignMatrix dm;
    dm.design_name = "Definitive Screening Design (k=" + std::to_string(k) + ", N=" + std::to_string(total_runs + extra_center_points) + ")";
    dm.design_type = "Definitive Screening Design (DSD)";
    dm.resolution = "IV (Main perp 2FI & Quad)";
    dm.default_model_order = 1;
    dm.factor_names = names;
    while (static_cast<int>(dm.factor_names.size()) < k) {
        dm.factor_names.push_back(make_default_factor_name(static_cast<int>(dm.factor_names.size())));
    }
    dm.factor_names.resize(static_cast<size_t>(k));
    fill_default_bounds(dm);

    dm.coded.resize(total_runs, k);
    dm.coded.topRows(m) = C.leftCols(k);
    dm.coded.middleRows(m, m) = -C.leftCols(k);
    dm.coded.row(2 * m).setZero();

    init_order_vectors(dm, "Fold-Pair");
    dm.point_type[static_cast<size_t>(2 * m)] = "Center";
    dm.n_center_points = 1;
    append_center_points(dm, extra_center_points, 1);

    dm.notes.push_back("Jones-Nachtsheim (2011) DSD: main effects are completely orthogonal to all 2FI and quadratic terms.");
    sync_natural_from_coded(dm);
    if (randomize) randomize_design(dm, seed);
    return dm;
}

DesignMatrix generate_ccd(const RsmOptions& opt) {
    const int k = std::clamp(opt.k, 2, 10);
    // Use fractional factorial core for k >= 6 to keep run count practical
    const int p = (k >= 6) ? (k - 5) : 0;
    FactorialOptions fopt;
    fopt.k = k;
    fopt.p = p;
    fopt.factor_names = opt.factor_names;
    fopt.low_vals = opt.low_vals;
    fopt.high_vals = opt.high_vals;

    DesignMatrix dm = generate_factorial_2level(fopt);
    const int n_f = dm.n_runs();
    const std::string at = lower_copy(opt.alpha_type);
    double alpha = std::pow(static_cast<double>(n_f), 0.25);
    std::string alpha_desc = "Rotatable";
    if (at == "face" || at == "ccf" || at == "face-centered" || at == "face_centered") {
        alpha = 1.0;
        alpha_desc = "Face-Centered (CCF)";
    } else if (at == "spherical" || at == "ccs") {
        alpha = std::sqrt(static_cast<double>(k));
        alpha_desc = "Spherical";
    } else if (at == "custom") {
        alpha = std::max(0.1, opt.custom_alpha);
        alpha_desc = "Custom";
    }

    // Axial / star points (2k)
    Eigen::MatrixXd axial = Eigen::MatrixXd::Zero(2 * k, k);
    for (int j = 0; j < k; ++j) {
        axial(2 * j, j) = -alpha;
        axial(2 * j + 1, j) = alpha;
    }
    const int axial_block = (opt.blocks >= 2) ? 2 : 1;
    append_rows(dm, axial, "Axial", axial_block);

    const int nc = std::max(1, opt.center_points);
    if (opt.blocks >= 2) {
        const int nc1 = std::max(1, nc / 2);
        const int nc2 = std::max(1, nc - nc1);
        append_center_points(dm, nc1, 1);
        append_center_points(dm, nc2, 2);
    } else {
        append_center_points(dm, nc, 1);
    }

    dm.design_name = "Central Composite Design (" + alpha_desc + ", k=" + std::to_string(k) + ")";
    dm.design_type = "CCD Response Surface (" + alpha_desc + ")";
    dm.default_model_order = 3;
    dm.resolution = "Quadratic";
    dm.notes.clear();
    dm.notes.push_back("Axial distance alpha = " + fmt_double(alpha, 5) + " (" + alpha_desc + ").");
    dm.notes.push_back("Factorial runs: " + std::to_string(n_f) + ", Axial runs: " + std::to_string(2 * k) +
                       ", Center runs: " + std::to_string(dm.n_center_points) + ".");
    sync_natural_from_coded(dm);
    if (opt.randomize) randomize_design(dm, opt.seed);
    return dm;
}

DesignMatrix generate_bbd(const RsmOptions& opt) {
    const int k = std::clamp(opt.k, 3, 7);
    std::vector<std::vector<int>> blocks;
    // Standard Box-Behnken BIBD factor-pair blocks
    if (k == 3) {
        blocks = {{0, 1}, {0, 2}, {1, 2}};
    } else if (k == 4) {
        blocks = {{0, 1}, {2, 3}, {0, 2}, {1, 3}, {0, 3}, {1, 2}};
    } else if (k == 5) {
        blocks = {{0, 1}, {2, 3}, {0, 4}, {1, 2}, {3, 4}, {0, 2}, {1, 3}, {2, 4}, {0, 3}, {1, 4}};
    } else if (k == 6) {
        // 6 blocks of 3 factors x 8 = 48 runs (covers all 15 factor pairs)
        blocks = {{0, 1, 3}, {1, 2, 4}, {2, 3, 5}, {0, 3, 4}, {1, 4, 5}, {0, 2, 5}};
    } else {
        // k = 7: 7 blocks of 3 factors x 8 = 56 runs
        blocks = {{0, 1, 3}, {1, 2, 4}, {2, 3, 5}, {3, 4, 6}, {0, 4, 5}, {1, 5, 6}, {0, 2, 6}};
    }

    std::vector<Eigen::VectorXd> rows;
    for (const auto& blk : blocks) {
        const int sz = static_cast<int>(blk.size());
        const int n_comb = 1 << sz;
        for (int c = 0; c < n_comb; ++c) {
            Eigen::VectorXd r = Eigen::VectorXd::Zero(k);
            for (int b = 0; b < sz; ++b) {
                r(blk[static_cast<size_t>(b)]) = ((c >> b) & 1) ? 1.0 : -1.0;
            }
            rows.push_back(std::move(r));
        }
    }

    DesignMatrix dm;
    dm.design_name = "Box-Behnken Design (k=" + std::to_string(k) + ")";
    dm.design_type = "Box-Behnken Response Surface";
    dm.default_model_order = 3;
    dm.resolution = "Quadratic";
    dm.factor_names = opt.factor_names;
    while (static_cast<int>(dm.factor_names.size()) < k) {
        dm.factor_names.push_back(make_default_factor_name(static_cast<int>(dm.factor_names.size())));
    }
    dm.factor_names.resize(static_cast<size_t>(k));
    dm.low_vals = opt.low_vals;
    dm.high_vals = opt.high_vals;
    fill_default_bounds(dm);

    dm.coded.resize(static_cast<Eigen::Index>(rows.size()), k);
    for (size_t i = 0; i < rows.size(); ++i) {
        dm.coded.row(static_cast<Eigen::Index>(i)) = rows[i].transpose();
    }
    init_order_vectors(dm, "Edge");
    if (opt.blocks > 1) assign_balanced_blocks(dm, opt.blocks);
    append_center_points(dm, std::max(1, opt.center_points), 1);
    dm.notes.push_back("No extreme corner runs where all factors are simultaneously at +/-1.");
    sync_natural_from_coded(dm);
    if (opt.randomize) randomize_design(dm, opt.seed);
    return dm;
}

DesignMatrix generate_mixture(const MixtureOptions& opt) {
    const int q = std::clamp(opt.q, 2, 10);
    const int m = std::clamp(opt.degree, 1, 4);
    const std::string kind = lower_copy(opt.kind);

    DesignMatrix dm;
    dm.is_mixture = true;
    dm.default_model_order = std::min(m, 3);
    dm.factor_names = opt.factor_names;
    while (static_cast<int>(dm.factor_names.size()) < q) {
        dm.factor_names.push_back("C" + std::to_string(dm.factor_names.size() + 1));
    }
    dm.factor_names.resize(static_cast<size_t>(q));
    dm.low_vals.assign(static_cast<size_t>(q), 0.0);
    dm.high_vals.assign(static_cast<size_t>(q), 1.0);
    fill_default_bounds(dm);

    std::vector<Eigen::VectorXd> pts;
    std::vector<std::string> ptypes;

    if (kind == "simplex_centroid" || kind == "centroid") {
        dm.design_name = "Simplex-Centroid Mixture (q=" + std::to_string(q) + ")";
        dm.design_type = "Simplex-Centroid Mixture";
        const int max_mask = (q <= 10) ? (1 << q) : (1 << 10);
        for (int r = 1; r <= q; ++r) {
            for (int mask = 1; mask < max_mask; ++mask) {
                if (popcount32(static_cast<uint32_t>(mask)) == r) {
                    Eigen::VectorXd v = Eigen::VectorXd::Zero(q);
                    for (int j = 0; j < q; ++j) {
                        if (mask & (1 << j)) v(j) = 1.0 / static_cast<double>(r);
                    }
                    pts.push_back(std::move(v));
                    ptypes.push_back(r == 1 ? "Vertex" : (r == q ? "Center" : "Edge/Face"));
                }
            }
        }
        dm.n_center_points = 1;
    } else {
        dm.design_name = "Simplex-Lattice Mixture {" + std::to_string(q) + "," + std::to_string(m) + "}";
        dm.design_type = "Simplex-Lattice Mixture";
        std::vector<int> cur(static_cast<size_t>(q), 0);
        std::vector<std::vector<int>> tuples;
        generate_simplex_tuples(q, m, 0, cur, tuples);
        for (const auto& t : tuples) {
            Eigen::VectorXd v(q);
            int nonzero = 0;
            for (int j = 0; j < q; ++j) {
                v(j) = static_cast<double>(t[static_cast<size_t>(j)]) / static_cast<double>(m);
                if (t[static_cast<size_t>(j)] > 0) ++nonzero;
            }
            pts.push_back(std::move(v));
            ptypes.push_back(nonzero == 1 ? "Vertex" : (nonzero == q ? "Center" : "Edge"));
        }
        if (opt.include_centroid && (m % q != 0)) {
            Eigen::VectorXd cen = Eigen::VectorXd::Constant(q, 1.0 / static_cast<double>(q));
            pts.push_back(cen);
            ptypes.push_back("Center");
            dm.n_center_points += 1;
        }
    }

    if (opt.augment_axial && q >= 3) {
        Eigen::VectorXd cen = Eigen::VectorXd::Constant(q, 1.0 / static_cast<double>(q));
        for (int j = 0; j < q; ++j) {
            Eigen::VectorXd e = Eigen::VectorXd::Zero(q);
            e(j) = 1.0;
            pts.push_back(0.5 * (e + cen));
            ptypes.push_back("Axial");
        }
    }

    // Apply lower-bound L-pseudocomponent transform if provided
    double sum_lo = 0.0;
    std::vector<double> lo(static_cast<size_t>(q), 0.0);
    for (int j = 0; j < q && static_cast<size_t>(j) < opt.lower_bounds.size(); ++j) {
        lo[static_cast<size_t>(j)] = std::clamp(opt.lower_bounds[static_cast<size_t>(j)], 0.0, 0.99);
        sum_lo += lo[static_cast<size_t>(j)];
    }
    const bool use_lb = (sum_lo > 0.0 && sum_lo < 0.99);
    if (use_lb) {
        dm.low_vals = lo;
        for (auto& v : pts) {
            for (int j = 0; j < q; ++j) {
                v(j) = lo[static_cast<size_t>(j)] + (1.0 - sum_lo) * v(j);
            }
        }
        dm.notes.push_back("Lower-bound constrained L-pseudocomponent mixture (sum of bounds = " + fmt_double(sum_lo, 4) + ").");
    }

    dm.coded.resize(static_cast<Eigen::Index>(pts.size()), q);
    for (size_t i = 0; i < pts.size(); ++i) {
        dm.coded.row(static_cast<Eigen::Index>(i)) = pts[i].transpose();
    }
    init_order_vectors(dm, "Vertex");
    dm.point_type = std::move(ptypes);
    replicate_design(dm, std::max(1, opt.replicates));
    dm.notes.push_back("All component proportions sum to 1.0 per run.");
    dm.natural = dm.coded;
    if (opt.randomize) randomize_design(dm, opt.seed);
    return dm;
}

DesignMatrix generate_multilevel_factorial(
    const std::vector<int>& levels,
    int replicates,
    int blocks,
    bool randomize,
    uint32_t seed,
    const std::vector<std::string>& names) {
    std::vector<int> lvls = levels.empty() ? std::vector<int>{3, 3} : levels;
    for (auto& l : lvls) l = std::clamp(l, 2, 10);
    // Cap total grid size
    size_t prod = 1;
    for (int l : lvls) prod *= static_cast<size_t>(l);
    while (prod > 512 && lvls.size() > 2) {
        prod /= static_cast<size_t>(lvls.back());
        lvls.pop_back();
    }

    const int k = static_cast<int>(lvls.size());
    std::vector<int> cur(static_cast<size_t>(k), 0);
    std::vector<std::vector<int>> grid;
    generate_mixed_product(lvls, 0, cur, grid);

    DesignMatrix dm;
    std::ostringstream nm;
    nm << "Multilevel Factorial (";
    for (size_t j = 0; j < lvls.size(); ++j) {
        if (j > 0) nm << " x ";
        nm << lvls[j];
    }
    nm << ")";
    dm.design_name = nm.str();
    dm.design_type = "Multilevel Factorial";
    dm.resolution = "Full";
    dm.default_model_order = 2;
    dm.factor_names = names;
    while (static_cast<int>(dm.factor_names.size()) < k) {
        dm.factor_names.push_back(make_default_factor_name(static_cast<int>(dm.factor_names.size())));
    }
    dm.factor_names.resize(static_cast<size_t>(k));
    fill_default_bounds(dm);

    dm.coded.resize(static_cast<Eigen::Index>(grid.size()), k);
    for (size_t i = 0; i < grid.size(); ++i) {
        for (int j = 0; j < k; ++j) {
            const int L = lvls[static_cast<size_t>(j)];
            dm.coded(static_cast<Eigen::Index>(i), j) = -1.0 + 2.0 * static_cast<double>(grid[i][static_cast<size_t>(j)]) / static_cast<double>(L - 1);
        }
    }
    init_order_vectors(dm, "Factorial");
    if (blocks > 1) assign_balanced_blocks(dm, blocks);
    replicate_design(dm, std::max(1, replicates));
    sync_natural_from_coded(dm);
    if (randomize) randomize_design(dm, seed);
    return dm;
}

DesignMatrix generate_single_categorical(
    const std::string& factor_name,
    const std::vector<std::string>& level_names,
    int replicates,
    int blocks,
    bool randomize,
    uint32_t seed) {
    std::vector<std::string> lvls = level_names;
    if (lvls.size() < 2) {
        lvls = {"Level_1", "Level_2", "Level_3"};
    }
    const int L = static_cast<int>(lvls.size());
    const int reps = std::max(1, replicates);
    const int n = L * reps;

    DesignMatrix dm;
    dm.design_name = "Single-Factor Categorical (" + std::to_string(L) + " levels)";
    dm.design_type = (blocks > 1) ? "Randomized Complete Block (RCBD)" : "Completely Randomized (CRD)";
    dm.default_model_order = 1;
    dm.factor_names = {factor_name.empty() ? "Factor" : factor_name};
    dm.is_categorical = {true};
    dm.cat_levels = {lvls};
    dm.text_values.resize(1);
    dm.low_vals = {0.0};
    dm.high_vals = {static_cast<double>(L - 1)};
    dm.coded.resize(n, 1);

    int row = 0;
    for (int r = 0; r < reps; ++r) {
        for (int l = 0; l < L; ++l) {
            dm.coded(row, 0) = static_cast<double>(l);
            dm.text_values[0].push_back(lvls[static_cast<size_t>(l)]);
            ++row;
        }
    }
    init_order_vectors(dm, "Treatment");
    if (blocks > 1) {
        for (int i = 0; i < n; ++i) {
            dm.block[static_cast<size_t>(i)] = (i / L) % blocks + 1;
        }
    }
    dm.natural = dm.coded;
    if (randomize) randomize_design(dm, seed);
    return dm;
}

DesignMatrix generate_multi_categorical(
    const std::vector<std::string>& factor_names,
    const std::vector<std::vector<std::string>>& levels_per_factor,
    int replicates,
    int blocks,
    bool randomize,
    uint32_t seed) {
    const int k = std::max(2, static_cast<int>(factor_names.size()));
    std::vector<std::vector<std::string>> lvls = levels_per_factor;
    while (static_cast<int>(lvls.size()) < k) {
        lvls.push_back({"L1", "L2"});
    }
    std::vector<int> counts;
    for (int j = 0; j < k; ++j) counts.push_back(std::max(2, static_cast<int>(lvls[static_cast<size_t>(j)].size())));

    std::vector<int> cur(static_cast<size_t>(k), 0);
    std::vector<std::vector<int>> grid;
    generate_mixed_product(counts, 0, cur, grid);

    DesignMatrix dm;
    dm.design_name = "Multi-Factor Categorical (" + std::to_string(k) + " factors)";
    dm.design_type = "Multi-Factor Categorical Factorial";
    dm.default_model_order = 2;
    dm.factor_names = factor_names;
    while (static_cast<int>(dm.factor_names.size()) < k) {
        dm.factor_names.push_back(make_default_factor_name(static_cast<int>(dm.factor_names.size())));
    }
    dm.is_categorical.assign(static_cast<size_t>(k), true);
    dm.cat_levels = lvls;
    dm.text_values.resize(static_cast<size_t>(k));
    dm.coded.resize(static_cast<Eigen::Index>(grid.size()), k);

    for (size_t i = 0; i < grid.size(); ++i) {
        for (int j = 0; j < k; ++j) {
            const int idx = grid[i][static_cast<size_t>(j)];
            dm.coded(static_cast<Eigen::Index>(i), j) = static_cast<double>(idx);
            dm.text_values[static_cast<size_t>(j)].push_back(lvls[static_cast<size_t>(j)][static_cast<size_t>(idx)]);
        }
    }
    fill_default_bounds(dm);
    init_order_vectors(dm, "Cell");
    if (blocks > 1) assign_balanced_blocks(dm, blocks);
    replicate_design(dm, std::max(1, replicates));
    dm.natural = dm.coded;
    if (randomize) randomize_design(dm, seed);
    return dm;
}

Eigen::MatrixXd taguchi_array(const std::string& array_name) {
    const std::string a = upper_copy(array_name);
    if (a == "L4") {
        Eigen::MatrixXd M(4, 3);
        M << -1, -1, -1,
             -1,  1,  1,
              1, -1,  1,
              1,  1, -1;
        return M;
    }
    if (a == "L8") {
        Eigen::MatrixXd M(8, 7);
        M << -1, -1, -1, -1, -1, -1, -1,
             -1, -1, -1,  1,  1,  1,  1,
             -1,  1,  1, -1, -1,  1,  1,
             -1,  1,  1,  1,  1, -1, -1,
              1, -1,  1, -1,  1, -1,  1,
              1, -1,  1,  1, -1,  1, -1,
              1,  1, -1, -1,  1,  1, -1,
              1,  1, -1,  1, -1, -1,  1;
        return M;
    }
    if (a == "L9") {
        Eigen::MatrixXd M(9, 4);
        M << -1, -1, -1, -1,
             -1,  0,  0,  0,
             -1,  1,  1,  1,
              0, -1,  0,  1,
              0,  0,  1, -1,
              0,  1, -1,  0,
              1, -1,  1,  0,
              1,  0, -1,  1,
              1,  1,  0, -1;
        return M;
    }
    if (a == "L12") {
        static constexpr int kGen[11] = {1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1};
        Eigen::MatrixXd M(12, 11);
        for (int i = 0; i < 11; ++i) {
            for (int j = 0; j < 11; ++j) {
                M(i, j) = static_cast<double>(kGen[(j - i + 11) % 11]);
            }
        }
        M.row(11).setConstant(-1.0);
        return M;
    }
    // Default L18 (2^1 x 3^7) coded to [-1, 1] and [-1, 0, 1]
    static constexpr int kL18[18][8] = {
        {1,1,1,1,1,1,1,1}, {1,1,2,2,2,2,2,2}, {1,1,3,3,3,3,3,3},
        {1,2,1,1,2,2,3,3}, {1,2,2,2,3,3,1,1}, {1,2,3,3,1,1,2,2},
        {1,3,1,2,1,3,2,3}, {1,3,2,3,2,1,3,1}, {1,3,3,1,3,2,1,2},
        {2,1,1,3,3,2,2,1}, {2,1,2,1,1,3,3,2}, {2,1,3,2,2,1,1,3},
        {2,2,1,2,3,1,3,2}, {2,2,2,3,1,2,1,3}, {2,2,3,1,2,3,2,1},
        {2,3,1,3,2,3,1,2}, {2,3,2,1,3,1,2,3}, {2,3,3,2,1,2,3,1}
    };
    Eigen::MatrixXd M(18, 8);
    for (int i = 0; i < 18; ++i) {
        M(i, 0) = (kL18[i][0] == 1) ? -1.0 : 1.0;
        for (int j = 1; j < 8; ++j) {
            M(i, j) = static_cast<double>(kL18[i][j] - 2);
        }
    }
    return M;
}

DesignMatrix generate_inner_outer(
    const std::string& inner_array,
    const std::string& outer_array,
    int n_control,
    int n_noise,
    bool randomize,
    uint32_t seed,
    const std::vector<std::string>& control_names,
    const std::vector<std::string>& noise_names) {
    const Eigen::MatrixXd inner_full = taguchi_array(inner_array);
    const Eigen::MatrixXd outer_full = taguchi_array(outer_array);
    const int kc = std::clamp(n_control, 1, static_cast<int>(inner_full.cols()));
    const int kn = std::clamp(n_noise, 1, static_cast<int>(outer_full.cols()));
    const int ni = static_cast<int>(inner_full.rows());
    const int no = static_cast<int>(outer_full.rows());

    DesignMatrix dm;
    dm.design_name = "Taguchi Inner-Outer (" + upper_copy(inner_array) + " x " + upper_copy(outer_array) + ")";
    dm.design_type = "Robust Parameter (Inner-Outer Array)";
    dm.default_model_order = 1;

    for (int j = 0; j < kc; ++j) {
        dm.factor_names.push_back(static_cast<size_t>(j) < control_names.size()
            ? control_names[static_cast<size_t>(j)] : ("C" + std::to_string(j + 1)));
    }
    for (int j = 0; j < kn; ++j) {
        dm.factor_names.push_back(static_cast<size_t>(j) < noise_names.size()
            ? noise_names[static_cast<size_t>(j)] : ("N" + std::to_string(j + 1)));
    }
    fill_default_bounds(dm);

    dm.coded.resize(ni * no, kc + kn);
    int r = 0;
    for (int i = 0; i < ni; ++i) {
        for (int o = 0; o < no; ++o) {
            dm.coded.row(r).head(kc) = inner_full.row(i).head(kc);
            dm.coded.row(r).tail(kn) = outer_full.row(o).head(kn);
            ++r;
        }
    }
    init_order_vectors(dm, "Inner-Outer");
    for (int i = 0; i < ni; ++i) {
        for (int o = 0; o < no; ++o) {
            dm.block[static_cast<size_t>(i * no + o)] = i + 1;
        }
    }
    dm.notes.push_back("Inner array: " + upper_copy(inner_array) + " (" + std::to_string(ni) + " settings, " + std::to_string(kc) + " control factors).");
    dm.notes.push_back("Outer array: " + upper_copy(outer_array) + " (" + std::to_string(no) + " settings, " + std::to_string(kn) + " noise factors).");
    sync_natural_from_coded(dm);
    if (randomize) randomize_design(dm, seed);
    return dm;
}

DesignMatrix generate_variance_component(
    const std::string& structure,
    const std::vector<int>& levels,
    int replicates,
    bool randomize,
    uint32_t seed,
    const std::vector<std::string>& names) {
    const std::string struct_mode = lower_copy(structure);
    std::vector<int> lvls = levels.empty() ? std::vector<int>{4, 3, 2} : levels;
    for (auto& l : lvls) l = std::clamp(l, 2, 12);
    const int k = static_cast<int>(lvls.size());
    const int reps = std::max(1, replicates);

    DesignMatrix dm;
    dm.factor_names = names;
    while (static_cast<int>(dm.factor_names.size()) < k) {
        dm.factor_names.push_back(make_default_factor_name(static_cast<int>(dm.factor_names.size())));
    }
    dm.factor_names.resize(static_cast<size_t>(k));
    dm.is_categorical.assign(static_cast<size_t>(k), true);
    dm.cat_levels.resize(static_cast<size_t>(k));
    dm.text_values.resize(static_cast<size_t>(k));
    dm.default_model_order = 1;

    std::vector<std::vector<int>> rows;
    if (struct_mode == "crossed") {
        dm.design_name = "Variance Component — Crossed (" + std::to_string(k) + " factors)";
        dm.design_type = "Crossed Variance Component";
        std::vector<int> cur(static_cast<size_t>(k), 0);
        generate_mixed_product(lvls, 0, cur, rows);
        if (reps > 1) {
            const auto base = rows;
            for (int r = 1; r < reps; ++r) {
                rows.insert(rows.end(), base.begin(), base.end());
            }
        }
    } else if (struct_mode == "staggered" && k >= 2) {
        dm.design_name = "Variance Component — Staggered Nested (" + std::to_string(k) + " stages)";
        dm.design_type = "Staggered Nested";
        // For each top-level group: branch 0 goes full depth, remaining branches stop at level 2
        const int top = lvls[0];
        for (int a = 0; a < top; ++a) {
            // Full nested branch
            std::vector<int> r_full(static_cast<size_t>(k), 0);
            r_full[0] = a;
            for (int j = 1; j < k; ++j) r_full[static_cast<size_t>(j)] = 0;
            rows.push_back(r_full);
            if (k >= 3) {
                std::vector<int> r_leaf = r_full;
                r_leaf[static_cast<size_t>(k - 1)] = 1;
                rows.push_back(r_leaf);
            }
            // Short branch
            std::vector<int> r_short(static_cast<size_t>(k), 0);
            r_short[0] = a;
            r_short[1] = 1;
            rows.push_back(r_short);
        }
    } else {
        dm.design_name = "Variance Component — Balanced Nested (" + std::to_string(k) + " stages)";
        dm.design_type = "Balanced Nested";
        std::vector<int> cur(static_cast<size_t>(k), 0);
        std::vector<std::vector<int>> grid;
        generate_mixed_product(lvls, 0, cur, grid);
        for (const auto& g : grid) {
            for (int r = 0; r < reps; ++r) rows.push_back(g);
        }
    }

    const int n = static_cast<int>(rows.size());
    dm.coded.resize(n, k);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < k; ++j) {
            const int v = rows[static_cast<size_t>(i)][static_cast<size_t>(j)];
            dm.coded(i, j) = static_cast<double>(v);
            std::string lbl;
            if (struct_mode == "crossed") {
                lbl = dm.factor_names[static_cast<size_t>(j)] + "_" + std::to_string(v + 1);
            } else {
                // Hierarchical label encodes nesting path
                lbl = dm.factor_names[static_cast<size_t>(j)] + "_";
                for (int prev = 0; prev <= j; ++prev) {
                    if (prev > 0) lbl += ".";
                    lbl += std::to_string(rows[static_cast<size_t>(i)][static_cast<size_t>(prev)] + 1);
                }
            }
            dm.text_values[static_cast<size_t>(j)].push_back(lbl);
            auto& cl = dm.cat_levels[static_cast<size_t>(j)];
            if (std::find(cl.begin(), cl.end(), lbl) == cl.end()) cl.push_back(lbl);
        }
    }
    fill_default_bounds(dm);
    init_order_vectors(dm, "Nested");
    dm.natural = dm.coded;
    if (randomize) randomize_design(dm, seed);
    return dm;
}

DesignMatrix generate_process_mixture(
    int q_mixture,
    int mix_degree,
    int k_process,
    bool randomize,
    uint32_t seed,
    const std::vector<std::string>& mix_names,
    const std::vector<std::string>& proc_names) {
    MixtureOptions mopt;
    mopt.q = std::clamp(q_mixture, 2, 6);
    mopt.degree = std::clamp(mix_degree, 1, 3);
    mopt.kind = "simplex_lattice";
    mopt.factor_names = mix_names;
    const DesignMatrix mix = generate_mixture(mopt);

    FactorialOptions fopt;
    fopt.k = std::clamp(k_process, 1, 4);
    fopt.p = (fopt.k >= 4) ? 1 : 0;
    fopt.factor_names = proc_names;
    for (int j = 0; static_cast<int>(fopt.factor_names.size()) < fopt.k; ++j) {
        fopt.factor_names.push_back("P" + std::to_string(j + 1));
    }
    const DesignMatrix proc = generate_factorial_2level(fopt);

    const int nm = mix.n_runs();
    const int np = proc.n_runs();
    const int km = mix.n_factors();
    const int kp = proc.n_factors();

    DesignMatrix dm;
    dm.design_name = "Process + Mixture Combined Design (" + std::to_string(km) + " mix, " + std::to_string(kp) + " process)";
    dm.design_type = "Process & Mixture Combined";
    dm.is_mixture = true;
    dm.default_model_order = 2;
    dm.factor_names = mix.factor_names;
    for (const auto& pn : proc.factor_names) dm.factor_names.push_back(pn);
    for (int j = 0; j < km; ++j) {
        dm.low_vals.push_back(0.0);
        dm.high_vals.push_back(1.0);
    }
    for (int j = 0; j < kp; ++j) {
        dm.low_vals.push_back(-1.0);
        dm.high_vals.push_back(1.0);
    }
    fill_default_bounds(dm);

    dm.coded.resize(nm * np, km + kp);
    int r = 0;
    for (int i = 0; i < nm; ++i) {
        for (int p = 0; p < np; ++p) {
            dm.coded.row(r).head(km) = mix.coded.row(i);
            dm.coded.row(r).tail(kp) = proc.coded.row(p);
            ++r;
        }
    }
    init_order_vectors(dm, "Combined");
    dm.notes.push_back("Mixture components (first " + std::to_string(km) + " columns) sum to 1.0; process variables coded +/-1.");
    dm.natural = dm.coded;
    if (randomize) randomize_design(dm, seed);
    return dm;
}

DesignMatrix generate_quant_cat(
    int k_quant,
    int quant_levels,
    const std::vector<std::string>& cat_names,
    const std::vector<std::vector<std::string>>& cat_levels,
    int replicates,
    bool randomize,
    uint32_t seed,
    const std::vector<std::string>& quant_names) {
    const int kq = std::clamp(k_quant, 1, 5);
    const int ql = std::clamp(quant_levels, 2, 3);
    std::vector<int> qlevels(static_cast<size_t>(kq), ql);
    const DesignMatrix qdm = generate_multilevel_factorial(qlevels, 1, 1, false, seed, quant_names);

    const std::vector<std::string> cnames = cat_names.empty() ? std::vector<std::string>{"Cat1"} : cat_names;
    const std::vector<std::vector<std::string>> clvls = cat_levels.empty()
        ? std::vector<std::vector<std::string>>{{"TypeA", "TypeB"}} : cat_levels;
    const DesignMatrix cdm = (cnames.size() == 1)
        ? generate_single_categorical(cnames[0], clvls[0], 1, 1, false, seed)
        : generate_multi_categorical(cnames, clvls, 1, 1, false, seed);

    const int nq = qdm.n_runs();
    const int nc = cdm.n_runs();
    const int kc = cdm.n_factors();

    DesignMatrix dm;
    dm.design_name = "Quantitative + Categorical Design (" + std::to_string(kq) + " quant, " + std::to_string(kc) + " cat)";
    dm.design_type = "Quantitative & Categorical Combined";
    dm.default_model_order = 2;
    dm.factor_names = qdm.factor_names;
    for (const auto& cn : cdm.factor_names) dm.factor_names.push_back(cn);
    dm.is_categorical.assign(static_cast<size_t>(kq), false);
    for (int j = 0; j < kc; ++j) dm.is_categorical.push_back(true);
    dm.cat_levels.resize(static_cast<size_t>(kq));
    for (const auto& cl : cdm.cat_levels) dm.cat_levels.push_back(cl);
    dm.text_values.resize(static_cast<size_t>(kq + kc));

    dm.coded.resize(nq * nc, kq + kc);
    int r = 0;
    for (int i = 0; i < nq; ++i) {
        for (int c = 0; c < nc; ++c) {
            dm.coded.row(r).head(kq) = qdm.coded.row(i);
            dm.coded.row(r).tail(kc) = cdm.coded.row(c);
            for (int j = 0; j < kc; ++j) {
                dm.text_values[static_cast<size_t>(kq + j)].push_back(
                    cdm.text_values[static_cast<size_t>(j)][static_cast<size_t>(c)]);
            }
            ++r;
        }
    }
    fill_default_bounds(dm);
    init_order_vectors(dm, "Combined");
    replicate_design(dm, std::max(1, replicates));
    sync_natural_from_coded(dm);
    if (randomize) randomize_design(dm, seed);
    return dm;
}

DesignMatrix generate_optimal_design(const OptimalOptions& opt) {
    const int k = std::clamp(opt.k, 2, 12);
    int order = std::clamp(opt.model_order, 1, 3);
    const std::string crit = upper_copy(opt.criterion.empty() ? "D" : opt.criterion);

    std::vector<std::string> names = opt.factor_names;
    while (static_cast<int>(names.size()) < k) {
        names.push_back(make_default_factor_name(static_cast<int>(names.size())));
    }
    names.resize(static_cast<size_t>(k));

    const int lvl = (order >= 3 && !opt.is_mixture) ? std::max(3, opt.levels_per_factor) : opt.levels_per_factor;
    const Eigen::MatrixXd cand = build_candidate_set(k, lvl, opt.is_mixture, opt.seed);
    const ModelMatrixInfo cand_mm1 = build_model_matrix(cand, names, order, opt.is_mixture);
    const int p = static_cast<int>(cand_mm1.X.cols());
    const int n_cand = static_cast<int>(cand.rows());
    const int n_runs = std::max(p + 1, std::min(opt.n_runs, std::max(p + 1, 120)));

    // Extra 2FI / quadratic terms for alias-optimal criterion
    Eigen::MatrixXd cand_X2(n_cand, 0);
    if (order < 2 && k >= 2 && k <= 12) {
        const ModelMatrixInfo cand_mm2 = build_model_matrix(cand, names, 2, opt.is_mixture);
        const int extra = static_cast<int>(cand_mm2.X.cols()) - p;
        if (extra > 0) cand_X2 = cand_mm2.X.rightCols(extra);
    }

    const int n_tries = std::clamp(opt.n_tries, 1, 30);
    std::mt19937 rng(opt.seed);
    std::uniform_int_distribution<int> cdist(0, n_cand - 1);

    std::vector<int> best_idx;
    double best_score = -std::numeric_limits<double>::infinity();

    for (int t = 0; t < n_tries; ++t) {
        std::vector<int> cur_idx(static_cast<size_t>(n_runs));
        for (int i = 0; i < n_runs; ++i) {
            cur_idx[static_cast<size_t>(i)] = cdist(rng);
        }

        Eigen::MatrixXd X1(n_runs, p);
        Eigen::MatrixXd X2(n_runs, cand_X2.cols());
        for (int i = 0; i < n_runs; ++i) {
            X1.row(i) = cand_mm1.X.row(cur_idx[static_cast<size_t>(i)]);
            if (cand_X2.cols() > 0) X2.row(i) = cand_X2.row(cur_idx[static_cast<size_t>(i)]);
        }

        bool ok = false;
        double cur_score = compute_optimal_score(X1, X2, crit, opt.alias_weight, ok);
        // If initial random set is singular, do greedy repairs
        if (!ok) {
            for (int i = 0; i < n_runs; ++i) {
                cur_idx[static_cast<size_t>(i)] = (i * 7 + t * 13) % n_cand;
                X1.row(i) = cand_mm1.X.row(cur_idx[static_cast<size_t>(i)]);
                if (cand_X2.cols() > 0) X2.row(i) = cand_X2.row(cur_idx[static_cast<size_t>(i)]);
            }
            cur_score = compute_optimal_score(X1, X2, crit, opt.alias_weight, ok);
        }

        // Fedorov row-exchange passes
        const int max_passes = 8;
        const int step = std::max(1, n_cand / 80);  // keep fast on large candidate grids
        for (int pass = 0; pass < max_passes; ++pass) {
            bool improved = false;
            for (int i = 0; i < n_runs; ++i) {
                const int old_row = cur_idx[static_cast<size_t>(i)];
                const Eigen::RowVectorXd old_x1 = X1.row(i);
                Eigen::RowVectorXd old_x2;
                if (cand_X2.cols() > 0) old_x2 = X2.row(i);

                int best_c = old_row;
                double local_best = cur_score;
                for (int c = 0; c < n_cand; c += step) {
                    if (c == old_row) continue;
                    X1.row(i) = cand_mm1.X.row(c);
                    if (cand_X2.cols() > 0) X2.row(i) = cand_X2.row(c);
                    bool cand_ok = false;
                    const double sc = compute_optimal_score(X1, X2, crit, opt.alias_weight, cand_ok);
                    if (cand_ok && sc > local_best + 1e-10) {
                        local_best = sc;
                        best_c = c;
                    }
                }
                if (best_c != old_row) {
                    cur_idx[static_cast<size_t>(i)] = best_c;
                    X1.row(i) = cand_mm1.X.row(best_c);
                    if (cand_X2.cols() > 0) X2.row(i) = cand_X2.row(best_c);
                    cur_score = local_best;
                    improved = true;
                } else {
                    X1.row(i) = old_x1;
                    if (cand_X2.cols() > 0) X2.row(i) = old_x2;
                }
            }
            if (!improved) break;
        }

        if (cur_score > best_score) {
            best_score = cur_score;
            best_idx = std::move(cur_idx);
        }
    }

    DesignMatrix dm;
    dm.design_name = crit + "-Optimal Computer-Generated Design (k=" + std::to_string(k) + ", N=" + std::to_string(n_runs) + ")";
    dm.design_type = crit + "-Optimal Coordinate/Fedorov Exchange";
    dm.is_mixture = opt.is_mixture;
    dm.default_model_order = order;
    dm.factor_names = names;
    dm.low_vals = opt.low_vals;
    dm.high_vals = opt.high_vals;
    fill_default_bounds(dm);

    dm.coded.resize(n_runs, k);
    for (int i = 0; i < n_runs; ++i) {
        const int src = best_idx.empty() ? (i % n_cand) : best_idx[static_cast<size_t>(i)];
        dm.coded.row(i) = cand.row(src);
    }
    init_order_vectors(dm, "Optimal");
    dm.notes.push_back("Generated via Fedorov exchange with " + std::to_string(n_tries) +
                       " random restarts over " + std::to_string(n_cand) + " candidate points.");
    sync_natural_from_coded(dm);
    return dm;
}

Eigen::MatrixXd select_optimal_augmentation(
    const Eigen::MatrixXd& existing_coded,
    const std::vector<std::string>& factor_names,
    int n_add,
    int model_order,
    int levels_per_factor,
    uint32_t seed) {
    const int n0 = static_cast<int>(existing_coded.rows());
    const int k = static_cast<int>(existing_coded.cols());
    if (n_add <= 0 || k <= 0) return Eigen::MatrixXd(0, k);

    const Eigen::MatrixXd cand = build_candidate_set(k, levels_per_factor, false, seed);
    const ModelMatrixInfo mm_exist = build_model_matrix(existing_coded, factor_names, model_order, false);
    const ModelMatrixInfo mm_cand = build_model_matrix(cand, factor_names, model_order, false);
    const int p = static_cast<int>(mm_exist.X.cols());
    const int n_cand = static_cast<int>(cand.rows());

    Eigen::MatrixXd X_aug(n0 + n_add, p);
    X_aug.topRows(n0) = mm_exist.X;
    Eigen::MatrixXd added(n_add, k);

    // Greedy sequential D-optimal augmentation
    for (int a = 0; a < n_add; ++a) {
        int best_c = 0;
        double best_ld = -std::numeric_limits<double>::infinity();
        const Eigen::Index cur_rows = n0 + a + 1;
        for (int c = 0; c < n_cand; ++c) {
            X_aug.row(n0 + a) = mm_cand.X.row(c);
            bool ok = false;
            // Small ridge stabilization only when cur_rows < p
            double ld = 0.0;
            if (cur_rows >= p) {
                ld = compute_log_det_xtx(X_aug.topRows(cur_rows), ok);
            } else {
                const Eigen::MatrixXd M = X_aug.topRows(cur_rows).transpose() * X_aug.topRows(cur_rows) +
                                          1e-4 * Eigen::MatrixXd::Identity(p, p);
                Eigen::LDLT<Eigen::MatrixXd> ldlt(M);
                ok = (ldlt.info() == Eigen::Success);
                if (ok) ld = ldlt.vectorD().array().max(1e-12).log().sum();
            }
            if (ok && ld > best_ld) {
                best_ld = ld;
                best_c = c;
            }
        }
        X_aug.row(n0 + a) = mm_cand.X.row(best_c);
        added.row(a) = cand.row(best_c);
    }
    return added;
}

}  // namespace st::proc::doe
