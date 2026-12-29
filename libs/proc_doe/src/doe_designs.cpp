#include "doe_designs.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <sstream>
#include <utility>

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

// Skew conference matrix of order 16 by doubling the skew Paley matrix S of order 8:
// [[S, S+I], [S-I, -S]] has a zero diagonal, +/-1 elsewhere, and C C' = 15 I.
Eigen::MatrixXd conference_matrix_16() {
    const Eigen::MatrixXd P = paley_conference_prime(7);
    const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(8, 8);
    Eigen::MatrixXd C(16, 16);
    C << P, P + I, P - I, -P;
    return C;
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

// Shortest product of `cols` (each used at most once) that equals each base-factor word.
// dist[w] = number of columns needed; words that cannot be reached keep a large value.
std::vector<int> word_distances(int q, const std::vector<uint32_t>& cols) {
    const size_t size = size_t{1} << q;
    std::vector<int> dist(size, 1000);
    dist[0] = 0;
    std::vector<uint32_t> front = {0u};
    for (int d = 1; !front.empty(); ++d) {
        std::vector<uint32_t> next;
        for (uint32_t w : front) {
            for (uint32_t c : cols) {
                const uint32_t v = w ^ c;
                if (dist[v] > d) {
                    dist[v] = d;
                    next.push_back(v);
                }
            }
        }
        front = std::move(next);
    }
    return dist;
}

// Column words of a 2^(k-p) design over its q = k-p base factors.
std::vector<uint32_t> column_words(int q, const std::vector<uint32_t>& gens) {
    std::vector<uint32_t> cols;
    for (int j = 0; j < q; ++j) cols.push_back(1u << j);
    cols.insert(cols.end(), gens.begin(), gens.end());
    return cols;
}

// Length of the shortest word in the defining relation: the smallest set of columns whose
// product is constant. For each column, drop it and find its shortest expression by the others.
int shortest_word(int q, const std::vector<uint32_t>& gens) {
    const std::vector<uint32_t> cols = column_words(q, gens);
    int best = 1000;
    // Every defining word contains a generated column, so only those need checking.
    for (size_t g = static_cast<size_t>(q); g < cols.size(); ++g) {
        std::vector<uint32_t> others = cols;
        others.erase(others.begin() + static_cast<std::ptrdiff_t>(g));
        best = std::min(best, 1 + word_distances(q, others)[cols[g]]);
    }
    return best;
}

// Searches p generators whose design has resolution >= target, adding words greedily.
std::vector<uint32_t> greedy_generators(int q, int p, int target) {
    std::vector<uint32_t> pool;
    for (uint32_t m = 1; m < (1u << q); ++m) {
        if (popcount32(m) + 1 >= target) pool.push_back(m);
    }
    std::stable_sort(pool.begin(), pool.end(), [](uint32_t x, uint32_t y) { return popcount32(x) < popcount32(y); });
    std::vector<uint32_t> gens;
    std::vector<int> dist = word_distances(q, column_words(q, gens));
    for (uint32_t m : pool) {
        if (static_cast<int>(gens.size()) == p) break;
        if (dist[m] + 1 < target) continue;
        gens.push_back(m);
        dist = word_distances(q, column_words(q, gens));
    }
    if (static_cast<int>(gens.size()) < p) gens.clear();
    return gens;
}

// Picks log2(n_blocks) block generators so that the effects lost to blocks are as long as
// possible: no main effect, then as few two-factor interactions, then three-factor ones, ...
std::vector<uint32_t> choose_block_generators(int q, const std::vector<uint32_t>& gens, int b,
                                              int min_length) {
    const std::vector<int> dist = word_distances(q, column_words(q, gens));
    std::vector<uint32_t> pool;
    for (uint32_t m = 1; m < (1u << q); ++m) {
        if (dist[m] >= min_length) pool.push_back(m);
    }
    std::stable_sort(pool.begin(), pool.end(), [&](uint32_t x, uint32_t y) { return dist[x] > dist[y]; });

    std::vector<uint32_t> best;
    std::vector<int> best_counts;
    std::vector<uint32_t> cur;
    long long nodes = 0;
    const std::function<void(size_t, const std::vector<uint32_t>&)> rec =
        [&](size_t from, const std::vector<uint32_t>& span) {
            if (static_cast<int>(cur.size()) == b) {
                std::vector<int> counts(static_cast<size_t>(q) + 2, 0);
                for (uint32_t w : span) {
                    if (w != 0u) ++counts[static_cast<size_t>(std::min(dist[w], q + 1))];
                }
                if (best.empty() || counts < best_counts) {
                    best = cur;
                    best_counts = counts;
                }
                return;
            }
            for (size_t i = from; i < pool.size(); ++i) {
                if (++nodes > 200000) return;
                const uint32_t m = pool[i];
                bool ok = true;
                for (uint32_t w : span) {
                    if (dist[w ^ m] < min_length) {  // also rejects m already in the span
                        ok = false;
                        break;
                    }
                }
                if (!ok) continue;
                std::vector<uint32_t> next = span;
                for (uint32_t w : span) next.push_back(w ^ m);
                cur.push_back(m);
                rec(i + 1, next);
                cur.pop_back();
            }
        };
    rec(0, {0u});
    return best;
}

// Whole number of times b divides into replicates or factor levels, see assign_level_blocks.
int log2_exact(int v) {
    int b = 0;
    while ((1 << b) < v) ++b;
    return ((1 << b) == v) ? b : -1;
}

void default_names(DesignMatrix& dm, const std::vector<std::string>& names, int k,
                   const std::string& prefix = "") {
    dm.factor_names = names;
    for (int idx = static_cast<int>(names.size()); static_cast<int>(dm.factor_names.size()) < k; ++idx) {
        const std::string nm = prefix.empty() ? make_default_factor_name(idx) : prefix + std::to_string(idx + 1);
        if (std::find(dm.factor_names.begin(), dm.factor_names.end(), nm) == dm.factor_names.end()) {
            dm.factor_names.push_back(nm);
        }
    }
    if (static_cast<int>(dm.factor_names.size()) != k) fail("Too many factor names for this design.");
}

void check_distinct_levels(const std::vector<std::string>& lvls) {
    for (size_t i = 0; i < lvls.size(); ++i) {
        if (std::find(lvls.begin() + static_cast<std::ptrdiff_t>(i) + 1, lvls.end(), lvls[i]) != lvls.end()) {
            fail("Level '" + lvls[i] + "' is listed more than once.");
        }
    }
}

// Blocks for a crossed design with the given level counts that was written out as `reps` full
// copies. Whole replicates form blocks when possible. Otherwise every copy is split by the sum
// of the level numbers modulo b over the factors whose level count is a multiple of b; with two
// or more such factors every block holds each level of every factor equally often.
void assign_crossed_blocks(DesignMatrix& dm, const std::vector<int>& levels, int reps, int blocks) {
    if (blocks <= 1) return;
    const int n_base = dm.n_runs() / reps;
    int split = blocks;
    int rep_groups = 1;
    if (reps % blocks == 0) {
        split = 1;
        rep_groups = blocks;
    } else if (blocks % reps == 0) {
        split = blocks / reps;
        rep_groups = reps;
    }
    std::vector<size_t> carriers;
    for (size_t j = 0; j < levels.size(); ++j) {
        if (split > 1 && levels[j] % split == 0) carriers.push_back(j);
    }
    if (split > 1 && carriers.size() < 2) {
        fail("This design cannot be run in " + std::to_string(blocks) +
             " blocks without confounding a main effect with blocks. Use whole replicates as blocks "
             "(replicates = a multiple of the block count), or a block count that divides the level "
             "counts of at least two factors.");
    }
    for (int i = 0; i < dm.n_runs(); ++i) {
        const int rep = i / n_base;
        int rest = i % n_base;
        int sum = 0;
        for (size_t j = levels.size(); j-- > 0;) {
            const int lvl = rest % levels[j];
            rest /= levels[j];
            if (std::find(carriers.begin(), carriers.end(), j) != carriers.end()) sum += lvl;
        }
        const int group = (rep_groups > 1) ? rep % rep_groups : 0;
        dm.block[static_cast<size_t>(i)] = group * split + ((split > 1) ? sum % split : 0) + 1;
    }
    dm.has_blocks = true;
    if (split > 1) {
        std::string gen;
        for (size_t j : carriers) gen += (gen.empty() ? "" : " + ") + dm.factor_names[j];
        dm.block_generators.push_back("Block = (" + gen + ") mod " + std::to_string(split));
    } else {
        dm.block_generators.push_back("Each block holds " + std::to_string(reps / rep_groups) + " complete replicate(s)");
    }
}

}  // namespace

int max_fraction_power(int k) {
    int best = 0;
    for (int p = 1; p <= k - 2; ++p) {
        if ((1 << (k - p)) - 1 >= k) best = p;
    }
    return best;
}

int recommended_fraction_power(int k) {
    if (k <= 4) return (k >= 3) ? 1 : 0;
    for (int p = max_fraction_power(k); p >= 1; --p) {
        int res = 0;
        (void)classic_fractional_generators(k, p, res);
        if (res >= 4) return p;
    }
    return 1;
}

std::vector<uint32_t> classic_fractional_generators(int k, int p, int& out_resolution) {
    out_resolution = k + 1;
    if (p <= 0) return {};
    if (k > 24 || p > max_fraction_power(k)) {
        fail("A 2^(" + std::to_string(k) + "-" + std::to_string(p) + ") fraction does not exist: " +
             std::to_string(k) + " factors allow at most p = " + std::to_string(max_fraction_power(k)) + ".");
    }

    // Generators as words over the base factors A, B, C, ... Textbook (Box-Hunter-Hunter) choices
    // for small designs; the k >= 9 rows were found by search and reach the maximum resolution.
    static const std::map<std::pair<int, int>, const char*> kTable = {
        {{3, 1}, "AB"}, {{4, 1}, "ABC"}, {{5, 1}, "ABCD"}, {{5, 2}, "AB,AC"},
        {{6, 1}, "ABCDE"}, {{6, 2}, "ABC,BCD"}, {{6, 3}, "AB,AC,BC"},
        {{7, 1}, "ABCDEF"}, {{7, 2}, "ABCD,ABDE"}, {{7, 3}, "ABC,BCD,ACD"}, {{7, 4}, "AB,AC,BC,ABC"},
        {{8, 2}, "ABCD,ABEF"}, {{8, 3}, "ABC,ABD,BCDE"}, {{8, 4}, "BCD,ACD,ABC,ABD"},
        {{9, 2}, "ABCDE,ABCFG"}, {{9, 3}, "ABCD,ABEF,ACDEF"}, {{9, 4}, "BCD,ACD,ABDE,ABCE"},
        {{9, 5}, "AB,AC,BC,AD,BD"},
        {{10, 2}, "ABCDE,ABCFG"}, {{10, 3}, "ABCD,ABEF,ACEG"}, {{10, 4}, "ABC,ABD,ACD,BCD"},
        {{10, 5}, "ABCD,ABCE,ABDE,ACDE,BCDE"},
        {{11, 3}, "ABCDE,ABCFG,ABDFH"}, {{11, 4}, "ABCD,ABEF,ACEG,BDFG"},
        {{11, 5}, "ABC,ABD,ACD,BCD,ABE"}, {{11, 6}, "ABC,ABD,ACD,BCD,ABE,ACE"},
        {{11, 7}, "AB,AC,BC,AD,BD,CD,ABC"},
        {{12, 4}, "ABCDE,ABCFG,ABDFH,ACEGH"}, {{12, 5}, "ABC,ABD,ACD,BCD,ABE"},
        {{12, 6}, "ABC,ABD,ACD,BCD,ABE,ACE"}, {{12, 7}, "ABC,ABD,ACD,BCD,ABE,ACE,BCE"},
        {{13, 5}, "ABCD,ABEF,ACEG,BDFG,BCEH"}, {{13, 6}, "ABC,ABD,ACD,BCD,ABE,ACE"},
        {{13, 7}, "ABC,ABD,ACD,BCD,ABE,ACE,BCE"},
        {{14, 6}, "ABCD,ABEF,ACEG,BDFG,BCEH,CDFH"}, {{14, 7}, "ABC,ABD,ACD,BCD,ABE,ACE,BCE"}};

    const int q = k - p;  // number of base factors
    std::vector<uint32_t> gens;
    if (const auto it = kTable.find({k, p}); it != kTable.end()) {
        uint32_t w = 0;
        for (const char* c = it->second;; ++c) {
            if (*c == ',' || *c == '\0') {
                gens.push_back(w);
                w = 0;
                if (*c == '\0') break;
            } else {
                w |= 1u << (*c - 'A');
            }
        }
    } else {
        for (int target = q + 1; target >= 3 && gens.empty(); --target) {
            gens = greedy_generators(q, p, target);
        }
    }
    // The resolution is always computed from the generators, never taken from a table.
    out_resolution = shortest_word(q, gens);
    return gens;
}

DesignMatrix generate_factorial_2level(const FactorialOptions& opt) {
    const int k = opt.k;
    const int p = opt.p;
    if (k < 1 || k > 23) fail("Two-level factorials support 1 to 23 factors.");
    if (p < 0) fail("The fraction power p cannot be negative.");
    int res_num = 0;
    const auto gens = classic_fractional_generators(k, p, res_num);  // refuses impossible p
    const int q = k - p;
    if (q > 14) {
        fail("2^" + std::to_string(q) + " runs are too many; use a fraction with p of at least " +
             std::to_string(k - 14) + ".");
    }
    const int n_base = 1 << q;
    check_run_count(static_cast<double>(n_base) * opt.replicates, "This factorial");

    DesignMatrix dm;
    default_names(dm, opt.factor_names, k);
    dm.low_vals = opt.low_vals;
    dm.high_vals = opt.high_vals;
    fill_default_bounds(dm);
    const std::vector<uint32_t> cols = column_words(q, gens);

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
        std::vector<uint32_t> words;
        for (int g = 0; g < p; ++g) {
            dm.generators.push_back(dm.factor_names[static_cast<size_t>(q + g)] + " = " +
                                    mask_to_letters(gens[static_cast<size_t>(g)], dm.factor_names));
            words.push_back(gens[static_cast<size_t>(g)] | (1u << (q + g)));
        }
        // Complete defining relation while it is short, otherwise its generating words
        if (p <= 5) {
            for (uint32_t s = 1; s < (1u << p); ++s) {
                uint32_t w = 0;
                for (int g = 0; g < p; ++g) {
                    if (s & (1u << g)) w ^= words[static_cast<size_t>(g)];
                }
                dm.defining_relation.push_back("I = " + mask_to_letters(w, dm.factor_names));
            }
        } else {
            for (uint32_t w : words) dm.defining_relation.push_back("I = " + mask_to_letters(w, dm.factor_names));
            dm.notes.push_back("The defining relation is generated by the " + std::to_string(p) + " words listed and all their products.");
        }
        // Main effects and two-factor interactions that share a contrast
        std::map<uint32_t, std::vector<std::string>> contrasts;
        std::vector<uint32_t> order;
        const auto add = [&](uint32_t w, const std::string& nm) {
            auto& v = contrasts[w];
            if (v.empty()) order.push_back(w);
            v.push_back(nm);
        };
        for (int f = 0; f < k; ++f) add(cols[static_cast<size_t>(f)], dm.factor_names[static_cast<size_t>(f)]);
        for (int a = 0; a < k; ++a) {
            for (int b = a + 1; b < k; ++b) {
                add(cols[static_cast<size_t>(a)] ^ cols[static_cast<size_t>(b)],
                    dm.factor_names[static_cast<size_t>(a)] + "*" + dm.factor_names[static_cast<size_t>(b)]);
            }
        }
        for (uint32_t w : order) {
            const auto& v = contrasts[w];
            if (v.size() < 2) continue;
            std::string line = "[" + v.front() + "] = " + v.front();
            for (size_t i = 1; i < v.size(); ++i) line += " + " + v[i];
            dm.alias_lines.push_back(line);
        }
    }

    dm.coded.resize(n_base, k);
    for (int i = 0; i < n_base; ++i) {
        for (int j = 0; j < k; ++j) {
            // Product of -1/+1 base settings; bit set in i means +1
            const uint32_t w = cols[static_cast<size_t>(j)];
            const int minus = popcount32(w & ~static_cast<uint32_t>(i));
            dm.coded(i, j) = (minus % 2 == 0) ? 1.0 : -1.0;
        }
    }
    init_order_vectors(dm, "Factorial");

    if (opt.blocks > 1) {
        const int b = log2_exact(opt.blocks);
        if (b < 0) fail("Two-level designs can only be split into 2, 4, 8 or 16 blocks.");
        const std::vector<uint32_t> bg = (b < q) ? choose_block_generators(q, gens, b, opt.min_block_word)
                                                 : std::vector<uint32_t>{};
        if (bg.empty()) {
            fail("This " + std::to_string(n_base) + "-run design cannot be split into " + std::to_string(opt.blocks) +
                 " blocks without confounding " +
                 (opt.min_block_word > 2 ? "main effects or two-factor interactions" : "a main effect") + " with blocks.");
        }
        for (int i = 0; i < n_base; ++i) {
            int id = 0;
            for (size_t g = 0; g < bg.size(); ++g) {
                if (popcount32(bg[g] & ~static_cast<uint32_t>(i)) % 2 != 0) id |= 1 << g;
            }
            dm.block[static_cast<size_t>(i)] = id + 1;
        }
        for (uint32_t w : bg) dm.block_generators.push_back(mask_to_letters(w, dm.factor_names));
        dm.has_blocks = true;
    }

    replicate_design(dm, opt.replicates);
    for (int b = 1; b <= opt.blocks; ++b) append_center_points(dm, opt.center_points, b);
    if (opt.blocks > 1 && opt.center_points > 0) {
        dm.notes.push_back("Center points: " + std::to_string(opt.center_points) + " in every block.");
    }
    sync_natural_from_coded(dm);
    if (opt.randomize) randomize_design(dm, opt.seed);
    return dm;
}

DesignMatrix generate_plackett_burman(const FactorialOptions& opt) {
    const int k = opt.k;
    if (k < 2 || k > 23) fail("Plackett-Burman designs support 2 to 23 factors.");
    if (opt.blocks > 1) fail("Plackett-Burman designs are not available in blocks.");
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
    default_names(dm, opt.factor_names, k);
    dm.low_vals = opt.low_vals;
    dm.high_vals = opt.high_vals;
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
    replicate_design(dm, opt.replicates);
    append_center_points(dm, opt.center_points, 1);
    dm.notes.push_back((N == 8 || N == 16)
        ? "Main effects are orthogonal to each other; some are fully aliased with 2-factor interactions (this N is a regular fraction)."
        : "Main effects are orthogonal to each other and partially aliased with 2-factor interactions.");
    sync_natural_from_coded(dm);
    if (opt.randomize) randomize_design(dm, opt.seed);
    return dm;
}

Eigen::MatrixXd build_conference_matrix(int min_k) {
    if (min_k < 3 || min_k > 24) fail("Definitive screening designs support 3 to 24 factors.");
    for (int m = std::max(4, min_k + min_k % 2); m <= 24; m += 2) {
        if (m == 10) return conference_matrix_10();
        if (m == 16) return conference_matrix_16();
        if (is_prime(m - 1)) return paley_conference_prime(m - 1);
    }
    return paley_conference_prime(23);
}

DesignMatrix generate_dsd(const FactorialOptions& opt) {
    const int k = opt.k;
    if (opt.blocks > 1) fail("Definitive screening designs are not available in blocks.");
    const Eigen::MatrixXd C = build_conference_matrix(k);
    const int m = static_cast<int>(C.rows());
    const int total_runs = 2 * m + 1;

    DesignMatrix dm;
    dm.design_name = "Definitive Screening Design (k=" + std::to_string(k) + ", N=" +
                     std::to_string(total_runs * opt.replicates + opt.center_points) + ")";
    dm.design_type = "Definitive Screening Design (DSD)";
    dm.resolution = "IV (Main perp 2FI & Quad)";
    dm.default_model_order = 1;
    default_names(dm, opt.factor_names, k);
    dm.low_vals = opt.low_vals;
    dm.high_vals = opt.high_vals;
    fill_default_bounds(dm);

    dm.coded.resize(total_runs, k);
    dm.coded.topRows(m) = C.leftCols(k);
    dm.coded.middleRows(m, m) = -C.leftCols(k);
    dm.coded.row(2 * m).setZero();

    init_order_vectors(dm, "Fold-Pair");
    dm.point_type[static_cast<size_t>(2 * m)] = "Center";
    replicate_design(dm, opt.replicates);
    dm.n_center_points = opt.replicates;
    append_center_points(dm, opt.center_points, 1);

    dm.notes.push_back("Jones-Nachtsheim (2011) DSD: main effects are completely orthogonal to all 2FI and quadratic terms.");
    sync_natural_from_coded(dm);
    if (opt.randomize) randomize_design(dm, opt.seed);
    return dm;
}

namespace {

// Spreads the center points over the blocks, starting with the last block.
void append_block_centers(DesignMatrix& dm, int n_center, int blocks) {
    for (int b = 0; b < blocks; ++b) {
        append_center_points(dm, n_center / blocks + (b < n_center % blocks ? 1 : 0), blocks - b);
    }
}

}  // namespace

DesignMatrix generate_ccd(const RsmOptions& opt) {
    const int k = opt.k;
    if (k < 2 || k > 10) fail("Central composite designs support 2 to 10 factors.");
    // Smallest factorial cores of resolution V or higher, so that every 2FI can be estimated
    static const std::map<int, int> kCore = {{6, 1}, {7, 1}, {8, 2}, {9, 2}, {10, 3}};
    FactorialOptions fopt;
    fopt.k = k;
    fopt.p = kCore.contains(k) ? kCore.at(k) : 0;
    fopt.replicates = opt.replicates;
    fopt.factor_names = opt.factor_names;
    fopt.low_vals = opt.low_vals;
    fopt.high_vals = opt.high_vals;
    // blocks = 1, or one axial block plus 1, 2, 4, ... factorial blocks
    if (opt.blocks > 1) {
        if (log2_exact(opt.blocks - 1) < 0) {
            fail("A central composite design can be run in 1, 2, 3, 5 or 9 blocks (one axial block plus 1, 2, 4 or 8 factorial blocks).");
        }
        fopt.blocks = opt.blocks - 1;
        fopt.min_block_word = 3;  // the quadratic model contains every 2FI
    }

    DesignMatrix dm = generate_factorial_2level(fopt);
    const int n_f = dm.n_runs();
    double alpha = 0.0;
    std::string alpha_desc;
    if (opt.alpha_type == "face") {
        alpha = 1.0;
        alpha_desc = "Face-Centered (CCF)";
    } else if (opt.alpha_type == "spherical") {
        alpha = std::sqrt(static_cast<double>(k));
        alpha_desc = "Spherical";
    } else if (opt.alpha_type == "custom") {
        alpha = opt.custom_alpha;
        alpha_desc = "Custom";
    } else if (opt.alpha_type == "rotatable") {
        // Factorial and axial parts carry the same replication, so their ratio is unchanged
        alpha = std::pow(static_cast<double>(n_f) / opt.replicates, 0.25);
        alpha_desc = "Rotatable";
    } else {
        fail("Unknown axial distance type '" + opt.alpha_type + "'.");
    }

    // Axial / star points (2k)
    const int n_a = 2 * k * opt.replicates;
    Eigen::MatrixXd axial = Eigen::MatrixXd::Zero(n_a, k);
    for (int i = 0; i < n_a; ++i) axial(i, (i / 2) % k) = (i % 2 == 0) ? -alpha : alpha;
    append_rows(dm, axial, "Axial", opt.blocks);
    append_block_centers(dm, opt.center_points, opt.blocks);
    dm.has_blocks = opt.blocks > 1;

    dm.design_name = "Central Composite Design (" + alpha_desc + ", k=" + std::to_string(k) + ")";
    dm.design_type = "CCD Response Surface (" + alpha_desc + ")";
    dm.default_model_order = 3;
    dm.resolution = "Quadratic";
    dm.alias_lines.clear();
    dm.notes.clear();
    dm.notes.push_back("Axial distance alpha = " + fmt_double(alpha, 5) + " (" + alpha_desc + ").");
    dm.notes.push_back("Factorial runs: " + std::to_string(n_f) + ", Axial runs: " + std::to_string(n_a) +
                       ", Center runs: " + std::to_string(dm.n_center_points) + ".");
    sync_natural_from_coded(dm);
    if (opt.randomize) randomize_design(dm, opt.seed);
    return dm;
}

DesignMatrix generate_bbd(const RsmOptions& opt) {
    const int k = opt.k;
    if (k < 3 || k > 7) fail("Box-Behnken designs support 3 to 7 factors.");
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
    default_names(dm, opt.factor_names, k);
    dm.low_vals = opt.low_vals;
    dm.high_vals = opt.high_vals;
    fill_default_bounds(dm);

    dm.coded.resize(static_cast<Eigen::Index>(rows.size()), k);
    for (size_t i = 0; i < rows.size(); ++i) {
        dm.coded.row(static_cast<Eigen::Index>(i)) = rows[i].transpose();
    }
    init_order_vectors(dm, "Edge");
    if (opt.blocks > 1) {
        // Known orthogonal blockings: k=4 in 3 and k=5 in 2 groups of factor pairs; k=6, 7 in 2
        // blocks by the sign of the three-factor product inside every group.
        const int allowed = (k == 3) ? 1 : (k == 4 ? 3 : 2);
        if (opt.blocks != allowed) {
            fail("A " + std::to_string(k) + "-factor Box-Behnken design " +
                 (allowed == 1 ? "cannot be blocked orthogonally." : "can only be run in 1 or " + std::to_string(allowed) + " blocks."));
        }
        const int per_block = static_cast<int>(rows.size()) / allowed;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (k <= 5) {
                dm.block[i] = static_cast<int>(i) / per_block + 1;
            } else {
                double prod = 1.0;
                for (int j = 0; j < k; ++j) prod *= (rows[i](j) != 0.0) ? rows[i](j) : 1.0;
                dm.block[i] = (prod > 0.0) ? 1 : 2;
            }
        }
        dm.has_blocks = true;
    }
    replicate_design(dm, opt.replicates);
    append_block_centers(dm, opt.center_points, opt.blocks);
    dm.notes.push_back("No extreme corner runs where all factors are simultaneously at +/-1.");
    sync_natural_from_coded(dm);
    if (opt.randomize) randomize_design(dm, opt.seed);
    return dm;
}

DesignMatrix generate_mixture(const MixtureOptions& opt) {
    const int q = opt.q;
    const int m = opt.degree;
    if (q < 2 || q > 10) fail("Mixture designs support 2 to 10 components.");
    if (m < 1 || m > 4) fail("The lattice degree must be between 1 and 4.");
    const std::string kind = lower_copy(opt.kind);

    DesignMatrix dm;
    dm.is_mixture = true;
    dm.default_model_order = std::min(m, 3);
    default_names(dm, opt.factor_names, q, "C");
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
        for (const auto& t : simplex_tuples(q, m)) {
            Eigen::VectorXd v(q);
            int nonzero = 0;
            for (int j = 0; j < q; ++j) {
                v(j) = static_cast<double>(t[static_cast<size_t>(j)]) / static_cast<double>(m);
                if (t[static_cast<size_t>(j)] > 0) ++nonzero;
            }
            pts.push_back(std::move(v));
            ptypes.push_back(nonzero == 1 ? "Vertex" : (nonzero == q ? "Center" : "Edge"));
        }
        if (m % q == 0) dm.n_center_points = 1;  // the lattice already contains the centroid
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

    // Lower-bound L-pseudocomponent transform
    if (static_cast<int>(opt.lower_bounds.size()) > q) fail("More lower bounds than mixture components.");
    double sum_lo = 0.0;
    std::vector<double> lo(static_cast<size_t>(q), 0.0);
    for (size_t j = 0; j < opt.lower_bounds.size(); ++j) {
        if (opt.lower_bounds[j] < 0.0) fail("Mixture lower bounds cannot be negative.");
        lo[j] = opt.lower_bounds[j];
        sum_lo += lo[j];
    }
    if (sum_lo >= 1.0) {
        fail("The mixture lower bounds add up to " + fmt_double(sum_lo, 6) + "; they must add up to less than 1.");
    }
    if (sum_lo > 0.0) {
        dm.low_vals = lo;
        dm.mix_lower = lo;
        for (int j = 0; j < q; ++j) {
            dm.high_vals[static_cast<size_t>(j)] = lo[static_cast<size_t>(j)] + 1.0 - sum_lo;
        }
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
    if (opt.center_points > 0) {
        Eigen::RowVectorXd cen(q);
        for (int j = 0; j < q; ++j) cen(j) = lo[static_cast<size_t>(j)] + (1.0 - sum_lo) / static_cast<double>(q);
        append_rows(dm, cen.replicate(opt.center_points, 1), "Center", 1);
        dm.n_center_points += opt.center_points;
    }
    check_run_count(static_cast<double>(dm.n_runs()) * opt.replicates, "This mixture design");
    dm.n_center_points *= opt.replicates;
    replicate_design(dm, opt.replicates);
    dm.notes.push_back("All component proportions sum to 1.0 per run.");
    dm.natural = dm.coded;
    if (opt.randomize) randomize_design(dm, opt.seed);
    return dm;
}

DesignMatrix generate_multilevel_factorial(
    const std::vector<int>& levels,
    int replicates,
    int blocks,
    int center_points,
    bool randomize,
    uint32_t seed,
    const std::vector<std::string>& names) {
    const std::vector<int>& lvls = levels;
    if (lvls.empty() || lvls.size() > 12) fail("Multilevel factorials support 1 to 12 factors.");
    double prod = replicates;
    for (int l : lvls) {
        if (l < 2) fail("Every factor needs at least 2 levels.");
        prod *= l;
    }
    check_run_count(prod, "This multilevel factorial");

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
    default_names(dm, names, k);
    fill_default_bounds(dm);

    dm.coded.resize(static_cast<Eigen::Index>(grid.size()), k);
    for (size_t i = 0; i < grid.size(); ++i) {
        for (int j = 0; j < k; ++j) {
            const int L = lvls[static_cast<size_t>(j)];
            dm.coded(static_cast<Eigen::Index>(i), j) = -1.0 + 2.0 * static_cast<double>(grid[i][static_cast<size_t>(j)]) / static_cast<double>(L - 1);
        }
    }
    init_order_vectors(dm, "Factorial");
    replicate_design(dm, replicates);
    assign_crossed_blocks(dm, lvls, replicates, blocks);
    append_block_centers(dm, center_points, blocks);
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
    const std::vector<std::string>& lvls = level_names;
    if (lvls.size() < 2) fail("A categorical factor needs at least 2 levels.");
    check_distinct_levels(lvls);
    // With blocks, every block holds `replicates` runs of each treatment (complete blocks)
    const int L = static_cast<int>(lvls.size());
    const int reps = replicates * blocks;
    check_run_count(static_cast<double>(L) * reps, "This design");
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
            dm.block[static_cast<size_t>(i)] = (i / L) / replicates + 1;
        }
        dm.has_blocks = true;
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
    const std::vector<std::vector<std::string>>& lvls = levels_per_factor;
    const int k = static_cast<int>(lvls.size());
    if (k < 1 || k > 12) fail("Categorical factorials support 1 to 12 factors.");
    std::vector<int> counts;
    double prod = replicates;
    for (const auto& l : lvls) {
        if (l.size() < 2) fail("Every factor needs at least 2 levels.");
        check_distinct_levels(l);
        counts.push_back(static_cast<int>(l.size()));
        prod *= static_cast<double>(l.size());
    }
    check_run_count(prod, "This categorical factorial");

    std::vector<int> cur(static_cast<size_t>(k), 0);
    std::vector<std::vector<int>> grid;
    generate_mixed_product(counts, 0, cur, grid);

    DesignMatrix dm;
    dm.design_name = "Multi-Factor Categorical (" + std::to_string(k) + " factors)";
    dm.design_type = "Multi-Factor Categorical Factorial";
    dm.default_model_order = 2;
    default_names(dm, factor_names, k);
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
    replicate_design(dm, replicates);
    assign_crossed_blocks(dm, counts, replicates, blocks);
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
    if (a != "L18") fail("Unknown orthogonal array '" + array_name + "'. Available: L4, L8, L9, L12, L18.");
    // L18 (2^1 x 3^7) coded to [-1, 1] and [-1, 0, 1]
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
    const int kc = n_control;
    const int kn = n_noise;
    const auto check_cols = [](const std::string& arr, int k, Eigen::Index max_k, const std::string& kind) {
        if (k < 1 || k > max_k) {
            fail(upper_copy(arr) + " holds at most " + std::to_string(max_k) + " " + kind + " factors, " +
                 std::to_string(k) + " requested.");
        }
    };
    check_cols(inner_array, kc, inner_full.cols(), "control");
    check_cols(outer_array, kn, outer_full.cols(), "noise");
    const int ni = static_cast<int>(inner_full.rows());
    const int no = static_cast<int>(outer_full.rows());

    DesignMatrix dm;
    dm.design_name = "Taguchi Inner-Outer (" + upper_copy(inner_array) + " x " + upper_copy(outer_array) + ")";
    dm.design_type = "Robust Parameter (Inner-Outer Array)";
    dm.default_model_order = 1;

    default_names(dm, control_names, kc, "C");
    DesignMatrix noise;
    default_names(noise, noise_names, kn, "N");
    dm.factor_names.insert(dm.factor_names.end(), noise.factor_names.begin(), noise.factor_names.end());
    check_distinct_levels(dm.factor_names);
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
    const std::vector<int>& lvls = levels;
    const int k = static_cast<int>(lvls.size());
    const int reps = replicates;
    if (k < 1 || k > 8) fail("Variance component designs support 1 to 8 factors.");
    double prod = reps;
    for (int l : lvls) {
        if (l < 2) fail("Every factor needs at least 2 levels.");
        prod *= l;
    }
    if (struct_mode != "nested" && struct_mode != "crossed" && struct_mode != "staggered") {
        fail("Unknown variance component structure '" + structure + "'.");
    }
    if (struct_mode == "staggered") {
        if (k < 2) fail("A staggered nested design needs at least 2 stages.");
        prod = static_cast<double>(lvls[0]) * k * reps;
    }
    check_run_count(prod, "This variance component design");

    DesignMatrix dm;
    default_names(dm, names, k);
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
    } else if (struct_mode == "staggered") {
        dm.design_name = "Variance Component — Staggered Nested (" + std::to_string(k) + " stages)";
        dm.design_type = "Staggered Nested";
        dm.nested = true;
        // k runs per top-level group: run 0 follows the first branch at every stage, and run s
        // (1 <= s < k) leaves it at stage k-s, so every stage has one degree of freedom per group.
        for (int a = 0; a < lvls[0]; ++a) {
            for (int s = 0; s < k; ++s) {
                std::vector<int> run(static_cast<size_t>(k), 0);
                run[0] = a;
                if (s > 0) run[static_cast<size_t>(k - s)] = 1;
                for (int r = 0; r < reps; ++r) rows.push_back(run);
            }
        }
        dm.notes.push_back("Only the first entry of the level list is used: every lower stage has 2 branches in one group and 1 elsewhere.");
    } else {
        dm.design_name = "Variance Component — Balanced Nested (" + std::to_string(k) + " stages)";
        dm.design_type = "Balanced Nested";
        dm.nested = true;
        std::vector<int> cur(static_cast<size_t>(k), 0);
        std::vector<std::vector<int>> grid;
        generate_mixed_product(lvls, 0, cur, grid);
        for (const auto& g : grid) {
            for (int r = 0; r < reps; ++r) rows.push_back(g);
        }
    }

    const int n = static_cast<int>(rows.size());
    dm.coded.resize(n, k);
    std::vector<std::map<std::string, int>> index(static_cast<size_t>(k));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < k; ++j) {
            const int v = rows[static_cast<size_t>(i)][static_cast<size_t>(j)];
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
            // The coded value is the position of the label in cat_levels
            auto& cl = dm.cat_levels[static_cast<size_t>(j)];
            const auto [it, is_new] = index[static_cast<size_t>(j)].emplace(lbl, static_cast<int>(cl.size()));
            if (is_new) cl.push_back(lbl);
            dm.coded(i, j) = static_cast<double>(it->second);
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
    if (k_process < 1 || k_process > 4) fail("Combined designs support 1 to 4 process factors.");
    mopt.q = q_mixture;
    mopt.degree = mix_degree;
    mopt.kind = "simplex_lattice";
    mopt.factor_names = mix_names;
    const DesignMatrix mix = generate_mixture(mopt);

    FactorialOptions fopt;
    fopt.k = k_process;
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
    dm.n_mixture = km;
    dm.default_model_order = std::min(mix_degree, 3);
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
    if (kp >= 4) dm.notes.push_back("The process factors use a half fraction, so their interactions are aliased and are left out of the evaluated model.");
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
    const int kq = k_quant;
    const int ql = quant_levels;
    std::vector<int> qlevels(static_cast<size_t>(kq), ql);
    const DesignMatrix qdm = generate_multilevel_factorial(qlevels, 1, 1, 0, false, seed, quant_names);

    const DesignMatrix cdm = generate_multi_categorical(cat_names, cat_levels, 1, 1, false, seed);
    const int nq = qdm.n_runs();
    const int nc = cdm.n_runs();
    const int kc = cdm.n_factors();
    check_run_count(static_cast<double>(nq) * nc * replicates, "This combined design");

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
    replicate_design(dm, replicates);
    sync_natural_from_coded(dm);
    if (randomize) randomize_design(dm, seed);
    return dm;
}

}  // namespace st::proc::doe
