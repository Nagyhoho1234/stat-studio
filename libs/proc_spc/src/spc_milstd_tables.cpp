// =============================================================================
//  spc_milstd_tables.cpp — military acceptance sampling tables
//
//  The military standards are works of the United States government, in the public domain.
//  Every cell was read from page images and compared with this file (December 2026).
//  MIL-STD-105E (10 May 1989), Tables I, II, III and IV: scan of MIL-STD-105D (29 April 1963)
//    at law.resource.org; the scan of MIL-STD-105E at everyspec.com has the same tables.
//  MIL-STD-414 (11 June 1957), Tables A-1, A-2, B-1 to B-4 and D-1 to D-4: scan at archive.org.
//    Second source for B-3 and D-3: RDT F 2-7T (US Atomic Energy Commission, 1973; osti.gov).
//    Table D-3 has two misprinted sample sizes, 6 for C at AQL 4.0 and 39 for M at AQL 6.5. The
//    2 and 29 used here are in Tables D-1 and D-4 and agree with the factor v printed beside them.
//  MIL-STD-1916 (1 April 1996), Tables I to IV: everyspec.com. Second source for Tables II to
//    IV: MIL-HDBK-1916, Tables D-XXVII to D-XXIX.
//  Revised scheme (ANSI/ASQC Z1.9-1980): that standard is copyrighted and was not used. Its code
//    letters and sample sizes are reproduced in Tables III and IV of J. K. Cook, "Revision to
//    Military Standard 414", Naval Postgraduate School, 1983 (DTIC ADA136785, a US government
//    report). See plan_414_revised for the acceptance constants.
// =============================================================================
#include "spc_milstd_tables.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string_view>

namespace st::proc::spc::milstd {

namespace {

using st::core::ErrorCode;
using st::core::Result;

std::vector<std::string> tokens(const std::string& text) {
    std::istringstream in(text);
    std::vector<std::string> out;
    for (std::string s; in >> s;) out.push_back(s);
    return out;
}

template <size_t N>
size_t lot_row(double lot_size, const std::array<double, N>& upper) {
    size_t i = 0;
    while (i < N && lot_size > upper[i]) ++i;
    return i;
}

// ---- MIL-STD-105E -------------------------------------------------------------
constexpr std::string_view kLetters105 = "ABCDEFGHJKLMNPQRS";

constexpr std::array<double, 14> kLotUpper105 = {8, 15, 25, 50, 90, 150, 280, 500, 1200, 3200, 10000, 35000, 150000, 500000};

// Table I: code letters by lot size.
const std::map<std::string, std::string>& code_letters_105() {
    static const std::map<std::string, std::string> table = {
        {"S-1", "AAAABBBBCCCCDDD"},
        {"S-2", "AAABBBCCCDDDEEE"},
        {"S-3", "AABBCCDDEEFFGGH"},
        {"S-4", "AABCCDEEFGGHJJK"},
        {"I", "AABCCDEFGHJKLMN"},
        {"II", "ABCDEFGHJKLMNPQ"},
        {"III", "BCDEFGHJKLMNPQR"},
    };
    return table;
}

// Tables II-A, II-B and II-C. Columns are the AQL values of aql_values_105().
// v and ^ are the arrows: use the first plan below or above. x: no plan.
// Table II-A: single sampling, normal inspection. Acceptance numbers; rejection number = Ac + 1.
constexpr std::array<const char*, 16> kNormal = {{
    "v v v v v v v v v v v v v v 0 v v 1 2 3 5 7 10 14 21 30",  // A
    "v v v v v v v v v v v v v 0 ^ v 1 2 3 5 7 10 14 21 30 44",  // B
    "v v v v v v v v v v v v 0 ^ v 1 2 3 5 7 10 14 21 30 44 ^",  // C
    "v v v v v v v v v v v 0 ^ v 1 2 3 5 7 10 14 21 30 44 ^ ^",  // D
    "v v v v v v v v v v 0 ^ v 1 2 3 5 7 10 14 21 30 44 ^ ^ ^",  // E
    "v v v v v v v v v 0 ^ v 1 2 3 5 7 10 14 21 ^ ^ ^ ^ ^ ^",  // F
    "v v v v v v v v 0 ^ v 1 2 3 5 7 10 14 21 ^ ^ ^ ^ ^ ^ ^",  // G
    "v v v v v v v 0 ^ v 1 2 3 5 7 10 14 21 ^ ^ ^ ^ ^ ^ ^ ^",  // H
    "v v v v v v 0 ^ v 1 2 3 5 7 10 14 21 ^ ^ ^ ^ ^ ^ ^ ^ ^",  // J
    "v v v v v 0 ^ v 1 2 3 5 7 10 14 21 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // K
    "v v v v 0 ^ v 1 2 3 5 7 10 14 21 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // L
    "v v v 0 ^ v 1 2 3 5 7 10 14 21 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // M
    "v v 0 ^ v 1 2 3 5 7 10 14 21 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // N
    "v 0 ^ v 1 2 3 5 7 10 14 21 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // P
    "0 ^ v 1 2 3 5 7 10 14 21 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // Q
    "^ ^ 1 2 3 5 7 10 14 21 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // R
}};

// Table II-B: single sampling, tightened inspection. Letter S exists for one AQL only.
constexpr std::array<const char*, 17> kTightened = {{
    "v v v v v v v v v v v v v v v v v v 1 2 3 5 8 12 18 27",  // A
    "v v v v v v v v v v v v v v 0 v v 1 2 3 5 8 12 18 27 41",  // B
    "v v v v v v v v v v v v v 0 v v 1 2 3 5 8 12 18 27 41 ^",  // C
    "v v v v v v v v v v v v 0 v v 1 2 3 5 8 12 18 27 41 ^ ^",  // D
    "v v v v v v v v v v v 0 v v 1 2 3 5 8 12 18 27 41 ^ ^ ^",  // E
    "v v v v v v v v v v 0 v v 1 2 3 5 8 12 18 ^ ^ ^ ^ ^ ^",  // F
    "v v v v v v v v v 0 v v 1 2 3 5 8 12 18 ^ ^ ^ ^ ^ ^ ^",  // G
    "v v v v v v v v 0 v v 1 2 3 5 8 12 18 ^ ^ ^ ^ ^ ^ ^ ^",  // H
    "v v v v v v v 0 v v 1 2 3 5 8 12 18 ^ ^ ^ ^ ^ ^ ^ ^ ^",  // J
    "v v v v v v 0 v v 1 2 3 5 8 12 18 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // K
    "v v v v v 0 v v 1 2 3 5 8 12 18 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // L
    "v v v v 0 v v 1 2 3 5 8 12 18 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // M
    "v v v 0 v v 1 2 3 5 8 12 18 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // N
    "v v 0 v v 1 2 3 5 8 12 18 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // P
    "v 0 v v 1 2 3 5 8 12 18 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // Q
    "0 ^ v 1 2 3 5 8 12 18 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // R
    "x x 1 x x x x x x x x x x x x x x x x x x x x x x x",  // S
}};

// Table II-C: single sampling, reduced inspection, as Ac/Re.
constexpr std::array<const char*, 16> kReduced = {{
    "v v v v v v v v v v v v v v 0/1 v v 1/2 2/3 3/4 5/6 7/8 10/11 14/15 21/22 30/31",  // A
    "v v v v v v v v v v v v v 0/1 ^ v 0/2 1/3 2/4 3/5 5/6 7/8 10/11 14/15 21/22 30/31",  // B
    "v v v v v v v v v v v v 0/1 ^ v 0/2 1/3 1/4 2/5 3/6 5/8 7/10 10/13 14/17 21/24 ^",  // C
    "v v v v v v v v v v v 0/1 ^ v 0/2 1/3 1/4 2/5 3/6 5/8 7/10 10/13 14/17 21/24 ^ ^",  // D
    "v v v v v v v v v v 0/1 ^ v 0/2 1/3 1/4 2/5 3/6 5/8 7/10 10/13 14/17 21/24 ^ ^ ^",  // E
    "v v v v v v v v v 0/1 ^ v 0/2 1/3 1/4 2/5 3/6 5/8 7/10 10/13 ^ ^ ^ ^ ^ ^",  // F
    "v v v v v v v v 0/1 ^ v 0/2 1/3 1/4 2/5 3/6 5/8 7/10 10/13 ^ ^ ^ ^ ^ ^ ^",  // G
    "v v v v v v v 0/1 ^ v 0/2 1/3 1/4 2/5 3/6 5/8 7/10 10/13 ^ ^ ^ ^ ^ ^ ^ ^",  // H
    "v v v v v v 0/1 ^ v 0/2 1/3 1/4 2/5 3/6 5/8 7/10 10/13 ^ ^ ^ ^ ^ ^ ^ ^ ^",  // J
    "v v v v v 0/1 ^ v 0/2 1/3 1/4 2/5 3/6 5/8 7/10 10/13 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // K
    "v v v v 0/1 ^ v 0/2 1/3 1/4 2/5 3/6 5/8 7/10 10/13 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // L
    "v v v 0/1 ^ v 0/2 1/3 1/4 2/5 3/6 5/8 7/10 10/13 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // M
    "v v 0/1 ^ v 0/2 1/3 1/4 2/5 3/6 5/8 7/10 10/13 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // N
    "v 0/1 ^ v 0/2 1/3 1/4 2/5 3/6 5/8 7/10 10/13 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // P
    "0/1 ^ v 0/2 1/3 1/4 2/5 3/6 5/8 7/10 10/13 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // Q
    "^ ^ 0/2 1/3 1/4 2/5 3/6 5/8 7/10 10/13 ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^",  // R
}};

// Sample sizes by code letter; for double and multiple plans, of each stage.
// 0: the standard refers to the single (or, for multiple sampling, the double) plan.
constexpr std::array<int, 17> kSingleN = {2, 3, 5, 8, 13, 20, 32, 50, 80, 125, 200, 315, 500, 800, 1250, 2000, 3150};
constexpr std::array<int, 17> kSingleReducedN = {2, 2, 2, 3, 5, 8, 13, 20, 32, 50, 80, 125, 200, 315, 500, 800, 0};
constexpr std::array<int, 17> kDoubleN = {0, 2, 3, 5, 8, 13, 20, 32, 50, 80, 125, 200, 315, 500, 800, 1250, 2000};
constexpr std::array<int, 17> kDoubleReducedN = {0, 0, 0, 2, 3, 5, 8, 13, 20, 32, 50, 80, 125, 200, 315, 500, 0};
constexpr std::array<int, 17> kMultipleN = {0, 0, 0, 2, 3, 5, 8, 13, 20, 32, 50, 80, 125, 200, 315, 500, 800};
constexpr std::array<int, 17> kMultipleReducedN = {0, 0, 0, 0, 0, 2, 3, 5, 8, 13, 20, 32, 50, 80, 125, 200, 0};

// Tables III: Ac/Re of both stages, by the cell of the single plan with the same code
// letter and AQL (the double tables have the same layout as the single ones).
const std::map<std::string, std::string>& double_plans() {
    static const std::map<std::string, std::string> table = {
        {"1", "0/2 1/2"},
        {"2", "0/3 3/4"},
        {"3", "1/4 4/5"},
        {"5", "2/5 6/7"},
        {"7", "3/7 8/9"},
        {"10", "5/9 12/13"},
        {"14", "7/11 18/19"},
        {"21", "11/16 26/27"},
        {"30", "17/22 37/38"},
        {"44", "25/31 56/57"},
        {"8", "3/7 11/12"},
        {"12", "6/10 15/16"},
        {"18", "9/14 23/24"},
        {"27", "15/20 34/35"},
        {"41", "23/29 52/53"},
        {"0/2", "0/2 0/2"},
        {"1/3", "0/3 0/4"},
        {"1/4", "0/4 1/5"},
        {"2/5", "0/4 3/6"},
        {"3/6", "1/5 4/7"},
        {"5/8", "2/7 6/9"},
        {"7/10", "3/8 8/12"},
        {"10/13", "5/10 12/16"},
        {"14/17", "7/12 18/22"},
        {"21/24", "11/17 26/30"},
    };
    return table;
}

// Tables IV: Ac/Re of the seven stages. #: acceptance not permitted at this stage.
const std::map<std::string, std::string>& multiple_plans() {
    static const std::map<std::string, std::string> table = {
        {"1", "#/2 #/2 0/2 0/3 1/3 1/3 2/3"},
        {"2", "#/2 0/3 0/3 1/4 2/4 3/5 4/5"},
        {"3", "#/3 0/3 1/4 2/5 3/6 4/6 6/7"},
        {"5", "#/4 1/5 2/6 3/7 5/8 7/9 9/10"},
        {"7", "0/4 1/6 3/8 5/10 7/11 10/12 13/14"},
        {"10", "0/5 3/8 6/10 8/13 11/15 14/17 18/19"},
        {"14", "1/7 4/10 8/13 12/17 17/20 21/23 25/26"},
        {"21", "2/9 7/14 13/19 19/25 25/29 31/33 37/38"},
        {"30", "4/12 11/19 19/27 27/34 36/40 45/47 53/54"},
        {"44", "6/16 17/27 29/39 40/49 53/58 65/68 77/78"},
        {"8", "0/4 2/7 4/9 6/11 9/12 12/14 14/15"},
        {"12", "0/6 3/9 7/12 10/15 14/17 18/20 21/22"},
        {"18", "1/8 6/12 11/17 16/22 22/25 27/29 32/33"},
        {"27", "3/10 10/17 17/24 24/31 32/37 40/43 48/49"},
        {"41", "6/15 16/25 26/36 37/46 49/55 61/64 72/73"},
        {"0/2", "#/2 #/2 0/2 0/3 0/3 0/3 1/3"},
        {"1/3", "#/2 #/3 0/3 0/4 0/4 1/5 1/5"},
        {"1/4", "#/3 #/3 0/4 0/5 1/6 1/6 2/7"},
        {"2/5", "#/3 0/4 0/5 1/6 2/7 3/7 4/8"},
        {"3/6", "#/4 0/5 1/6 2/7 3/8 4/9 6/10"},
        {"5/8", "#/4 1/6 2/8 3/10 5/11 7/12 9/14"},
        {"7/10", "0/5 1/7 3/9 5/12 7/13 10/15 13/17"},
        {"10/13", "0/6 3/9 6/12 8/15 11/17 14/20 18/22"},
    };
    return table;
}

std::vector<Stage> parse_stages(const std::string& text, int n) {
    std::vector<Stage> out;
    for (const auto& t : tokens(text)) {
        const size_t slash = t.find('/');
        out.push_back({n, t[0] == '#' ? -1 : std::atoi(t.substr(0, slash).c_str()), std::atoi(t.substr(slash + 1).c_str())});
    }
    return out;
}

// ---- MIL-STD-414 --------------------------------------------------------------
constexpr std::string_view kLetters414 = "BCDEFGHIJKLMNOPQ";
constexpr std::array<double, 14> kAql414 = {.04, .065, .10, .15, .25, .40, .65, 1.0, 1.5, 2.5, 4.0, 6.5, 10.0, 15.0};
// Table A-1: largest specified AQL converted to each of the values above.
constexpr std::array<double, 14> kAqlUpper414 = {.049, .069, .109, .164, .279, .439, .699, 1.09, 1.64, 2.79, 4.39, 6.99, 10.9, 16.4};
constexpr std::array<double, 16> kLotUpper414 = {8, 15, 25, 40, 65, 110, 180, 300, 500, 800, 1300, 3200, 8000, 22000, 110000, 550000};

// Table A-2: code letters for inspection levels I to V.
constexpr std::array<const char*, 17> kCode414 = {
    "BBBBC", "BBBBD", "BBBCE", "BBBDF", "BBCEG", "BBDFH", "BCEGI", "BDFHJ", 
    "CEGIK", "DFHJL", "EGIKL", "FHJLM", "GILMN", "HJMNO", "IKNOP", "IKOPQ", "IKPQQ"};

struct VariablesCell {
    int n;     // 0: arrow, use the first plan below
    double k;  // acceptability constant (Form 1)
    double m;  // maximum allowable percent defective (Form 2)
};

// Tables B-1 and B-3: standard deviation method, variability unknown.
constexpr std::array<std::array<VariablesCell, 14>, 16> kUnknownSigma = {{
    {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {3, 1.12, 7.59}, {3, 0.958, 18.86}, {3, 0.765, 26.94}, {3, 0.566, 33.69}, {3, 0.341, 40.47}}},  // B
    {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {4, 1.45, 1.53}, {4, 1.34, 5.50}, {4, 1.17, 10.92}, {4, 1.01, 16.45}, {4, 0.814, 22.86}, {4, 0.617, 29.45}, {4, 0.393, 36.90}}},  // C
    {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {5, 1.65, 1.33},
      {5, 1.53, 3.32}, {5, 1.40, 5.83}, {5, 1.24, 9.80}, {5, 1.07, 14.39}, {5, 0.874, 20.19}, {5, 0.675, 26.56}, {5, 0.455, 33.99}}},  // D
    {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {7, 2.00, 0.422}, {7, 1.88, 1.06}, {7, 1.75, 2.14},
      {7, 1.62, 3.55}, {7, 1.50, 5.35}, {7, 1.33, 8.40}, {7, 1.15, 12.20}, {7, 0.955, 17.35}, {7, 0.755, 23.29}, {7, 0.536, 30.50}}},  // E
    {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {10, 2.24, 0.349}, {10, 2.11, 0.716}, {10, 1.98, 1.30}, {10, 1.84, 2.17},
      {10, 1.72, 3.26}, {10, 1.58, 4.77}, {10, 1.41, 7.29}, {10, 1.23, 10.54}, {10, 1.03, 15.17}, {10, 0.828, 20.74}, {10, 0.611, 27.57}}},  // F
    {{{15, 2.64, 0.099}, {15, 2.53, 0.186}, {15, 2.42, 0.312}, {15, 2.32, 0.503}, {15, 2.20, 0.818}, {15, 2.06, 1.31}, {15, 1.91, 2.11},
      {15, 1.79, 3.05}, {15, 1.65, 4.31}, {15, 1.47, 6.56}, {15, 1.30, 9.46}, {15, 1.09, 13.71}, {15, 0.886, 18.94}, {15, 0.664, 25.61}}},  // G
    {{{20, 2.69, 0.135}, {20, 2.58, 0.228}, {20, 2.47, 0.365}, {20, 2.36, 0.544}, {20, 2.24, 0.846}, {20, 2.11, 1.29}, {20, 1.96, 2.05},
      {20, 1.82, 2.95}, {20, 1.69, 4.09}, {20, 1.51, 6.17}, {20, 1.33, 8.92}, {20, 1.12, 12.99}, {20, 0.917, 18.03}, {20, 0.695, 24.53}}},  // H
    {{{25, 2.72, 0.155}, {25, 2.61, 0.250}, {25, 2.50, 0.380}, {25, 2.40, 0.551}, {25, 2.26, 0.877}, {25, 2.14, 1.29}, {25, 1.98, 2.00},
      {25, 1.85, 2.86}, {25, 1.72, 3.97}, {25, 1.53, 5.97}, {25, 1.35, 8.63}, {25, 1.14, 12.57}, {25, 0.936, 17.51}, {25, 0.712, 23.97}}},  // I
    {{{30, 2.73, 0.179}, {30, 2.61, 0.280}, {30, 2.51, 0.413}, {30, 2.41, 0.581}, {30, 2.28, 0.879}, {30, 2.15, 1.29}, {30, 2.00, 1.98},
      {30, 1.86, 2.83}, {30, 1.73, 3.91}, {30, 1.55, 5.86}, {30, 1.36, 8.47}, {30, 1.15, 12.36}, {30, 0.946, 17.24}, {30, 0.723, 23.58}}},  // J
    {{{35, 2.77, 0.170}, {35, 2.65, 0.264}, {35, 2.54, 0.388}, {35, 2.45, 0.535}, {35, 2.31, 0.847}, {35, 2.18, 1.23}, {35, 2.03, 1.87},
      {35, 1.89, 2.68}, {35, 1.76, 3.70}, {35, 1.57, 5.57}, {35, 1.39, 8.10}, {35, 1.18, 11.87}, {35, 0.969, 16.65}, {35, 0.745, 22.91}}},  // K
    {{{40, 2.77, 0.179}, {40, 2.66, 0.275}, {40, 2.55, 0.401}, {40, 2.44, 0.566}, {40, 2.31, 0.873}, {40, 2.18, 1.26}, {40, 2.03, 1.88},
      {40, 1.89, 2.71}, {40, 1.76, 3.72}, {40, 1.58, 5.58}, {40, 1.39, 8.09}, {40, 1.18, 11.85}, {40, 0.971, 16.61}, {40, 0.746, 22.86}}},  // L
    {{{50, 2.83, 0.163}, {50, 2.71, 0.250}, {50, 2.60, 0.363}, {50, 2.50, 0.503}, {50, 2.35, 0.789}, {50, 2.22, 1.17}, {50, 2.08, 1.71},
      {50, 1.93, 2.49}, {50, 1.80, 3.45}, {50, 1.61, 5.20}, {50, 1.42, 7.61}, {50, 1.21, 11.23}, {50, 1.00, 15.87}, {50, 0.774, 22.00}}},  // M
    {{{75, 2.90, 0.147}, {75, 2.77, 0.228}, {75, 2.66, 0.330}, {75, 2.55, 0.467}, {75, 2.41, 0.720}, {75, 2.27, 1.07}, {75, 2.12, 1.60},
      {75, 1.98, 2.29}, {75, 1.84, 3.20}, {75, 1.65, 4.87}, {75, 1.46, 7.15}, {75, 1.24, 10.63}, {75, 1.03, 15.13}, {75, 0.804, 21.11}}},  // N
    {{{100, 2.92, 0.145}, {100, 2.80, 0.220}, {100, 2.69, 0.317}, {100, 2.58, 0.447}, {100, 2.43, 0.689}, {100, 2.29, 1.02}, {100, 2.14, 1.53},
      {100, 2.00, 2.20}, {100, 1.86, 3.07}, {100, 1.67, 4.69}, {100, 1.48, 6.91}, {100, 1.26, 10.32}, {100, 1.05, 14.75}, {100, 0.819, 20.66}}},  // O
    {{{150, 2.96, 0.134}, {150, 2.84, 0.203}, {150, 2.73, 0.293}, {150, 2.61, 0.413}, {150, 2.47, 0.638}, {150, 2.33, 0.949}, {150, 2.18, 1.43},
      {150, 2.03, 2.05}, {150, 1.89, 2.89}, {150, 1.70, 4.43}, {150, 1.51, 6.57}, {150, 1.29, 9.88}, {150, 1.07, 14.20}, {150, 0.841, 20.02}}},  // P
    {{{200, 2.97, 0.135}, {200, 2.85, 0.204}, {200, 2.73, 0.294}, {200, 2.62, 0.414}, {200, 2.47, 0.637}, {200, 2.33, 0.945}, {200, 2.18, 1.42},
      {200, 2.04, 2.04}, {200, 1.89, 2.87}, {200, 1.70, 4.40}, {200, 1.51, 6.53}, {200, 1.29, 9.81}, {200, 1.07, 14.12}, {200, 0.845, 19.92}}},  // Q
}};

// Tables D-1 and D-3: variability known.
constexpr std::array<std::array<VariablesCell, 14>, 16> kKnownSigma = {{
    {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}},  // B
    {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {2, 1.36, 2.73}, {2, 1.25, 3.90}, {2, 1.09, 6.11}, {2, 0.936, 9.27}, {3, 0.755, 17.74}, {3, 0.573, 24.22}, {4, 0.344, 33.67}}},  // C
    {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {2, 1.58, 1.28},
      {2, 1.42, 2.23}, {2, 1.33, 3.00}, {3, 1.17, 7.56}, {3, 1.01, 10.79}, {3, 0.825, 15.60}, {4, 0.641, 22.97}, {4, 0.429, 31.01}}},  // D
    {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {2, 1.94, 0.310}, {2, 1.81, 0.510}, {3, 1.69, 1.94},
      {3, 1.56, 2.76}, {3, 1.44, 3.85}, {4, 1.28, 6.99}, {4, 1.11, 9.97}, {5, 0.919, 15.21}, {5, 0.728, 20.80}, {6, 0.515, 28.64}}},  // E
    {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {3, 2.19, 0.369}, {3, 2.07, 0.568}, {3, 1.91, 0.959}, {4, 1.80, 1.88},
      {4, 1.69, 2.58}, {4, 1.53, 3.87}, {5, 1.39, 6.05}, {5, 1.20, 8.92}, {6, 0.991, 13.89}, {7, 0.797, 19.46}, {8, 0.584, 26.64}}},  // F
    {{{3, 2.58, 0.079}, {3, 2.49, 0.114}, {4, 2.39, 0.290}, {4, 2.30, 0.399}, {4, 2.14, 0.681}, {5, 2.05, 1.09}, {5, 1.88, 1.76},
      {6, 1.78, 2.57}, {6, 1.62, 3.77}, {7, 1.45, 5.83}, {8, 1.28, 8.62}, {9, 1.07, 12.88}, {11, 0.877, 17.88}, {12, 0.649, 24.88}}},  // G
    {{{4, 2.65, 0.111}, {4, 2.55, 0.161}, {5, 2.46, 0.296}, {5, 2.34, 0.445}, {6, 2.23, 0.721}, {6, 2.08, 1.14}, {7, 1.95, 1.75},
      {7, 1.80, 2.62}, {8, 1.68, 3.68}, {9, 1.49, 5.68}, {10, 1.31, 8.43}, {12, 1.11, 12.35}, {14, 0.906, 17.36}, {16, 0.685, 23.96}}},  // H
    {{{5, 2.69, 0.130}, {6, 2.59, 0.230}, {6, 2.49, 0.321}, {6, 2.37, 0.478}, {7, 2.25, 0.756}, {8, 2.13, 1.14}, {8, 1.96, 1.80},
      {9, 1.83, 2.59}, {10, 1.70, 3.63}, {11, 1.51, 5.60}, {13, 1.34, 8.13}, {15, 1.13, 12.04}, {17, 0.924, 17.05}, {20, 0.706, 23.43}}},  // I
    {{{6, 2.72, 0.145}, {6, 2.58, 0.234}, {7, 2.50, 0.343}, {7, 2.38, 0.507}, {8, 2.26, 0.791}, {9, 2.13, 1.18}, {10, 1.99, 1.79},
      {11, 1.86, 2.57}, {12, 1.72, 3.61}, {13, 1.53, 5.58}, {15, 1.35, 8.13}, {18, 1.15, 11.88}, {21, 0.942, 16.71}, {24, 0.719, 23.13}}},  // J
    {{{7, 2.77, 0.141}, {7, 2.63, 0.226}, {8, 2.54, 0.330}, {9, 2.45, 0.469}, {9, 2.29, 0.760}, {10, 2.16, 1.14}, {11, 2.01, 1.73},
      {12, 1.88, 2.49}, {14, 1.75, 3.43}, {15, 1.56, 5.34}, {18, 1.38, 7.72}, {20, 1.17, 11.57}, {24, 0.964, 16.23}, {27, 0.737, 22.63}}},  // K
    {{{8, 2.77, 0.153}, {8, 2.64, 0.243}, {9, 2.54, 0.351}, {10, 2.45, 0.494}, {11, 2.31, 0.768}, {12, 2.18, 1.15}, {13, 2.03, 1.74},
      {14, 1.89, 2.51}, {15, 1.75, 3.54}, {18, 1.57, 5.29}, {20, 1.38, 7.80}, {23, 1.17, 11.56}, {27, 0.965, 16.27}, {31, 0.741, 22.57}}},  // L
    {{{10, 2.83, 0.141}, {11, 2.72, 0.217}, {11, 2.59, 0.326}, {12, 2.49, 0.461}, {13, 2.35, 0.721}, {14, 2.21, 1.08}, {16, 2.07, 1.62},
      {17, 1.93, 2.35}, {19, 1.79, 3.28}, {22, 1.61, 4.98}, {25, 1.42, 7.34}, {29, 1.21, 10.93}, {33, 0.995, 15.61}, {38, 0.770, 21.77}}},  // M
    {{{14, 2.88, 0.138}, {15, 2.77, 0.211}, {16, 2.65, 0.308}, {17, 2.54, 0.438}, {19, 2.41, 0.673}, {21, 2.27, 1.00}, {23, 2.12, 1.51},
      {25, 1.97, 2.19}, {28, 1.84, 3.05}, {32, 1.65, 4.68}, {36, 1.46, 6.95}, {42, 1.24, 10.40}, {49, 1.03, 14.87}, {56, 0.803, 20.90}}},  // N
    {{{19, 2.92, 0.134}, {20, 2.80, 0.207}, {22, 2.69, 0.296}, {23, 2.57, 0.423}, {25, 2.43, 0.655}, {27, 2.29, 0.980}, {30, 2.14, 1.47},
      {33, 2.00, 2.12}, {36, 1.86, 2.99}, {42, 1.67, 4.55}, {48, 1.48, 6.75}, {55, 1.26, 10.17}, {64, 1.05, 14.58}, {75, 0.819, 20.48}}},  // O
    {{{27, 2.96, 0.129}, {30, 2.84, 0.193}, {31, 2.72, 0.283}, {34, 2.62, 0.397}, {37, 2.47, 0.615}, {40, 2.33, 0.921}, {44, 2.17, 1.39},
      {49, 2.03, 2.00}, {54, 1.89, 2.82}, {61, 1.69, 4.35}, {70, 1.51, 6.48}, {82, 1.29, 9.76}, {95, 1.07, 14.09}, {111, 0.841, 19.90}}},  // P
    {{{37, 2.97, 0.130}, {40, 2.85, 0.196}, {42, 2.73, 0.285}, {45, 2.62, 0.402}, {49, 2.48, 0.620}, {54, 2.34, 0.920}, {59, 2.18, 1.39},
      {65, 2.04, 2.00}, {71, 1.89, 2.82}, {81, 1.70, 4.34}, {93, 1.51, 6.46}, {109, 1.29, 9.73}, {127, 1.07, 14.02}, {147, 0.845, 19.84}}},  // Q
}};

// Tables B-2/B-4 and D-2/D-4 (reduced inspection) repeat rows of the normal tables, one AQL
// column to the right. These are the normal code letters whose rows they repeat;
// '-' has an arrow in every column.
//                                            BCDEFGHIJKLMNOPQ
constexpr std::string_view kReducedUnknown = "BBBBCDEFFGHHIJMN";
constexpr std::string_view kReducedKnown = "----CDEFFGHHIJMN";

// ---- Revised scheme -------------------------------------------------------------
// Code letters for levels S3, S4, I, II, III (Cook 1983, Table III).
constexpr std::array<double, 15> kLotUpperRevised = {8, 15, 25, 50, 90, 150, 280, 400, 500, 1200, 3200, 10000, 35000, 150000, 500000};
constexpr std::array<const char*, 16> kCodeRevised = {
    "BBBBC", "BBBBD", "BBBCE", "BBCDF", "BBDEG", "BCEFH", "BDFGI", "CEGHJ",
    "CEGIJ", "DFHJK", "EGIKL", "FHJLM", "GIKMN", "HJLNP", "HKMPP", "HKNPP"};
// The revised letters, and the letters of 1957 with the same sample sizes (Cook 1983, Table IV,
// variability unknown and known). The AQL columns 0.04, 0.065 and 15 were dropped.
constexpr std::string_view kLettersRevised = "BCDEFGHIJKLMNP";
constexpr std::string_view kRevisedSource = "BCDEFGHIKMNOPQ";
constexpr size_t kFirstAqlRevised = 2;
constexpr size_t kLastAqlRevised = 12;

// ---- MIL-STD-1916 -------------------------------------------------------------
constexpr std::array<double, 10> kLotUpper1916 = {170, 288, 544, 960, 1632, 3072, 5440, 9216, 17408, 30720};

// Table I: code letters for verification levels VII, VI, V, IV, III, II, I.
constexpr std::array<const char*, 11> kCode1916 = {
    "AAAAAAA", "AAAAAAB", "AAAAABC", "AAAABCD", "AAABCDE", "AABCDEE",
    "ABCDEEE", "BCDEEEE", "CDEEEEE", "DEEEEEE", "EEEEEEE"};

// Columns of the following tables: T, VII, VI, V, IV, III, II, I, R. Tightened inspection uses
// the column to the left of the verification level, reduced inspection the one to the right.
// Table II: sample sizes for attributes sampling (accept on zero nonconforming).
constexpr std::array<std::array<int, 9>, 5> kAttributeN = {{
    {{3072, 1280, 512, 192, 80, 32, 12, 5, 3}},  // A
    {{4096, 1536, 640, 256, 96, 40, 16, 6, 3}},  // B
    {{5120, 2048, 768, 320, 128, 48, 20, 8, 3}},  // C
    {{6144, 2560, 1024, 384, 160, 64, 24, 10, 4}},  // D
    {{8192, 3072, 1280, 512, 192, 80, 32, 12, 5}},  // E
}};

// Table III: sample sizes for variables sampling.
constexpr std::array<std::array<int, 9>, 5> kVariablesN = {{
    {{113, 87, 64, 44, 29, 18, 9, 4, 2}},  // A
    {{122, 92, 69, 49, 32, 20, 11, 5, 2}},  // B
    {{129, 100, 74, 54, 37, 23, 13, 7, 2}},  // C
    {{136, 107, 81, 58, 41, 26, 15, 8, 3}},  // D
    {{145, 113, 87, 64, 44, 29, 18, 9, 4}},  // E
}};

// Table III: k criterion (minimum).
constexpr std::array<std::array<double, 9>, 5> kVariablesK = {{
    {{3.51, 3.27, 3.00, 2.69, 2.40, 2.05, 1.64, 1.21, 1.20}},  // A
    {{3.58, 3.32, 3.07, 2.79, 2.46, 2.14, 1.77, 1.33, 1.20}},  // B
    {{3.64, 3.40, 3.12, 2.86, 2.56, 2.21, 1.86, 1.45, 1.20}},  // C
    {{3.69, 3.46, 3.21, 2.91, 2.63, 2.32, 1.93, 1.56, 1.20}},  // D
    {{3.76, 3.51, 3.27, 3.00, 2.69, 2.40, 2.05, 1.64, 1.21}},  // E
}};

// Table III: F criterion (maximum), for two specification limits.
constexpr std::array<std::array<double, 9>, 5> kVariablesF = {{
    {{0.136, 0.145, 0.157, 0.174, 0.193, 0.222, 0.271, 0.370, 0.707}},  // A
    {{0.134, 0.143, 0.154, 0.168, 0.188, 0.214, 0.253, 0.333, 0.707}},  // B
    {{0.132, 0.140, 0.152, 0.165, 0.182, 0.208, 0.242, 0.301, 0.707}},  // C
    {{0.130, 0.138, 0.148, 0.162, 0.177, 0.199, 0.233, 0.283, 0.435}},  // D
    {{0.128, 0.136, 0.145, 0.157, 0.174, 0.193, 0.222, 0.271, 0.370}},  // E
}};

// Table IV: clearance numbers i. 0: not applicable.
constexpr std::array<std::array<int, 9>, 5> kClearance = {{
    {{3867, 2207, 1134, 527, 264, 125, 55, 27, 0}},  // A
    {{7061, 3402, 1754, 842, 372, 180, 83, 36, 0}},  // B
    {{11337, 5609, 2524, 1237, 572, 246, 116, 53, 0}},  // C
    {{16827, 8411, 3957, 1714, 815, 368, 155, 73, 0}},  // D
    {{26912, 11868, 5709, 2605, 1101, 513, 228, 96, 0}},  // E
}};

// Table IV: sampling fractions f. Row A starts at the first entry and each later row one further on.
constexpr std::array<const char*, 13> kFraction = {
    "1/3", "4/17", "1/6", "2/17", "1/12", "1/17", "1/24", "1/34", "1/48", "1/68", "1/96", "1/136", "1/192"};

}  // namespace

const std::vector<double>& aql_values_105() {
    static const std::vector<double> values = {.010, .015, .025, .040, .065, .10, .15, .25, .40, .65, 1.0, 1.5, 2.5,
                                               4.0, 6.5, 10, 15, 25, 40, 65, 100, 150, 250, 400, 650, 1000};
    return values;
}

Result<AttributePlan> plan_105e(double lot_size, const std::string& level, double aql, Inspection inspection, PlanKind kind) {
    const auto codes = code_letters_105().find(level);
    if (codes == code_letters_105().end()) {
        return st::core::make_error(ErrorCode::InvalidArgument, "Unknown inspection level " + level + ".");
    }
    const auto& aqls = aql_values_105();
    const auto col_it = std::find_if(aqls.begin(), aqls.end(), [&](double a) { return std::abs(a - aql) < 1e-9 * a; });
    if (col_it == aqls.end()) {
        return st::core::make_error(ErrorCode::InvalidArgument,
            "MIL-STD-105E has no plans for this AQL. Use one of 0.010, 0.015, 0.025, 0.040, 0.065, 0.10, 0.15, 0.25, "
            "0.40, 0.65, 1.0, 1.5, 2.5, 4.0, 6.5, 10, 15, 25, 40, 65, 100, 150, 250, 400, 650 or 1000.");
    }
    const size_t col = static_cast<size_t>(col_it - aqls.begin());
    const bool reduced = inspection == Inspection::Reduced;
    const auto cell_at = [&](size_t row) {
        const char* text = reduced ? kReduced.at(row) : (inspection == Inspection::Tightened ? kTightened.at(row) : kNormal.at(row));
        return tokens(text).at(col);
    };

    AttributePlan plan;
    const char code = codes->second[lot_row(lot_size, kLotUpper105)];
    plan.letter_table1 = std::string(1, code);
    size_t row = kLetters105.find(code);
    std::string cell = cell_at(row);
    while (cell == "v" || cell == "^") {
        row = cell == "v" ? row + 1 : row - 1;
        cell = cell_at(row);
    }
    plan.letter = std::string(1, kLetters105[row]);

    // Cells marked "use the corresponding single plan", and the letters that refer multiple
    // sampling to the double plan, have no stage size of their own.
    const bool zero = cell == "0" || cell == "0/1";
    const int multiple_n = (reduced ? kMultipleReducedN : kMultipleN)[row];
    const int double_n = (reduced ? kDoubleReducedN : kDoubleN)[row];
    if (kind == PlanKind::Multiple && !zero && multiple_n > 0) {
        plan.kind = PlanKind::Multiple;
        plan.stages = parse_stages(multiple_plans().at(cell), multiple_n);
    } else if (kind != PlanKind::Single && !zero && double_n > 0) {
        plan.kind = PlanKind::Double;
        plan.stages = parse_stages(double_plans().at(cell), double_n);
    } else {
        const int n = (reduced ? kSingleReducedN : kSingleN)[row];
        if (reduced) {
            plan.stages = parse_stages(cell, n);
        } else {
            const int ac = std::atoi(cell.c_str());
            plan.stages = {{n, ac, ac + 1}};
        }
    }
    return plan;
}

Result<VariablesPlan> plan_414(double lot_size, const std::string& level, double aql, Inspection inspection, bool sigma_known) {
    constexpr std::array<std::string_view, 5> levels = {"I", "II", "III", "IV", "V"};
    const auto lv = std::find(levels.begin(), levels.end(), level);
    if (lv == levels.end()) return st::core::make_error(ErrorCode::InvalidArgument, "Unknown inspection level " + level + ".");
    size_t col = 0;
    while (col < kAqlUpper414.size() && aql > kAqlUpper414[col] + 1e-12) ++col;
    if (!(aql > 0.0) || col == kAqlUpper414.size()) {
        return st::core::make_error(ErrorCode::InvalidArgument, "MIL-STD-414 has no plans for this AQL; it covers up to 16.4%.");
    }

    VariablesPlan plan;
    plan.aql = kAql414[col];
    if (inspection == Inspection::Tightened) {
        if (col == 0) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "Not available: MIL-STD-414 has no tightened plan for an AQL of 0.04%.");
        }
        --col;
    } else if (inspection == Inspection::Reduced) {
        if (++col == kAql414.size()) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "Not available: MIL-STD-414 has no reduced plan for an AQL of 15%.");
        }
    }
    const char code = kCode414[lot_row(lot_size, kLotUpper414)][lv - levels.begin()];
    plan.letter_table = std::string(1, code);
    const auto& table = sigma_known ? kKnownSigma : kUnknownSigma;
    for (size_t row = kLetters414.find(code); row < kLetters414.size(); ++row) {
        size_t source = row;
        if (inspection == Inspection::Reduced) {
            const char letter = (sigma_known ? kReducedKnown : kReducedUnknown)[row];
            if (letter == '-') continue;
            source = kLetters414.find(letter);
        }
        const VariablesCell& cell = table[source][col];
        if (cell.n == 0) continue;
        plan.letter = std::string(1, kLetters414[row]);
        plan.n = cell.n;
        plan.k = cell.k;
        plan.m = cell.m;
        return plan;
    }
    return st::core::make_error(ErrorCode::InvalidArgument, "Not available: MIL-STD-414 has no plan for this combination.");
}

Result<VariablesPlan> plan_414_revised(double lot_size, const std::string& level, double aql, bool sigma_known) {
    constexpr std::array<std::string_view, 5> levels = {"S3", "S4", "I", "II", "III"};
    const auto lv = std::find(levels.begin(), levels.end(), level);
    if (lv == levels.end()) {
        return st::core::make_error(ErrorCode::InvalidArgument,
            "The revised code letters have the inspection levels S3, S4, I, II and III; II is the usual one.");
    }
    size_t col = kFirstAqlRevised;
    while (col <= kLastAqlRevised && std::abs(kAql414[col] - aql) > 1e-9) ++col;
    if (col > kLastAqlRevised) {
        return st::core::make_error(ErrorCode::InvalidArgument,
            "Not available: the revised scheme has plans for an AQL of 0.10, 0.15, 0.25, 0.40, 0.65, 1.0, 1.5, 2.5, 4.0, "
            "6.5 or 10%.");
    }

    VariablesPlan plan;
    plan.aql = kAql414[col];
    const char code = kCodeRevised[lot_row(lot_size, kLotUpperRevised)][lv - levels.begin()];
    plan.letter_table = std::string(1, code);
    const auto& table = sigma_known ? kKnownSigma : kUnknownSigma;
    for (size_t row = kLettersRevised.find(code); row < kLettersRevised.size(); ++row) {
        const VariablesCell& cell = table[kLetters414.find(kRevisedSource[row])][col];
        if (cell.n == 0) continue;
        plan.letter = std::string(1, kLettersRevised[row]);
        plan.n = cell.n;
        plan.k = cell.k;
        plan.m = cell.m;
        return plan;
    }
    return st::core::make_error(ErrorCode::InvalidArgument, "Not available: the revised scheme has no plan for this combination.");
}

Plan1916 plan_1916(double lot_size, int level, Inspection inspection) {
    const size_t vl = static_cast<size_t>(std::clamp(level, 1, 7));
    Plan1916 plan;
    plan.letter = kCode1916[lot_row(lot_size, kLotUpper1916)][7 - vl];
    const size_t row = static_cast<size_t>(plan.letter - 'A');
    size_t col = 8 - vl;
    if (inspection == Inspection::Tightened) --col;
    // Table IV, note 2: there is no reduced plan in the screening phase.
    plan.clearance = kClearance[row][col];
    if (inspection == Inspection::Reduced) ++col;
    plan.n_attributes = kAttributeN[row][col];
    plan.n_variables = kVariablesN[row][col];
    plan.k = kVariablesK[row][col];
    plan.f = kVariablesF[row][col];
    plan.sampling_fraction = kFraction[row + col];
    return plan;
}

double min_sampling_fraction_1916(int n_attributes, int clearance) {
    const double na = n_attributes;
    const double i = clearance;
    const double s1 = (na + 1.0) * std::exp(na * std::log1p(1.0 / na));
    const double s2 = (i + 1.0) * std::exp(i * std::log1p(1.0 / i));
    const double s3 = std::exp(-i * std::log1p(-1.0 / s1));
    return (s1 - 1.0) / (s2 * s3);
}

}  // namespace st::proc::spc::milstd
