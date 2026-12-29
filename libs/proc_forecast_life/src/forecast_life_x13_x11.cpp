// =============================================================================
//  forecast_life_x13_x11.cpp — X-11 seasonal adjustment step of X-13ARIMA-SEATS with
//  automatic filters, extreme values, tests for seasonality and monitoring statistics.
//  Source of the rules and of the tables of filter weights: see forecast_life_x13.hpp.
// =============================================================================

#include "forecast_life_x13.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace st::proc::fl_detail::x13 {

namespace {

using Vec = std::vector<double>;

size_t at(int i) { return static_cast<size_t>(i); }

// Henderson filter weights: centre weight first (hender.f)
Vec henderson_weights(int terms) {
    const double y = (terms + 3) / 2;
    const double y1 = (y - 1.0) * (y - 1.0), y2 = y * y, y3 = (y + 1.0) * (y + 1.0);
    const double y4 = 3.0 * y2 - 16.0, y5 = 4.0 * y2;
    const double den = 8.0 * y * (y2 - 1.0) * (y5 - 1.0) * (y5 - 9.0) * (y5 - 25.0) / 315.0;
    Vec w(at((terms + 1) / 2));
    for (size_t i = 0; i < w.size(); ++i) {
        const double x = static_cast<double>(i * i);
        w[i] = (y1 - x) * (y2 - x) * (y3 - x) * (y4 - 11.0 * x) / den;
    }
    return w;
}

// Musgrave weights for an end of the series, `used` of `terms` values available (hndend.f)
Vec end_weights(int used, int terms, const Vec& centre, double r) {
    const int half = terms / 2;
    Vec cw(at(terms));
    for (int i = 0; i < terms; ++i) cw[at(i)] = centre[at(std::abs(i - half))];
    double u1 = 0.0, u2 = 0.0;
    for (int j = used + 1; j <= terms; ++j) {
        u1 += cw[at(j - 1)];
        u2 += (j - (used + 1) / 2.0) * cw[at(j - 1)];
    }
    Vec out(at(used));
    const double m = used;
    for (int i = 1; i <= used; ++i) {
        const double c1 = (i - (m + 1.0) / 2.0) * r;
        const double c2 = 1.0 + m * (m - 1.0) * (m + 1.0) / 12.0 * r;
        out[at(i - 1)] = cw[at(i - 1)] + u1 / m + u2 * c1 / c2;
    }
    return out;
}

// m x n moving average of x[ib..ie] into y (averag.f)
void moving_average(const Vec& x, Vec& y, int ib, int ie, int m, int n) {
    const int ki = (m + n) / 2 - 1;
    for (int k = ib + ki; k <= ie - ki; ++k) {
        double sum = 0.0;
        for (int i = k - ki; i < k - ki + m; ++i) {
            for (int j = i; j < i + n; ++j) sum += x[at(j)];
        }
        y[at(k)] = sum / (m * n);
    }
}

// End weights of the 3x9 and 3x15 seasonal filters (vsfb.f)
constexpr double kEnd9[] = {
    .246, .221, .197, .173, .112, .051,
    .208, .192, .176, .160, .144, .092, .028,
    .173, .163, .154, .143, .133, .123, .079, .032,
    .141, .137, .132, .128, .123, .117, .113, .075, .034,
    .084, .120, .118, .117, .116, .114, .113, .111, .073, .034};
constexpr double kEnd15[] = {
    .16000, .16000, .16000, .16000, .16000, .06667, .06667, .04444, .02222,
    .14667, .14667, .14667, .14667, .14667, .06667, .06667, .06667, .04444, .02220,
    .13333, .13333, .13333, .13333, .13333, .06667, .06667, .06667, .06667, .04444, .02223,
    .12000, .12000, .12000, .12000, .12000, .06667, .06667, .06667, .06667, .06667, .04444, .02221,
    .10667, .10667, .10667, .10667, .10667, .06667, .06667, .06667, .06667, .06667, .06667, .04444, .02219,
    .09333, .09333, .09333, .09333, .09333, .06667, .06667, .06667, .06667, .06667, .06667, .06667, .04444, .02222,
    .08000, .08000, .08000, .08000, .08000, .06667, .06667, .06667, .06667, .06667, .06667, .06667, .06667, .04444,
    .02220,
    .07111, .07111, .07111, .07111, .07111, .06667, .06667, .06667, .06667, .06667, .06667, .06667, .06667, .06667,
    .04444, .02220};

// Positions count from 1 for the first period of the first year, so that position mod sp is the period.
class X11 {
public:
    X11(const X11Input& in, const st::core::JobContext& job) : in_(in), job_(job), sp_(in.sp) {
        mult_ = in.mode == X11Mode::Multiplicative;
        first_ = in.first_period;
        last_ = first_ + static_cast<int>(in.y.size()) - 1;
        first_obs_ = first_ + in.first;
        last_obs_ = first_ + in.last;
        const size_t size = at(last_ + 1);
        base_.assign(size, 0.0);
        std::copy(in.y.begin(), in.y.end(), base_.begin() + first_);
        work_ = base_;
        for (Vec* v : {&trend_, &season_, &si_, &adjusted_, &irregular_, &extreme_}) v->assign(size, neutral());
        weight_.assign(size, 1.0);
        const int h = in.henderson;
        tic_ = sp_ == 4 && h <= 5 ? 0.001 : h > 0 && h <= 9 ? 1.0 : h > 13 ? 4.5 : 3.5;
        if (sp_ == 4 && h >= 7) tic_ = 4.5;
        filter_ = in.seasonal_filter;
    }

    st::core::Result<X11Result> run() {
        X11Result out;
        const int half = sp_ / 2;
        for (int part = 0; part < 3; ++part) {  // B, C and D
            if (job_.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
            part_ = part;
            moving_average(work_, trend_, first_, last_, 2, sp_);
            const int a = first_ + half, b = last_ - half;
            remove(si_, work_, trend_, a, b);
            if (part == 0) {
                out.tests.f_b1 = stable_f(si_, std::max(a, first_obs_ + half), std::min(b, last_obs_ - half), out.tests.p_b1);
                replace_extremes(1, a, b);
            } else {
                seasonal_filter(a, b, 3);
            }
            for (int i = b + 1; i <= last_; ++i) season_[at(i)] = season_[at(i - sp_)];
            for (int i = a - 1; i >= first_; --i) season_[at(i)] = season_[at(i + sp_)];
            remove(adjusted_, work_, season_, first_, last_);
            fit_trend();
            remove(si_, work_, trend_, first_, last_);
            if (part == 2) break;
            if (part == 0) {
                replace_extremes(2, first_, last_);
            } else {
                seasonal_filter(first_, last_, 5);
            }
            remove(adjusted_, base_, season_, first_, last_);
            remove(irregular_, adjusted_, trend_, first_, last_);
            find_extremes(irregular_, first_, last_);
            for (int i = first_; i <= last_; ++i) {
                const double v = irregular_[at(i)], w = weight_[at(i)];
                extreme_[at(i)] = mult_ ? v / (1.0 + w * (v - 1.0)) : v * (1.0 - w);
            }
            remove(work_, base_, extreme_, first_, last_);
        }
        // Part D: the seasonal filter is chosen by the moving seasonality ratio (sfmsr.f)
        const auto msr = [&](int end) { return moving_seasonality_ratio(first_, end); };
        bool by_default = false;
        if (filter_ == 0) {
            int end = last_obs_ - last_obs_ % sp_;
            while (filter_ == 0) {
                if (end - first_ + 1 < 5 * sp_) {
                    filter_ = 5;
                    by_default = true;
                    break;
                }
                const double r = msr(end);
                if (r <= 2.5) filter_ = 3;
                else if (r >= 6.5) filter_ = 9;
                else if (r >= 3.5 && r <= 5.5) filter_ = 5;
                else end -= sp_;
            }
        }
        out.msr = msr(last_obs_);
        seasonal_filter(first_, last_, filter_);
        out.filter_3x5 = filter_ == 5 && !by_default;
        out.seasonal_filter = used_filter_ == 99 ? "stable" : used_filter_ == 1 ? "3x1" : "3x" + std::to_string(used_filter_);

        Vec si = si_;
        restore(si, extreme_);
        run_tests(si, out.tests);
        remove(adjusted_, work_, season_, first_, last_);
        fit_trend();
        remove(adjusted_, base_, season_, first_, last_);
        remove(irregular_, adjusted_, trend_, first_, last_);
        out.henderson = henderson_;
        out.ic_ratio = ic_ratio_;
        const auto cut = [&](const Vec& v) { return Vec(v.begin() + first_, v.begin() + last_ + 1); };
        out.seasonal = cut(season_);
        out.adjusted = cut(adjusted_);
        out.trend = cut(trend_);
        out.irregular = cut(irregular_);
        out.weights = cut(weight_);
        out.si = cut(si);
        for (const Vec* v : {&out.seasonal, &out.trend}) {
            if (std::any_of(v->begin(), v->end(), [&](double x) { return !std::isfinite(x) || (mult_ && x <= 0.0); })) {
                return st::core::make_error(st::core::ErrorCode::ConvergenceFailed,
                                            "The X-11 filters gave factors that are not positive; an additive adjustment "
                                            "(no transformation) may be possible.");
            }
        }
        return out;
    }

private:
    [[nodiscard]] double neutral() const { return mult_ ? 1.0 : 0.0; }

    void remove(Vec& out, const Vec& x, const Vec& part, int a, int b) const {
        for (int i = a; i <= b; ++i) out[at(i)] = mult_ ? x[at(i)] / part[at(i)] : x[at(i)] - part[at(i)];
    }
    void restore(Vec& x, const Vec& part) const {
        for (int i = first_; i <= last_; ++i) x[at(i)] = mult_ ? x[at(i)] * part[at(i)] : x[at(i)] + part[at(i)];
    }

    // vtc.f and hndtrn.f
    void fit_trend() {
        const auto centre = [&](int terms) {
            const Vec w = henderson_weights(terms);
            for (int i = first_ + terms / 2; i <= last_ - terms / 2; ++i) {
                double v = w[0] * adjusted_[at(i)];
                for (int k = 1; k <= terms / 2; ++k) v += w[at(k)] * (adjusted_[at(i - k)] + adjusted_[at(i + k)]);
                trend_[at(i)] = v;
            }
        };
        int terms = sp_ + 1;
        centre(terms);
        double change_c = 0.0, change_i = 0.0;
        const auto irregular = [&](int i) {
            return mult_ ? adjusted_[at(i)] / trend_[at(i)] : adjusted_[at(i)] - trend_[at(i)];
        };
        for (int i = first_ + terms / 2; i <= last_obs_ - terms / 2 - 1; ++i) {
            const double c = trend_[at(i)], e = irregular(i);
            change_c += std::abs(trend_[at(i + 1)] - c) / (mult_ ? c : 1.0);
            change_i += std::abs(irregular(i + 1) - e) / (mult_ ? e : 1.0);
        }
        ic_ratio_ = change_c > 0.0 ? change_i / change_c : 999.0;
        const double r = change_c > 0.0 ? ic_ratio_ * 12.0 / sp_ : 999.0;
        int wanted = terms;
        if (in_.henderson > 0) {
            wanted = in_.henderson;
        } else if (r < 1.0) {
            if (sp_ == 12) {
                wanted = 9;
                tic_ = 1.0;  // stays for later passes with 13 terms, as in vtc.f
            }
        } else if (part_ != 0 && r >= 3.5) {
            wanted = sp_ == 4 ? 7 : 23;
            tic_ = 4.5;
        }
        if (wanted != terms) centre(wanted);
        henderson_ = terms = wanted;
        if (terms == 7) {  // the 5-term filter one value further out
            const Vec w = henderson_weights(5);
            for (const int i : {first_ + 2, last_ - 2}) {
                trend_[at(i)] = w[0] * adjusted_[at(i)] + w[1] * (adjusted_[at(i - 1)] + adjusted_[at(i + 1)]) +
                                w[2] * (adjusted_[at(i - 2)] + adjusted_[at(i + 2)]);
            }
            tic_ = 0.001;
            terms = 5;
        }
        const double beta = 4.0 / (tic_ * tic_ * std::numbers::pi);
        const Vec w = henderson_weights(terms);
        for (int i = 0; i < terms / 2; ++i) {
            const int used = (terms + 1) / 2 + i;
            const Vec e = end_weights(used, terms, w, beta);
            double start = 0.0, end = 0.0;
            for (int j = 0; j < used; ++j) {
                start += e[at(used - 1 - j)] * adjusted_[at(first_ + j)];
                end += e[at(used - 1 - j)] * adjusted_[at(last_ - j)];
            }
            trend_[at(first_ + i)] = start;
            trend_[at(last_ - i)] = end;
        }
        if (mult_) mend_trend();
    }

    // A trend that is not positive takes the values around the gap (chktrn.f)
    void mend_trend() {
        for (int i = first_; i <= last_; ++i) {
            if (trend_[at(i)] > 0.0) continue;
            int before = i - 1, after = i + 1;
            while (before >= first_ && !(trend_[at(before)] > 0.0)) --before;
            while (after <= last_ && !(trend_[at(after)] > 0.0)) ++after;
            const bool has_before = before >= first_, has_after = after <= last_;
            if (has_before && has_after) trend_[at(i)] = (trend_[at(before)] + trend_[at(after)]) / 2.0;
            else if (has_before) trend_[at(i)] = trend_[at(before)];
            else if (has_after) trend_[at(i)] = trend_[at(after)];
        }
    }

    // vsfb.f and vsfc.f: seasonal factors of si_[a..b]
    void seasonal_filter(int a, int b, int filter) {
        if (in_.seasonal_filter != 0) filter = in_.seasonal_filter;
        if (b - a + 1 < 5 * sp_) filter = 99;
        for (int j = a; j < a + sp_; ++j) {
            Vec x;
            for (int i = j; i <= b; i += sp_) x.push_back(si_[at(i)]);
            const Vec s = filter_years(x, filter);
            for (size_t k = 0; k < s.size(); ++k) season_[at(j + static_cast<int>(k) * sp_)] = s[k];
        }
        // The factors of a year average to one (or zero)
        Vec mean(season_.size(), neutral());
        moving_average(season_, mean, a, b, 2, sp_);
        const int half = sp_ / 2;
        const int lo = a + half, hi = b - half;
        for (int i = 1; i <= half; ++i) {
            mean[at(lo - i)] = used_filter_ == 99 ? mean[at(lo - i + sp_)] : mean[at(lo)];
        }
        for (int i = 1; i <= half; ++i) {
            mean[at(hi + i)] = used_filter_ == 99 ? mean[at(hi + i - sp_)] : mean[at(hi)];
        }
        remove(season_, season_, mean, a, b);
    }

    Vec filter_years(const Vec& x, int filter) {
        const int k = static_cast<int>(x.size());
        const int n = k - 1;
        const auto v = [&](int i) { return x[at(i)]; };
        if (filter == 15 && k < 20) filter = 99;
        used_filter_ = filter;
        Vec s(x.size(), 0.0);
        const auto mirrored = [&](int position, std::initializer_list<double> w, double den) {
            double lo = 0.0, hi = 0.0;
            int j = 0;
            for (const double c : w) {
                lo += c * v(j);
                hi += c * v(n - j);
                ++j;
            }
            s[at(position)] = lo / den;
            s[at(n - position)] = hi / den;
        };
        if (filter == 1) {
            moving_average(x, s, 0, n, 1, 3);
            mirrored(0, {0.61, 0.39}, 1.0);
        } else if (filter == 3) {
            moving_average(x, s, 0, n, 3, 3);
            mirrored(0, {11.0, 11.0, 5.0}, 27.0);
            if (k == 3) s[1] = (v(0) + v(1) + v(2)) / 3.0;
            else mirrored(1, {0.7, 1.0, 0.7, 0.3}, 2.7);
        } else if (filter == 5) {
            moving_average(x, s, 0, n, 3, 5);
            mirrored(0, {17.0, 17.0, 17.0, 9.0}, 60.0);
            if (k == 4) s[1] = s[2] = (v(0) + v(1) + v(2) + v(3)) / 4.0;
            else mirrored(1, {15.0, 15.0, 15.0, 11.0, 4.0}, 60.0);
            if (k == 5) s[2] = (v(0) + v(1) + v(2) + v(3) + v(4)) / 5.0;
            else if (k > 5) mirrored(2, {9.0, 13.0, 13.0, 13.0, 8.0, 4.0}, 60.0);
        } else if (filter == 9 || filter == 15) {
            moving_average(x, s, 0, n, 3, filter);
            const double* w = filter == 9 ? kEnd9 : kEnd15;
            const int ends = filter == 9 ? 5 : 8;
            for (int i = 0; i < ends && i <= n - i; ++i) {
                const int used = i + 1 + ends;
                if (used > k) {
                    s[at(i)] = s[at(n - i)] = std::accumulate(x.begin(), x.end(), 0.0) / k;
                } else {
                    double lo = 0.0, hi = 0.0, sum = 0.0;
                    for (int l = 0; l < used; ++l) {
                        lo += w[l] * v(l);
                        hi += w[l] * v(n - l);
                        sum += w[l];
                    }
                    s[at(i)] = lo / sum;
                    s[at(n - i)] = hi / sum;
                }
                w += used;
            }
        } else {
            std::fill(s.begin(), s.end(), std::accumulate(x.begin(), x.end(), 0.0) / k);
        }
        return s;
    }

    // si.f: preliminary seasonal factors and replacement of the extreme SI values
    void replace_extremes(int section, int a, int b) {
        seasonal_filter(a, b, section == 1 ? 3 : 5);
        remove(irregular_, si_, season_, a, b);
        find_extremes(irregular_, a, b);
        // replac.f: the average of the value times its weight and the nearest four full values
        for (int first = a; first < a + sp_; ++first) {
            const int end = first + (b - first) / sp_ * sp_;
            double average = 0.0;
            for (int i = first; i <= end; i += sp_) average += si_[at(i)];
            average /= (end - first) / sp_ + 1;
            for (int j = first; j <= end; j += sp_) {
                if (weight_[at(j)] == 1.0) continue;
                double sum = weight_[at(j)] * si_[at(j)];
                int n = 0;
                const auto take = [&](int m) {
                    if (n < 4 && m >= first && m <= end && m != j && weight_[at(m)] == 1.0) {
                        sum += si_[at(m)];
                        ++n;
                        return true;
                    }
                    return false;
                };
                if (j - sp_ <= first) {
                    for (int m = first; m <= end && n < 4; m += sp_) take(m);
                } else if (j + sp_ >= end) {
                    for (int m = end; m >= first && n < 4; m -= sp_) take(m);
                } else {  // two on either side, more from one side when the other has none left
                    int up = j, down = j;
                    int need_up = 2, need_down = 2;
                    for (; up + sp_ <= end && need_up > 0;) need_up -= take(up += sp_) ? 1 : 0;
                    need_down += need_up;
                    for (; down - sp_ >= first && need_down > 0;) need_down -= take(down -= sp_) ? 1 : 0;
                    for (; up + sp_ <= end && n < 4;) take(up += sp_);
                }
                si_[at(j)] = n < 4 ? average : sum / (n + weight_[at(j)]);
            }
        }
        seasonal_filter(a, b, section == 1 ? 3 : 5);
    }

    // xtrm.f: weights from the standard deviations over five years, moving by one year
    void find_extremes(const Vec& x, int a, int b) {
        std::fill(weight_.begin(), weight_.end(), 1.0);
        const int n1 = 2 * sp_, n2 = n1 + sp_ - 1, n3 = n2 + n1;
        const int jfda = (a + sp_ - 2) / sp_ * sp_ + 1;
        const int jlda = b / sp_ * sp_ - n3;
        const int nfda = (a - 1) / sp_ * sp_ + 1;
        int nlda = ((b - 1) / sp_ + 1) * sp_ - n3;
        if (jlda < jfda) nlda = nfda;
        for (int step = 1; step <= 2; ++step) {
            const auto deviation = [&](int l, int m) {
                double sum = 0.0;
                int count = 0;
                for (int i = std::max(l, a); i <= std::min(m, b); ++i) {
                    if (step == 2 && weight_[at(i)] == 0.0) continue;
                    const double d = x[at(i)] - neutral();
                    sum += d * d;
                    ++count;
                }
                return count > 0 ? std::sqrt(sum / count) : 0.0;
            };
            for (int i = nfda; i <= nlda; i += sp_) {
                int j, k, l, m;
                if (nlda <= nfda) {
                    j = l = a;
                    k = m = b;
                } else if (i <= nfda) {
                    j = l = a;
                    k = nfda + n2;
                    m = jfda + n3;
                } else if (i < nlda) {
                    j = i + n1;
                    k = i + n2;
                    l = i;
                    m = i + n3;
                } else {
                    j = nlda + n1;
                    k = m = b;
                    l = jlda;
                }
                const double sd = deviation(l, m);
                if (!(sd > 0.0)) continue;
                for (int t = j; t <= std::min(k, b); ++t) {
                    double& w = weight_[at(t)];
                    const double z = std::abs(x[at(t)] - neutral()) / sd;
                    if (z <= in_.sigma_upper) {
                        if (z > in_.sigma_lower && step == 2) {
                            w = (in_.sigma_upper - z) / (in_.sigma_upper - in_.sigma_lower);
                        }
                    } else if (step == 1) {
                        w = 0.0;
                    } else if (w > 0.0) {
                        w = -1.0;  // counts as extreme, set to zero below
                    }
                }
            }
        }
        for (double& w : weight_) w = std::max(w, 0.0);
    }

    // vsfa.f
    [[nodiscard]] double moving_seasonality_ratio(int a, int b) const {
        double r1 = 0.0, r2 = 0.0;
        for (int j = a; j < a + sp_; ++j) {
            Vec x;
            for (int i = j; i <= b; i += sp_) x.push_back(si_[at(i)]);
            const int k = static_cast<int>(x.size());
            if (k < 3) return kNaN;
            const double lo = (x[0] + x[1] + x[2]) / 3.0;
            const double hi = (x[at(k - 1)] + x[at(k - 2)] + x[at(k - 3)]) / 3.0;
            x.insert(x.begin(), 3, lo);
            x.insert(x.end(), 3, hi);
            Vec s(x.size(), 0.0);
            moving_average(x, s, 0, k + 5, 1, 7);
            const int n = k - 1;
            static constexpr double c[] = {1.00000, 1.02584, 1.01779, 1.01383, 1.00000, 3.00000, 1.55291, 1.30095};
            double ci, cs;
            if (n < 6) {
                ci = n >= 2 ? c[n - 2] : 1.0;
                cs = c[n + 2];
            } else {
                cs = n * 1.732051 / (8.485281 + (n - 6) * 1.732051);
                ci = n * 12.247449 / (73.239334 + (n - 6) * 12.247449);
            }
            double sum_i = 0.0, sum_s = 0.0;
            for (int i = 4; i < k + 3; ++i) {
                const auto irr = [&](int t) { return mult_ ? x[at(t)] / s[at(t)] : x[at(t)] - s[at(t)]; };
                sum_i += std::abs(irr(i) - irr(i - 1)) / (mult_ ? irr(i - 1) : 1.0);
                sum_s += std::abs(s[at(i)] - s[at(i - 1)]) / (mult_ ? s[at(i - 1)] : 1.0);
            }
            r1 += sum_i * ci;
            r2 += sum_s * cs;
        }
        return r2 > 0.0 && r1 <= 999.0 * r2 ? r1 / r2 : 999.99;
    }

    // ftest.f
    double stable_f(const Vec& x, int a, int b, double& p) const {
        double total = 0.0, square = 0.0, between = 0.0;
        int n = 0;
        p = kNaN;
        for (int i = 0; i < sp_; ++i) {
            double sum = 0.0;
            int count = 0;
            for (int j = a + i; j <= b; j += sp_) {
                sum += x[at(j)];
                square += x[at(j)] * x[at(j)];
                ++count;
            }
            if (count == 0) return kNaN;
            between += sum * sum / count;
            total += sum;
            n += count;
        }
        between -= total * total / n;
        const double within = square - total * total / n - between;
        if (n <= sp_ || !(within > 1e-14 * square)) return kNaN;
        const double f = between / (sp_ - 1) / (within / (n - sp_));
        p = st::math::f_sf(f, sp_ - 1, n - sp_);
        return f;
    }

    void run_tests(const Vec& si, X11Tests& t) const {
        t.f_stable = stable_f(si, first_obs_, last_obs_, t.p_stable);
        // Kruskal-Wallis (kwtest.f), ties by order of time
        std::vector<int> order;
        for (int i = first_obs_; i <= last_obs_; ++i) order.push_back(i);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return si[at(a)] < si[at(b)]; });
        Vec ranks(at(sp_), 0.0), counts(at(sp_), 0.0);
        for (size_t r = 0; r < order.size(); ++r) {
            ranks[at(order[r] % sp_)] += static_cast<double>(r + 1);
            counts[at(order[r] % sp_)] += 1.0;
        }
        const double n = static_cast<double>(order.size());
        double ck = 0.0;
        for (int i = 0; i < sp_; ++i) ck += ranks[at(i)] * ranks[at(i)] / counts[at(i)];
        t.kruskal_wallis = 12.0 * ck / (n * (n + 1.0)) - 3.0 * (n + 1.0);
        t.p_kw = st::math::chi2_sf(t.kruskal_wallis, sp_ - 1);
        // Moving seasonality (mstest.f): two-way analysis of variance of the complete years
        const int from = (first_obs_ + sp_ - 2) / sp_ * sp_ + 1, to = last_obs_ / sp_ * sp_;
        const int years = (to - from + 1) / sp_;
        if (years >= 2) {
            const auto v = [&](int y, int m) { return std::abs(si[at(from + y * sp_ + m)] - neutral()); };
            double mean = 0.0, total = 0.0, columns = 0.0, rows = 0.0;
            for (int y = 0; y < years; ++y) {
                for (int m = 0; m < sp_; ++m) mean += v(y, m) / (years * sp_);
            }
            for (int m = 0; m < sp_; ++m) {
                double c = 0.0;
                for (int y = 0; y < years; ++y) {
                    c += v(y, m) / years;
                    total += (v(y, m) - mean) * (v(y, m) - mean);
                }
                columns += (c - mean) * (c - mean) * years;
            }
            for (int y = 0; y < years; ++y) {
                double c = 0.0;
                for (int m = 0; m < sp_; ++m) c += v(y, m) / sp_;
                rows += (c - mean) * (c - mean) * sp_;
            }
            const int df = (sp_ - 1) * (years - 1);
            const double error = (total - columns - rows) / df;
            if (error > 1e-14 * total) {
                t.f_moving = rows / (years - 1) / error;
                t.p_moving = st::math::f_sf(t.f_moving, years - 1, df);
            }
        }
        // Combined test for identifiable seasonality (combft.f)
        if (std::isnan(t.f_stable) || std::isnan(t.f_moving)) return;
        const double t1 = t.f_stable * 9.0 >= 7.0 ? 7.0 / t.f_stable : 9.0;
        const double t2 = t.f_stable > 0.0 ? std::min(9.0, 3.0 * t.f_moving / t.f_stable) : 9.0;
        t.m7 = std::sqrt((t1 + t2) / 2.0);
        if (t.p_stable >= 0.001 || (t.p_moving <= 0.05 && (t1 + t2) / 2.0 >= 1.0)) t.combined = 2;
        else t.combined = t1 < 1.0 && t.p_kw <= 0.001 && t2 < 1.0 ? 0 : 1;
    }

    const X11Input& in_;
    const st::core::JobContext& job_;
    int sp_;
    bool mult_{true};
    int first_{1}, last_{1}, first_obs_{1}, last_obs_{1};
    int part_{0};
    int filter_{0}, used_filter_{0};
    int henderson_{0};
    double tic_{3.5}, ic_ratio_{kNaN};
    Vec base_, work_, trend_, season_, si_, adjusted_, irregular_, extreme_, weight_;
};

// ---- Monitoring statistics ------------------------------------------------------------------

// Average absolute change over k periods, in percent for a multiplicative adjustment (sumry.f)
Vec average_changes(const Vec& x, int sp, bool mult) {
    Vec out(at(sp), kNaN);
    for (int k = 1; k <= sp && k < static_cast<int>(x.size()); ++k) {
        double sum = 0.0;
        for (size_t i = 0; i + at(k) < x.size(); ++i) {
            const double c = x[i + at(k)] - x[i];
            sum += std::abs(mult ? 100.0 * c / x[i] : c);
        }
        out[at(k - 1)] = sum / static_cast<double>(x.size() - at(k));
    }
    return out;
}

// vars.f: sum of squares of the logarithms or values, around their mean or around zero
double sum_of_squares(const Vec& x, bool centred, bool mult) {
    const auto v = [&](double a) { return mult ? std::log(a) : a; };
    double mean = 0.0, sum = 0.0;
    if (centred) {
        for (double a : x) mean += v(a) / static_cast<double>(x.size());
    }
    for (double a : x) sum += (v(a) - mean) * (v(a) - mean);
    return sum;
}

double average_duration(const Vec& x) {  // avedur.f
    double runs = 1.0;
    int direction = 0;
    for (size_t i = 0; i + 1 < x.size(); ++i) {
        const int d = x[i + 1] > x[i] ? 1 : x[i + 1] < x[i] ? -1 : 0;
        if (d == 0) continue;
        if (direction != 0 && d != direction) runs += 1.0;
        direction = d;
    }
    return static_cast<double>(x.size() - 1) / runs;
}

}  // namespace

st::core::Result<X11Result> run_x11(const X11Input& in, const st::core::JobContext& job) {
    if (in.last - in.first + 1 < 3 * in.sp) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "The X-11 adjustment needs at least three years of data.");
    }
    if (std::any_of(in.y.begin(), in.y.end(), [](double v) { return !std::isfinite(v); })) {
        return st::core::make_error(st::core::ErrorCode::ConvergenceFailed,
                                    "The forecasts of the regARIMA model leave the range of the transformation; use another one.");
    }
    if (static_cast<int>(in.y.size()) < in.henderson) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "The Henderson filter is longer than the series with its forecasts and backcasts.");
    }
    if (in.mode == X11Mode::Multiplicative && !(*std::min_element(in.y.begin(), in.y.end()) > 0.0)) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "A multiplicative X-11 adjustment needs positive values, forecasts included.");
    }
    return X11(in, job).run();
}

Quality quality_statistics(const QualityInput& in, const X11Result& x11) {
    Quality out;
    out.m.fill(kNaN);
    const bool mult = in.mode == X11Mode::Multiplicative;
    const int sp = in.sp;
    const size_t n = in.original.size();
    const double neutral = mult ? 1.0 : 0.0;
    const auto divide = [&](double a, double b) { return mult ? a / b : a - b; };

    Vec modified(n), irregular(n);  // E1 and E3 without prior effects
    for (size_t i = 0; i < n; ++i) {
        const bool full = in.weights[i] > 0.0;
        modified[i] = full ? in.original[i] : divide(in.original[i], in.irregular[i]);
        irregular[i] = full ? in.irregular[i] : neutral;
        if (!in.additive.empty()) modified[i] = divide(modified[i], in.additive[i]);
    }
    // Relative contributions of the components to the variance of the changes
    const Vec i_bar = average_changes(irregular, sp, mult), c_bar = average_changes(in.trend, sp, mult),
              s_bar = average_changes(in.seasonal, sp, mult);
    const Vec p_bar = in.prior.empty() ? Vec(at(sp), 0.0) : average_changes(in.prior, sp, mult);
    const Vec d_bar = in.calendar.empty() ? Vec(at(sp), 0.0) : average_changes(in.calendar, sp, mult);
    const size_t quarter = at(sp / 4 - 1);
    const auto square = [](double v) { return v * v; };
    const double p3 = square(p_bar[quarter]);
    const double sum = square(i_bar[quarter]) + square(c_bar[quarter]) + square(s_bar[quarter]) + p3 + square(d_bar[quarter]);
    out.m[0] = square(i_bar[quarter]) / sum / (1.0 - p3 / sum) / 0.10;

    // Contributions to the stationary part
    double slope = 0.0;
    const double nn = static_cast<double>(n);
    for (size_t i = 0; i < n; ++i) {
        slope += (mult ? std::log(in.trend[i]) : in.trend[i]) * (2.0 * static_cast<double>(i) - (nn - 1.0));
    }
    slope *= 6.0 / (nn * (nn * nn - 1.0));
    Vec detrended(n), whole(n);
    for (size_t i = 0; i < n; ++i) {
        const double line = slope * (static_cast<double>(i) + 1.0);
        detrended[i] = divide(in.trend[i], mult ? std::exp(line) : line);
        whole[i] = divide(modified[i], mult ? std::exp(line) : line);
    }
    const double total = sum_of_squares(whole, true, mult) / 100.0;
    const double vi = sum_of_squares(irregular, false, mult) / total;
    const double vp = in.prior.empty() ? 0.0 : sum_of_squares(in.prior, true, mult) / total;
    out.m[1] = vi / std::abs(100.0 - vp) / 0.10;

    const double months = 12.0 / sp;
    out.ic_ratio = x11.ic_ratio;
    out.m[2] = (x11.ic_ratio * months - 1.0) / 2.0;
    const double adr = average_duration(in.irregular);
    out.m[3] = std::abs(3.0 * (nn - 1.0) / adr - 2.0 * nn + 1.0) / (std::sqrt(1.6 * nn - 2.9) * 2.577);

    out.i_bar = average_changes(in.irregular, sp, mult);
    out.c_bar = c_bar;
    out.s_bar = s_bar;
    Vec ratio(at(sp));
    for (int k = 0; k < sp; ++k) ratio[at(k)] = out.i_bar[at(k)] / c_bar[at(k)];
    int mcd = sp;
    while (mcd >= 1 && ratio[at(mcd - 1)] < 1.0) --mcd;
    mcd = std::min(mcd + 1, sp);
    out.mcd = mcd;
    double exact;
    if (mcd == 1) {
        exact = std::clamp(1.0 + (ratio[0] - 1.0) / (ratio[0] - ratio[1]), 0.5, 1.0);
        if (std::isnan(exact)) exact = 1.0;
    } else {
        const double drop = ratio[at(mcd - 2)] - ratio[at(mcd - 1)];
        exact = drop <= 0.0 && mcd == sp ? months * 15.5 : mcd + (ratio[at(mcd - 1)] - 1.0) / drop;
    }
    out.m[4] = (exact * months - 0.5) / 5.0;
    out.m[5] = std::abs(x11.msr - 4.0) / 2.5;
    out.m[6] = x11.tests.m7;

    const int years = static_cast<int>(n) / sp;
    if (years >= 6 && x11.seasonal_filter != "stable") {
        double sd = 0.0;
        for (double v : in.seasonal) sd += (v - neutral) * (v - neutral) / nn;
        sd = std::sqrt(sd);
        const auto z = [&](int i) { return (in.seasonal[at(i)] - neutral) / sd; };
        double all = 0.0, linear = 0.0, recent = 0.0, recent_linear = 0.0;
        int n_all = 0, n_recent = 0, n_line = 0;
        for (int i = 0; i < sp; ++i) {
            int k = i, steps = 0;
            for (int j = i + sp; j < static_cast<int>(n); j += sp) {
                all += std::abs(z(j) - z(j - sp));
                ++n_all;
                ++steps;
                k = j;
            }
            linear += std::abs(z(k) - z(i)) / steps;
            k -= 2 * sp;
            const int j = k - 3 * sp;
            if (j < 0) continue;
            recent_linear += std::abs(z(k) - z(j)) / 3.0;
            ++n_line;
            for (int l = j + sp; l <= k; l += sp) {
                recent += std::abs(z(l) - z(l - sp));
                ++n_recent;
            }
        }
        out.m[7] = 10.0 * all / n_all;
        out.m[8] = 10.0 * linear / sp;
        out.m[9] = n_recent > 0 ? 10.0 * recent / n_recent : 0.0;
        out.m[10] = n_line > 0 ? 10.0 * recent_linear / n_line : 0.0;
    }
    static constexpr double weights[] = {10, 11, 10, 8, 11, 10, 18, 7, 7, 4, 4};
    double q = 0.0, w = 0.0;
    const int computed = std::isnan(out.m[7]) ? 7 : 11;
    for (int i = 0; i < 11; ++i) {
        double v;
        if (i < computed) {
            out.m[at(i)] = std::isnan(out.m[at(i)]) ? kNaN : std::clamp(out.m[at(i)], 0.0, 3.0);
            if (out.m[at(i)] >= 1.0) ++out.n_failed;
            if (i == 5 && !x11.filter_3x5) continue;  // M6 only counts for the 3x5 filter
            v = out.m[at(i)];
        } else {
            v = out.m[i < 9 ? 6 : i == 9 ? 0 : 1];
        }
        q += v * weights[i];
        w += weights[i];
    }
    out.q = q / w;
    const double w2 = computed == 7 ? 15.0 : 11.0;
    out.q_without_m2 = (q - out.m[1] * w2) / (w - w2);
    return out;
}

}  // namespace st::proc::fl_detail::x13
