// Fast multi-threaded 3-state-per-phoneme diagonal-Gaussian HMM forced aligner.
// Trains with Baum-Welch (Forward-Backward EM) and decodes with Viterbi.
//
// Binary input format (align_in.bin):
//   int32 n_phones (e.g. 42, where 0 = silence)
//   int32 feat_dim (e.g. 39)
//   int32 n_utts
//   int32 n_iters
//   For each utterance u:
//     int32 T (number of frames)
//     int32 L (number of phoneme tokens in sequence, e.g. [0, p1, p2, ..., 0])
//     int32 tokens[L]          (values in 0..n_phones-1; token < 0 means optional short pause = -(0+1) = -1)
//     float32 feats[T * D]
//
// Binary output format (align_out.bin):
//   int32 n_utts
//   For each utterance u:
//     int32 L
//     int32 starts[L]   (start frame, or -1 if optional pause skipped)
//     int32 ends[L]     (exclusive end frame, or -1 if skipped)
//     float32 log_lik

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>
#include <omp.h>

static constexpr float NEG_INF = -1e30f;

struct Utterance {
    int32_t T;
    int32_t L;
    std::vector<int32_t> tokens; // >= 0: mandatory phone (3 states); -1: optional 1-state silence (uses state 1 of phone 0)
    std::vector<float> feats;    // T * D
    // Flattened state sequence for this utterance:
    std::vector<int32_t> states;      // global state id per position s in 0..S-1
    std::vector<int32_t> token_of_s;  // which token index [0..L-1]
    std::vector<uint8_t> is_opt;      // 1 if this single state can be skipped
};

static inline float logaddexp(float a, float b) {
    if (a <= NEG_INF * 0.5f) return b;
    if (b <= NEG_INF * 0.5f) return a;
    if (a < b) std::swap(a, b);
    return a + std::log1p(std::exp(b - a));
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: aligner <in.bin> <out.bin>\n";
        return 1;
    }
    std::ifstream fin(argv[1], std::ios::binary);
    if (!fin) {
        std::cerr << "Cannot open input file\n";
        return 1;
    }

    int32_t n_phones = 0, D = 0, n_utts = 0, n_iters = 0;
    fin.read(reinterpret_cast<char*>(&n_phones), 4);
    fin.read(reinterpret_cast<char*>(&D), 4);
    fin.read(reinterpret_cast<char*>(&n_utts), 4);
    fin.read(reinterpret_cast<char*>(&n_iters), 4);

    const int32_t n_states = n_phones * 3;
    std::vector<Utterance> utts(n_utts);
    int64_t total_frames = 0;

    for (int32_t u = 0; u < n_utts; ++u) {
        auto& ut = utts[u];
        fin.read(reinterpret_cast<char*>(&ut.T), 4);
        fin.read(reinterpret_cast<char*>(&ut.L), 4);
        ut.tokens.resize(ut.L);
        fin.read(reinterpret_cast<char*>(ut.tokens.data()), ut.L * 4);
        ut.feats.resize(static_cast<size_t>(ut.T) * D);
        fin.read(reinterpret_cast<char*>(ut.feats.data()), static_cast<size_t>(ut.T) * D * 4);
        total_frames += ut.T;

        for (int32_t k = 0; k < ut.L; ++k) {
            int32_t tok = ut.tokens[k];
            if (tok < 0) {
                // Optional short pause: 1 state (middle state of silence = state 1)
                ut.states.push_back(1);
                ut.token_of_s.push_back(k);
                ut.is_opt.push_back(1);
            } else {
                for (int j = 0; j < 3; ++j) {
                    ut.states.push_back(tok * 3 + j);
                    ut.token_of_s.push_back(k);
                    ut.is_opt.push_back(0);
                }
            }
        }
    }
    fin.close();

    std::cout << "Loaded " << n_utts << " utts, " << total_frames << " frames, "
              << n_phones << " phones (" << n_states << " states), dim=" << D << "\n";

    // Model parameters: mean[n_states * D], var[n_states * D], inv_var, const_term
    std::vector<double> mean(n_states * D, 0.0);
    std::vector<double> var(n_states * D, 1.0);
    std::vector<double> global_mean(D, 0.0), global_var(D, 0.0);

    // Compute global mean & variance
    for (int32_t u = 0; u < n_utts; ++u) {
        const auto& f = utts[u].feats;
        for (int32_t t = 0; t < utts[u].T; ++t) {
            for (int32_t d = 0; d < D; ++d) {
                double v = f[static_cast<size_t>(t) * D + d];
                global_mean[d] += v;
                global_var[d] += v * v;
            }
        }
    }
    for (int32_t d = 0; d < D; ++d) {
        global_mean[d] /= total_frames;
        global_var[d] = std::max(1e-3, global_var[d] / total_frames - global_mean[d] * global_mean[d]);
    }

    // Uniform initialization using mandatory states (skipping optional pauses initially)
    std::vector<double> init_sum(n_states * D, 0.0);
    std::vector<double> init_sq(n_states * D, 0.0);
    std::vector<double> init_cnt(n_states, 0.0);

    for (int32_t u = 0; u < n_utts; ++u) {
        const auto& ut = utts[u];
        std::vector<int32_t> mand_states;
        for (size_t s = 0; s < ut.states.size(); ++s) {
            if (!ut.is_opt[s]) mand_states.push_back(ut.states[s]);
        }
        int32_t M = static_cast<int32_t>(mand_states.size());
        if (M == 0 || ut.T < M) continue;
        // Assign first 12 and last 12 frames to leading/trailing silence if available
        int32_t sil_lead = std::min(12, ut.T / 8);
        int32_t sil_trail = std::min(12, ut.T / 8);
        int32_t speech_start = (ut.tokens.front() == 0) ? sil_lead : 0;
        int32_t speech_end = (ut.tokens.back() == 0) ? (ut.T - sil_trail) : ut.T;
        if (speech_end <= speech_start + M) {
            speech_start = 0;
            speech_end = ut.T;
        }
        int32_t m_start = (ut.tokens.front() == 0 && speech_start > 0) ? 3 : 0;
        int32_t m_end = (ut.tokens.back() == 0 && speech_end < ut.T) ? (M - 3) : M;

        for (int32_t t = 0; t < ut.T; ++t) {
            int32_t gstate = 0;
            if (t < speech_start) {
                gstate = std::min(2, (t * 3) / std::max(1, speech_start));
            } else if (t >= speech_end) {
                gstate = std::min(2, ((t - speech_end) * 3) / std::max(1, ut.T - speech_end));
            } else {
                int32_t idx = m_start + static_cast<int32_t>((static_cast<int64_t>(t - speech_start) * (m_end - m_start)) / std::max(1, speech_end - speech_start));
                idx = std::min(m_end - 1, std::max(m_start, idx));
                gstate = mand_states[idx];
            }
            init_cnt[gstate] += 1.0;
            const float* fv = &ut.feats[static_cast<size_t>(t) * D];
            for (int32_t d = 0; d < D; ++d) {
                double v = fv[d];
                init_sum[gstate * D + d] += v;
                init_sq[gstate * D + d] += v * v;
            }
        }
    }

    for (int32_t s = 0; s < n_states; ++s) {
        if (init_cnt[s] > 5.0) {
            for (int32_t d = 0; d < D; ++d) {
                double m = init_sum[s * D + d] / init_cnt[s];
                double v = init_sq[s * D + d] / init_cnt[s] - m * m;
                mean[s * D + d] = m;
                var[s * D + d] = std::max(0.05 * global_var[d], v);
            }
        } else {
            for (int32_t d = 0; d < D; ++d) {
                mean[s * D + d] = global_mean[d];
                var[s * D + d] = global_var[d];
            }
        }
    }

    // Transition log-probs: self-loop vs advance (fixed mild bias, skip optional pause preferred slightly)
    const float LOG_SELF = std::log(0.65f);
    const float LOG_NEXT = std::log(0.35f);
    const float LOG_SKIP_OPT = std::log(0.60f);   // skip optional pause
    const float LOG_ENTER_OPT = std::log(0.40f);  // enter optional pause

    std::vector<float> mean_f(n_states * D), inv_var_f(n_states * D), norm_c(n_states);

    auto prep_gauss = [&]() {
        const float log2pi = std::log(2.0f * 3.14159265358979323846f);
        for (int32_t s = 0; s < n_states; ++s) {
            double c = 0.0;
            for (int32_t d = 0; d < D; ++d) {
                double v = var[s * D + d];
                mean_f[s * D + d] = static_cast<float>(mean[s * D + d]);
                inv_var_f[s * D + d] = static_cast<float>(1.0 / v);
                c += std::log(v) + log2pi;
            }
            norm_c[s] = static_cast<float>(-0.5 * c);
        }
    };

    for (int32_t iter = 0; iter < n_iters; ++iter) {
        prep_gauss();

        int n_threads = omp_get_max_threads();
        std::vector<std::vector<double>> t_sum(n_threads, std::vector<double>(n_states * D, 0.0));
        std::vector<std::vector<double>> t_sq(n_threads, std::vector<double>(n_states * D, 0.0));
        std::vector<std::vector<double>> t_cnt(n_threads, std::vector<double>(n_states, 0.0));
        double total_ll = 0.0;
        int32_t used_utts = 0;

        #pragma omp parallel for schedule(dynamic, 4) reduction(+:total_ll, used_utts)
        for (int32_t u = 0; u < n_utts; ++u) {
            int tid = omp_get_thread_num();
            const auto& ut = utts[u];
            const int32_t T = ut.T;
            const int32_t S = static_cast<int32_t>(ut.states.size());
            if (T < 10 || S == 0) continue;

            // Collect unique global states used in this utterance
            std::vector<int32_t> uniq_map(n_states, -1);
            std::vector<int32_t> uniq_states;
            for (int32_t s = 0; s < S; ++s) {
                int32_t gs = ut.states[s];
                if (uniq_map[gs] < 0) {
                    uniq_map[gs] = static_cast<int32_t>(uniq_states.size());
                    uniq_states.push_back(gs);
                }
            }
            const int32_t U = static_cast<int32_t>(uniq_states.size());

            // Precompute emission log-likelihoods [T, U]
            std::vector<float> emit(static_cast<size_t>(T) * U);
            for (int32_t t = 0; t < T; ++t) {
                const float* fv = &ut.feats[static_cast<size_t>(t) * D];
                float* ev = &emit[static_cast<size_t>(t) * U];
                for (int32_t ui = 0; ui < U; ++ui) {
                    int32_t gs = uniq_states[ui];
                    const float* mf = &mean_f[gs * D];
                    const float* iv = &inv_var_f[gs * D];
                    float sum = 0.0f;
                    for (int32_t d = 0; d < D; ++d) {
                        float diff = fv[d] - mf[d];
                        sum += diff * diff * iv[d];
                    }
                    ev[ui] = norm_c[gs] - 0.5f * sum;
                }
            }

            std::vector<int32_t> s_to_u(S);
            for (int32_t s = 0; s < S; ++s) s_to_u[s] = uniq_map[ut.states[s]];

            // Forward pass: alpha[T * S]
            std::vector<float> alpha(static_cast<size_t>(T) * S, NEG_INF);
            alpha[0] = emit[s_to_u[0]];
            for (int32_t t = 1; t < T; ++t) {
                const float* prev = &alpha[static_cast<size_t>(t - 1) * S];
                float* cur = &alpha[static_cast<size_t>(t) * S];
                const float* ev = &emit[static_cast<size_t>(t) * U];
                for (int32_t s = 0; s < S; ++s) {
                    float acc = prev[s] + LOG_SELF;
                    if (s >= 1) {
                        if (ut.is_opt[s]) {
                            acc = logaddexp(acc, prev[s - 1] + LOG_NEXT + LOG_ENTER_OPT);
                        } else if (ut.is_opt[s - 1]) {
                            // Came from optional pause OR skipped optional pause from s-2
                            acc = logaddexp(acc, prev[s - 1] + LOG_NEXT);
                            if (s >= 2) {
                                acc = logaddexp(acc, prev[s - 2] + LOG_NEXT + LOG_SKIP_OPT);
                            }
                        } else {
                            acc = logaddexp(acc, prev[s - 1] + LOG_NEXT);
                        }
                    }
                    cur[s] = acc + ev[s_to_u[s]];
                }
            }

            float ll = alpha[static_cast<size_t>(T - 1) * S + (S - 1)];
            if (!std::isfinite(ll) || ll < NEG_INF * 0.1f) continue;

            // Backward pass: only need current and next row!
            std::vector<float> beta_next(S, NEG_INF), beta_cur(S, NEG_INF);
            beta_next[S - 1] = 0.0f;

            auto& sum_acc = t_sum[tid];
            auto& sq_acc = t_sq[tid];
            auto& cnt_acc = t_cnt[tid];

            auto accum_frame = [&](int32_t t, const std::vector<float>& beta) {
                const float* av = &alpha[static_cast<size_t>(t) * S];
                const float* fv = &ut.feats[static_cast<size_t>(t) * D];
                for (int32_t s = 0; s < S; ++s) {
                    float lg = av[s] + beta[s] - ll;
                    if (lg > -18.0f) {
                        double g = std::exp(static_cast<double>(lg));
                        int32_t gs = ut.states[s];
                        cnt_acc[gs] += g;
                        double* sm = &sum_acc[gs * D];
                        double* sq = &sq_acc[gs * D];
                        for (int32_t d = 0; d < D; ++d) {
                            double v = fv[d];
                            sm[d] += g * v;
                            sq[d] += g * v * v;
                        }
                    }
                }
            };

            accum_frame(T - 1, beta_next);

            for (int32_t t = T - 2; t >= 0; --t) {
                const float* ev_next = &emit[static_cast<size_t>(t + 1) * U];
                for (int32_t s = 0; s < S; ++s) {
                    float acc = LOG_SELF + ev_next[s_to_u[s]] + beta_next[s];
                    if (s + 1 < S) {
                        if (ut.is_opt[s + 1]) {
                            acc = logaddexp(acc, LOG_NEXT + LOG_ENTER_OPT + ev_next[s_to_u[s + 1]] + beta_next[s + 1]);
                            if (s + 2 < S) {
                                acc = logaddexp(acc, LOG_NEXT + LOG_SKIP_OPT + ev_next[s_to_u[s + 2]] + beta_next[s + 2]);
                            }
                        } else {
                            acc = logaddexp(acc, LOG_NEXT + ev_next[s_to_u[s + 1]] + beta_next[s + 1]);
                        }
                    }
                    beta_cur[s] = acc;
                }
                accum_frame(t, beta_cur);
                std::swap(beta_next, beta_cur);
            }

            total_ll += static_cast<double>(ll);
            used_utts += 1;
        }

        // M-step
        std::vector<double> sum_all(n_states * D, 0.0), sq_all(n_states * D, 0.0), cnt_all(n_states, 0.0);
        for (int t = 0; t < n_threads; ++t) {
            for (int32_t s = 0; s < n_states; ++s) {
                cnt_all[s] += t_cnt[t][s];
                for (int32_t d = 0; d < D; ++d) {
                    sum_all[s * D + d] += t_sum[t][s * D + d];
                    sq_all[s * D + d] += t_sq[t][s * D + d];
                }
            }
        }
        for (int32_t s = 0; s < n_states; ++s) {
            if (cnt_all[s] > 10.0) {
                for (int32_t d = 0; d < D; ++d) {
                    double m = sum_all[s * D + d] / cnt_all[s];
                    double v = sq_all[s * D + d] / cnt_all[s] - m * m;
                    mean[s * D + d] = m;
                    var[s * D + d] = std::max(0.03 * global_var[d], v);
                }
            }
        }
        std::cout << "Iter " << (iter + 1) << "/" << n_iters
                  << " | used=" << used_utts
                  << " | avg_ll/frame=" << (total_ll / std::max<int64_t>(1, total_frames))
                  << std::endl;
    }

    // Final Viterbi forced alignment
    prep_gauss();
    std::vector<std::vector<int32_t>> out_starts(n_utts), out_ends(n_utts);
    std::vector<float> out_ll(n_utts, NEG_INF);

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t u = 0; u < n_utts; ++u) {
        const auto& ut = utts[u];
        const int32_t T = ut.T;
        const int32_t S = static_cast<int32_t>(ut.states.size());
        out_starts[u].assign(ut.L, -1);
        out_ends[u].assign(ut.L, -1);
        if (T < 10 || S == 0) continue;

        std::vector<int32_t> uniq_map(n_states, -1);
        std::vector<int32_t> uniq_states;
        for (int32_t s = 0; s < S; ++s) {
            int32_t gs = ut.states[s];
            if (uniq_map[gs] < 0) {
                uniq_map[gs] = static_cast<int32_t>(uniq_states.size());
                uniq_states.push_back(gs);
            }
        }
        const int32_t U = static_cast<int32_t>(uniq_states.size());
        std::vector<int32_t> s_to_u(S);
        for (int32_t s = 0; s < S; ++s) s_to_u[s] = uniq_map[ut.states[s]];

        std::vector<float> emit(static_cast<size_t>(T) * U);
        for (int32_t t = 0; t < T; ++t) {
            const float* fv = &ut.feats[static_cast<size_t>(t) * D];
            float* ev = &emit[static_cast<size_t>(t) * U];
            for (int32_t ui = 0; ui < U; ++ui) {
                int32_t gs = uniq_states[ui];
                const float* mf = &mean_f[gs * D];
                const float* iv = &inv_var_f[gs * D];
                float sum = 0.0f;
                for (int32_t d = 0; d < D; ++d) {
                    float diff = fv[d] - mf[d];
                    sum += diff * diff * iv[d];
                }
                ev[ui] = norm_c[gs] - 0.5f * sum;
            }
        }

        std::vector<float> dp_prev(S, NEG_INF), dp_cur(S, NEG_INF);
        std::vector<int32_t> bp(static_cast<size_t>(T) * S, -1);
        dp_prev[0] = emit[s_to_u[0]];

        for (int32_t t = 1; t < T; ++t) {
            const float* ev = &emit[static_cast<size_t>(t) * U];
            int32_t* bprow = &bp[static_cast<size_t>(t) * S];
            for (int32_t s = 0; s < S; ++s) {
                float best = dp_prev[s] + LOG_SELF;
                int32_t best_p = s;
                if (s >= 1) {
                    if (ut.is_opt[s]) {
                        float cand = dp_prev[s - 1] + LOG_NEXT + LOG_ENTER_OPT;
                        if (cand > best) { best = cand; best_p = s - 1; }
                    } else if (ut.is_opt[s - 1]) {
                        float c1 = dp_prev[s - 1] + LOG_NEXT;
                        if (c1 > best) { best = c1; best_p = s - 1; }
                        if (s >= 2) {
                            float c2 = dp_prev[s - 2] + LOG_NEXT + LOG_SKIP_OPT;
                            if (c2 > best) { best = c2; best_p = s - 2; }
                        }
                    } else {
                        float cand = dp_prev[s - 1] + LOG_NEXT;
                        if (cand > best) { best = cand; best_p = s - 1; }
                    }
                }
                dp_cur[s] = best + ev[s_to_u[s]];
                bprow[s] = best_p;
            }
            std::swap(dp_prev, dp_cur);
        }

        float best_ll = dp_prev[S - 1];
        if (!std::isfinite(best_ll) || best_ll < NEG_INF * 0.1f) continue;
        out_ll[u] = best_ll / T;

        std::vector<int32_t> path(T);
        int32_t cur = S - 1;
        for (int32_t t = T - 1; t >= 0; --t) {
            path[t] = cur;
            if (t > 0) cur = bp[static_cast<size_t>(t) * S + cur];
        }

        for (int32_t t = 0; t < T; ++t) {
            int32_t tok = ut.token_of_s[path[t]];
            if (out_starts[u][tok] < 0) out_starts[u][tok] = t;
            out_ends[u][tok] = t + 1;
        }
    }

    std::ofstream fout(argv[2], std::ios::binary);
    fout.write(reinterpret_cast<const char*>(&n_utts), 4);
    for (int32_t u = 0; u < n_utts; ++u) {
        int32_t L = utts[u].L;
        fout.write(reinterpret_cast<const char*>(&L), 4);
        fout.write(reinterpret_cast<const char*>(out_starts[u].data()), L * 4);
        fout.write(reinterpret_cast<const char*>(out_ends[u].data()), L * 4);
        fout.write(reinterpret_cast<const char*>(&out_ll[u]), 4);
    }
    fout.close();
    std::cout << "Wrote Viterbi alignments to " << argv[2] << "\n";
    return 0;
}
