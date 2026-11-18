#ifndef CCBENCH_FEATURES_H
#define CCBENCH_FEATURES_H

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>

namespace ccbench {

using Clock = std::chrono::steady_clock;
using Features = std::array<double, 68>;

struct TcpSample {
    uint32_t srtt_us;
    uint32_t rttvar_us;
    uint32_t rto_us;
    uint32_t ato_us;
    uint64_t pacing_bytes_per_second;
    uint64_t delivery_bytes_per_second;
    uint32_t ssthresh;
    uint8_t congestion_state;
    uint32_t min_rtt_us;
    uint32_t unacked;
    uint32_t lost;
    uint32_t mss;
    uint32_t cwnd;
};

// Returns false and sets errno if TCP_INFO lacks the required fields.
bool read_tcp_sample(int socket_fd, TcpSample &sample);

class FeatureHistory {
public:
    // ccBench columns 0–63, 65–67, and 76, in that order.
    Features update(const TcpSample &sample, Clock::time_point now,
                    Clock::time_point trace_start, double bandwidth_mbps);

private:
    class RollingWindow {
    public:
        explicit RollingWindow(std::size_t size) : size_(size) {}

        void add(double value);
        bool empty() const { return samples_.empty(); }
        double get_avg() const;
        double get_min() const;
        double get_max() const;

    private:
        std::size_t size_;
        std::deque<double> samples_;
    };

    static constexpr std::size_t SHORT_WIN = 10;
    static constexpr std::size_t MID_WIN = 200;
    static constexpr std::size_t LONG_WIN = 1000;

    RollingWindow rtt_s{SHORT_WIN}, rtt_m{MID_WIN}, rtt_l{LONG_WIN};
    RollingWindow thr_s{SHORT_WIN}, thr_m{MID_WIN}, thr_l{LONG_WIN};
    RollingWindow rtt_rate_s{SHORT_WIN}, rtt_rate_m{MID_WIN}, rtt_rate_l{LONG_WIN};
    RollingWindow rtt_var_s{SHORT_WIN}, rtt_var_m{MID_WIN}, rtt_var_l{LONG_WIN};
    RollingWindow inflight_s{SHORT_WIN}, inflight_m{MID_WIN}, inflight_l{LONG_WIN};
    RollingWindow lost_s{SHORT_WIN}, lost_m{MID_WIN}, lost_l{LONG_WIN};

    struct LossInterval {
        double bytes;
        double elapsed_us;
    };

    std::deque<LossInterval> loss_intervals_;
    Clock::time_point previous_time_{};
    uint32_t previous_lost_ = 0;
    uint32_t previous_cwnd_ = 0;
};

}  // namespace ccbench

#endif
