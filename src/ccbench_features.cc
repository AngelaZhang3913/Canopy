#include "ccbench_features.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <linux/tcp.h>
#include <netinet/in.h>
#include <numeric>
#include <sys/socket.h>

namespace ccbench {

bool read_tcp_sample(int socket_fd, TcpSample &sample)
{
    // Use the kernel UAPI struct here. The server includes netinet/tcp.h,
    // whose tcp_info on older glibc lacks the extended Linux fields.
    struct tcp_info info{};
    socklen_t length = sizeof(info);
    if (getsockopt(socket_fd, IPPROTO_TCP, TCP_INFO, &info, &length) < 0)
        return false;
    if (length < offsetof(struct tcp_info, tcpi_delivery_rate) + sizeof(info.tcpi_delivery_rate)) {
        errno = EOPNOTSUPP;
        return false;
    }

    sample = {info.tcpi_rtt, info.tcpi_rttvar, info.tcpi_rto, info.tcpi_ato,
              info.tcpi_pacing_rate, info.tcpi_delivery_rate, info.tcpi_snd_ssthresh,
              info.tcpi_ca_state, info.tcpi_min_rtt, info.tcpi_unacked,
              info.tcpi_lost, info.tcpi_snd_mss, info.tcpi_snd_cwnd};
    return true;
}

void FeatureHistory::RollingWindow::add(double value)
{
    samples_.push_front(value);
    if (samples_.size() > size_)
        samples_.pop_back();
}

double FeatureHistory::RollingWindow::get_avg() const
{
    return std::accumulate(samples_.begin(), samples_.end(), 0.0) / samples_.size();
}

double FeatureHistory::RollingWindow::get_min() const
{
    return *std::min_element(samples_.begin(), samples_.end());
}

double FeatureHistory::RollingWindow::get_max() const
{
    return *std::max_element(samples_.begin(), samples_.end());
}

Features FeatureHistory::update(const TcpSample &sample, Clock::time_point now,
                                Clock::time_point trace_start, double bandwidth_mbps)
{
    const double srtt = sample.srtt_us / 100000.0;
    const double rttvar = sample.rttvar_us / 1000.0;
    // Convert bytes/s to Mbps, then apply the collector's factor of 100.
    const double delivery = sample.delivery_bytes_per_second / 12500000.0;
    const double inverse_rtt = sample.srtt_us ? double(sample.min_rtt_us) / sample.srtt_us : 0.0;
    const auto elapsed_us = rtt_s.empty() ? 0.0
        : std::chrono::duration<double, std::micro>(now - previous_time_).count();
    const double cwnd_change = previous_cwnd_ ? double(sample.cwnd) / previous_cwnd_ : 1.0;

    if (elapsed_us > 0.0) {
        // tcpi_lost can decrease as the sender recovers.
        const auto lost_packets = sample.lost - std::min(sample.lost, previous_lost_);
        loss_intervals_.push_back({double(lost_packets) * sample.mss, elapsed_us});
        if (loss_intervals_.size() > 100)
            loss_intervals_.pop_front();
    }
    previous_time_ = now;
    previous_lost_ = sample.lost;
    previous_cwnd_ = sample.cwnd;

    // Match the named windows in ccBench's sage_dataset.cc.
    rtt_s.add(srtt);
    rtt_m.add(srtt);
    rtt_l.add(srtt);

    rtt_rate_s.add(inverse_rtt);
    rtt_rate_m.add(inverse_rtt);
    rtt_rate_l.add(inverse_rtt);

    rtt_var_s.add(rttvar);
    rtt_var_m.add(rttvar);
    rtt_var_l.add(rttvar);

    thr_s.add(delivery);
    thr_m.add(delivery);
    thr_l.add(delivery);

    const double inflight = sample.unacked / 1000.0;
    inflight_s.add(inflight);
    inflight_m.add(inflight);
    inflight_l.add(inflight);

    const double lost = sample.lost / 100.0;
    lost_s.add(lost);
    lost_m.add(lost);
    lost_l.add(lost);

    double loss_bytes = 0.0;
    double loss_elapsed_us = 0.0;
    for (const auto &interval : loss_intervals_) {
        loss_bytes += interval.bytes;
        loss_elapsed_us += interval.elapsed_us;
    }
    const double time_over_min_rtt = sample.min_rtt_us ? elapsed_us / sample.min_rtt_us : 0.0;
    const double rolling_loss = loss_elapsed_us > 0.0 ? 8 * loss_bytes / loss_elapsed_us / 100.0 : 0.0;

    return {{
        // 0–9: trace context and direct TCP fields.
        std::chrono::duration<double>(now - trace_start).count(), bandwidth_mbps,
        srtt, rttvar, sample.rto_us / 100000.0, sample.ato_us / 100000.0,
        sample.pacing_bytes_per_second / 12500000.0, delivery,
        double(sample.ssthresh), double(sample.congestion_state),
        // 10–18: smoothed RTT.
        rtt_s.get_avg(), rtt_s.get_min(), rtt_s.get_max(),
        rtt_m.get_avg(), rtt_m.get_min(), rtt_m.get_max(),
        rtt_l.get_avg(), rtt_l.get_min(), rtt_l.get_max(),
        // 19–27: delivery rate.
        thr_s.get_avg(), thr_s.get_min(), thr_s.get_max(),
        thr_m.get_avg(), thr_m.get_min(), thr_m.get_max(),
        thr_l.get_avg(), thr_l.get_min(), thr_l.get_max(),
        // 28–36: minimum RTT divided by smoothed RTT.
        rtt_rate_s.get_avg(), rtt_rate_s.get_min(), rtt_rate_s.get_max(),
        rtt_rate_m.get_avg(), rtt_rate_m.get_min(), rtt_rate_m.get_max(),
        rtt_rate_l.get_avg(), rtt_rate_l.get_min(), rtt_rate_l.get_max(),
        // 37–45: RTT variation.
        rtt_var_s.get_avg(), rtt_var_s.get_min(), rtt_var_s.get_max(),
        rtt_var_m.get_avg(), rtt_var_m.get_min(), rtt_var_m.get_max(),
        rtt_var_l.get_avg(), rtt_var_l.get_min(), rtt_var_l.get_max(),
        // 46–54: unacked packets.
        inflight_s.get_avg(), inflight_s.get_min(), inflight_s.get_max(),
        inflight_m.get_avg(), inflight_m.get_min(), inflight_m.get_max(),
        inflight_l.get_avg(), inflight_l.get_min(), inflight_l.get_max(),
        // 55–63: lost packets.
        lost_s.get_avg(), lost_s.get_min(), lost_s.get_max(),
        lost_m.get_avg(), lost_m.get_min(), lost_m.get_max(),
        lost_l.get_avg(), lost_l.get_min(), lost_l.get_max(),
        // Retained ccBench columns 65, 66, 67, and 76.
        time_over_min_rtt, inverse_rtt, rolling_loss, cwnd_change,
    }};
}

}  // namespace ccbench
