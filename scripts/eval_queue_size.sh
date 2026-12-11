# Compute the queue size used by both the batch wrapper and the eval actor.
eval_queue_packets() {
    local trace="${1%.down}"
    local delay_ms="$2"
    local bdp_multiplier="$3"
    local bandwidth_mbps=30

    if [[ $trace =~ ^wired([0-9]+(\.[0-9]+)?) ]]; then
        bandwidth_mbps=${BASH_REMATCH[1]}
    elif [[ $trace == bump* || $trace == sawtooth* || $trace == mountain* ]] &&
         [[ $trace =~ ([0-9]+)$ ]]; then
        bandwidth_mbps=${BASH_REMATCH[1]}
    fi

    awk -v bw="$bandwidth_mbps" -v delay="$delay_ms" -v multiplier="$bdp_multiplier" \
        'BEGIN { print int(multiplier * (2 * bw * delay / 12)) }'
}
