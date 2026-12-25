import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

file_path = Path(__file__).parent / "channel_to_lo.json"
with open(file_path, "r", encoding="utf-8") as file:
    CHANNEL_TO_LO = json.load(file)


def find_lo_configuration_spectroscopy(
    signals,
    available_channels,
    current_lo_settings=None,
    lo_range=500e6,
    if_margin=10e6,
    min_lo=1e9,
    lo_step=200e6,
):
    """
    Automatically assign fixed-frequency and swept-frequency signals
    to SG channels and find valid LO frequencies.

    Parameters
    ----------
    signals : dict
        Fixed-frequency signal:
            {
                "storage_dump": 3.2e9,
            }

        Swept-frequency signal:
            {
                "bs": {
                    "start": 1.0e9,
                    "stop": 1.7e9,
                },
            }

        Fixed and swept signals can be mixed.

    available_channels : list
        Channels available for assignment.

        Example:
            ["SG3", "SG4"]

    current_lo_settings : dict, optional
        Existing LO frequencies. Retained as an argument for
        compatibility, but not used for LO selection.

    lo_range : float
        Maximum absolute IF frequency. Default: 500 MHz.

    if_margin : float
        Safety margin from IF boundaries. Default: 10 MHz.

    min_lo : float
        Minimum allowed LO frequency. Default: 1 GHz.

    lo_step : float
        Required LO frequency spacing. Default: 200 MHz.

    Returns
    -------
    dict
        {
            "channel_assignments": {...},
            "lo_frequencies": {...},
            "if_frequencies": {...},
        }

    Raises
    ------
    ValueError
        If no valid configuration exists.
    """

    if not signals:
        raise ValueError("No signals provided.")

    if not available_channels:
        raise ValueError("No available channels provided.")

    if len(set(available_channels)) != len(available_channels):
        raise ValueError("Duplicate channels provided.")

    if lo_range <= 0 or lo_step <= 0:
        raise ValueError("lo_range and lo_step must be positive.")

    if if_margin < 0 or if_margin >= lo_range:
        raise ValueError("if_margin must be >= 0 and < lo_range.")

    for channel in available_channels:
        if channel not in CHANNEL_TO_LO:
            raise ValueError(f"Unknown channel: {channel}")

    effective_range = lo_range - if_margin

    # Normalize signals into frequency intervals.
    signal_intervals = {}

    for signal, value in signals.items():

        if isinstance(value, dict):

            if "start" not in value or "stop" not in value:
                raise ValueError(f"Swept signal {signal} needs start and stop.")

            start = float(value["start"])
            stop = float(value["stop"])

            if not math.isfinite(start) or not math.isfinite(stop):
                raise ValueError(f"Invalid sweep frequencies for {signal}.")

            low = min(start, stop)
            high = max(start, stop)

            signal_intervals[signal] = {
                "low": low,
                "high": high,
                "swept": True,
            }

        else:

            frequency = float(value)

            if not math.isfinite(frequency):
                raise ValueError(f"Invalid frequency for {signal}.")

            signal_intervals[signal] = {
                "low": frequency,
                "high": frequency,
                "swept": False,
            }

    signal_names = list(signals)

    best_solution = None
    best_score = None

    # Try every possible signal-to-channel assignment.
    for channel_choice in product(
        available_channels,
        repeat=len(signal_names),
    ):

        assignments = dict(zip(signal_names, channel_choice))

        # Group signals by their shared LO.
        grouped = defaultdict(list)

        for signal, channel in assignments.items():
            lo_name = CHANNEL_TO_LO[channel]
            grouped[lo_name].append(signal)

        lo_frequencies = {}
        if_frequencies = {}

        valid = True
        total_center_distance = 0.0

        for lo_name, lo_signals in grouped.items():

            intervals = [signal_intervals[s] for s in lo_signals]

            # Calculate the intersection of all allowed LO intervals.
            lower = max(
                min_lo,
                max(interval["high"] - effective_range for interval in intervals),
            )

            upper = min(interval["low"] + effective_range for interval in intervals)

            if lower > upper:
                valid = False
                break

            # Find LO frequencies on the required grid.
            tolerance = 1e-7

            k_min = math.ceil((lower - tolerance) / lo_step)

            k_max = math.floor((upper + tolerance) / lo_step)

            if k_min > k_max:
                valid = False
                break

            valid_los = [k * lo_step for k in range(k_min, k_max + 1)]

            # Choose the LO closest to the center of the
            # allowed interval, independently of previous settings.
            center = (lower + upper) / 2

            new_lo = min(
                valid_los,
                key=lambda x: abs(x - center),
            )

            lo_frequencies[lo_name] = new_lo

            total_center_distance += abs(new_lo - center)

            # Calculate IF frequencies.
            for signal in lo_signals:

                interval = signal_intervals[signal]

                if interval["swept"]:

                    if_frequencies[signal] = {
                        "start": signals[signal]["start"] - new_lo,
                        "stop": signals[signal]["stop"] - new_lo,
                    }

                else:

                    if_frequencies[signal] = signals[signal] - new_lo

        if not valid:
            continue

        # Optimization priority:
        # 1. Minimize the number of distinct LOs.
        # 2. Choose LO frequencies closest to their interval centers.
        score = (
            len(lo_frequencies),
            total_center_distance,
        )

        if best_score is None or score < best_score:

            best_score = score

            best_solution = {
                "channel_assignments": assignments.copy(),
                "lo_frequencies": lo_frequencies.copy(),
                "if_frequencies": if_frequencies.copy(),
            }

    if best_solution is None:

        raise ValueError(
            "No valid LO configuration found.\n"
            f"Signals: {signals}\n"
            f"Available channels: {available_channels}\n"
            f"Allowed IF range: +/- "
            f"{effective_range / 1e6:.1f} MHz\n"
            f"Minimum LO: {min_lo / 1e9:.3f} GHz\n"
            f"LO frequency step: {lo_step / 1e6:.1f} MHz"
        )

    return best_solution
