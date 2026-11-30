"""Copy of snail_t1 with an optional BS pump on during the T1 delay (11/30).
The pump shares SG4 and its LO with the map swap, so only pumps within ~1 GHz of 0.76 GHz fit: A1, A2, B1, B2, B3.
"""
from laboneq.simple import (
    AcquisitionType,
    AveragingMode,
    Experiment,
    ExperimentSignal,
    LinearSweepParameter,
)

from .calib_settings import create_default_map_and_calibration
from .laboneq_helper import default_signal_map_and_calibration
from .load_qubit_params import load_qubit_params


def snail_t1_heated(
    device_setup,
    serial_num,
    qubit_params_file_path,
    exp_id="snail_t1_heated",
    average_exponent=5,
    time_swp=LinearSweepParameter(uid="time_swp", start=0, stop=200e-6, count=101),
    acquisition_type=AcquisitionType.INTEGRATION,
    rotate_ro=False,
    thresholds=None,
    chunk_count=1,
    averaging_mode=AveragingMode.CYCLIC,
    pump_alice_or_bob=None,  # BS pump on during the T1 delay, e.g. "alice"
    pump_mode=None,  # storage mode of that BS, e.g. 1. None = no pump (same as snail_t1)
):
    qubit_params_module = load_qubit_params(qubit_params_file_path)
    lo_settings = qubit_params_module.create_lo_settings(serial_num)
    qubit_parameters = qubit_params_module.__dict__["qubit_parameters"]
    readout_pulse = qubit_params_module.readout_pulse
    kernels = qubit_params_module.acquire_kernel
    snail_X180 = qubit_params_module.snail_01_X180
    bs = qubit_params_module.bs_transmon_snail_eg_ge
    snail_freq = qubit_parameters["q0"]["snail_01_freq"]
    bs_freq = qubit_parameters["q0"]["bs_transmon_snail_eg_ge_freq"]

    for freq, lo_name in zip([snail_freq, bs_freq], ["SG2_LO", "SG4_LO"]):
        lo_settings["q0"][serial_num][lo_name] = max(1e9, round(freq / 200e6) * 200e6)
    lo_snail = lo_settings["q0"][serial_num]["SG2_LO"]
    lo_bs = lo_settings["q0"][serial_num]["SG4_LO"]

    # the BS pump shares SG4 (and its LO) with the transmon-SNAIL map swap
    if pump_mode is not None:
        pump = qubit_params_module.sb_pulses[pump_alice_or_bob][f"bs{pump_mode}"]
        pump_freq = qubit_parameters["q0"][f"bs_{pump_alice_or_bob}_freqs"][pump_mode]
        pump_range = qubit_parameters["q0"][f"bs_{pump_alice_or_bob}_dBm_ranges"][pump_mode]
        if pump_range != qubit_parameters["q0"]["bs_transmon_snail_eg_ge_dBm_range"]:
            raise ValueError("pump and map swap dBm ranges differ, but they share SG4")
        lo_bs = max(1e9, round((pump_freq + bs_freq) / 2 / 200e6) * 200e6)
        if abs(pump_freq - lo_bs) > 0.5e9 or abs(bs_freq - lo_bs) > 0.5e9:
            raise ValueError(f"pump ({pump_freq/1e9:.3f} GHz) and map swap ({bs_freq/1e9:.3f} GHz) don't fit around one SG4 LO")
        lo_settings["q0"][serial_num]["SG4_LO"] = lo_bs

    exp = Experiment(
        uid=exp_id,
        signals=[
            ExperimentSignal("snail_drive"),
            ExperimentSignal("bs"),
            *([ExperimentSignal("bs_pump")] if pump_mode is not None else []),
            ExperimentSignal("measure"),
            ExperimentSignal("acquire"),
        ],
    )

    with exp.acquire_loop_rt(
        uid="shots",
        count=pow(2, average_exponent),
        acquisition_type=acquisition_type,
        averaging_mode=AveragingMode(averaging_mode),
    ):
        with exp.sweep(
            uid="time_sweep",
            parameter=time_swp,
            reset_oscillator_phase=True,
            chunk_count=chunk_count,
        ):
            with exp.section(uid="snail_excitation"):
                exp.play(signal="snail_drive", pulse=snail_X180)
                if pump_mode is None:  # with the pump, the delay is the pump pulse below
                    exp.delay(signal="snail_drive", time=time_swp)

            # BS pump on for the whole delay
            if pump_mode is not None:
                with exp.section(uid="pump", play_after="snail_excitation"):
                    exp.delay(signal="bs_pump", time=16e-9)  # gap: LabOne Q errors ("Overlapping HW oscillators") if pulses on one channel meet off the 8 ns grid
                    exp.play(signal="bs_pump", pulse=pump, length=time_swp)

            with exp.section(uid="map", play_after="pump" if pump_mode is not None else "snail_excitation"):
                if pump_mode is not None:
                    exp.delay(signal="bs", time=16e-9)  # same gap, for pump lengths that aren't multiples of 8 ns
                exp.play(signal="bs", pulse=bs)

            with exp.section(uid="readout", play_after="map"):
                exp.measure(
                    measure_signal="measure",
                    measure_pulse=readout_pulse,
                    acquire_signal="acquire",
                    integration_kernel=kernels,
                    handle="ac_0",
                    reset_delay=5 * qubit_parameters["q0"]["snail_01_t1"],
                    acquire_delay=qubit_parameters["q0"]["acquire_delay"],
                )

    sig_freq_map = create_default_map_and_calibration(
        exp,
        serial_num,
        qubit_parameters,
        lo_settings,
        rotate_ro=rotate_ro,
        thresholds=thresholds,
    )
    sig_freq_map[serial_num]["SG3"]["snail_drive"] = {
        "frequency": snail_freq - lo_snail,
        "range": qubit_parameters["q0"]["snail_01_dBm_range"],
    }
    sig_freq_map[serial_num]["SG4"]["bs"] = {
        "frequency": bs_freq - lo_bs,
        "range": qubit_parameters["q0"]["bs_transmon_snail_eg_ge_dBm_range"],
    }
  
    if pump_mode is not None:
        sig_freq_map[serial_num]["SG4"]["bs_pump"] = {"frequency": pump_freq - lo_bs, "range": pump_range}
    exp_calibration, map_q0 = default_signal_map_and_calibration(
        sig_freq_map,
        {
            "device_setup": device_setup,
            "lo_settings": lo_settings,
            "qubit_parameters": qubit_parameters,
        },
    )
    exp.set_calibration(exp_calibration)
    exp.set_signal_map(map_q0)

    return exp, lo_snail
