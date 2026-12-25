import json
from pathlib import Path

from laboneq.simple import (
    AcquisitionType,
    Experiment,
    ExperimentSignal,
    LinearSweepParameter,
    pulse_library,
)

from .calib_settings import create_default_map_and_calibration
from .laboneq_helper import default_signal_map_and_calibration
from .lo_optimizer_spectroscopy import find_lo_configuration_spectroscopy
from .load_qubit_params import load_qubit_params

file_path = Path(__file__).parent / "channel_to_lo.json"
with open(file_path, "r", encoding="utf-8") as file:
    CHANNEL_TO_LO = json.load(file)


def snail_storage_beamsplitter_spectroscopy_ST(
    device_setup,
    serial_num,
    qubit_params_file_path,
    exp_id="spectroscopy",
    average_exponent=5,  # 2^n averages, n=average_exponent, maximum: n = 17. You can modify the code to average for any integer number if needed.
    freq_swp=LinearSweepParameter(
        uid="freq_swp_param", start=-700e6, stop=700e6, count=6
    ),
    dump_freq=None,
    dump_length=None,
    dump_range=None,
    dump_amplitude=None,
    acquisition_type=AcquisitionType.INTEGRATION,
    rotate_ro=False,
    thresholds=None,
    available_channels=["SG3", "SG4"],
    storage_mode=5,
):

    # Load device and config params
    qubit_params_module = load_qubit_params(qubit_params_file_path)
    lo_settings = qubit_params_module.create_lo_settings(serial_num)
    readout_pulse = qubit_params_module.readout_pulse
    qubit_parameters = qubit_params_module.__dict__["qubit_parameters"]
    kernels = qubit_params_module.acquire_kernel
    snail_transmon = qubit_params_module.bs_transmon_snail_eg_ge
    ge_X180 = qubit_params_module.ge_X180

    dump = qubit_params_module.snail_storage_bs_pulses[f"bs_snail_{storage_mode}"]
    storage_idx = storage_mode - 1
    if dump_freq is None:
        dump_freq = qubit_parameters["q0"]["bs_snail_freqs"][storage_idx]
    if dump_length is None:
        dump_length = dump.length
    if dump_amplitude is not None:
        dump.amplitude = 1
    if dump_range is None:
        dump_range = qubit_parameters["q0"]["bs_snail_dBm_ranges"][storage_idx]

    snail_transmon_freq = qubit_parameters["q0"]["bs_transmon_snail_eg_ge_freq"]
    snail_transmon_range = qubit_parameters["q0"]["bs_transmon_snail_eg_ge_dBm_range"]

    # lo handling using optimizer
    freqs = {
        "storage_dump": {"start": freq_swp.start, "stop": freq_swp.stop},
        "bs": snail_transmon_freq,
    }

    lo_config = find_lo_configuration_spectroscopy(
        signals=freqs,
        available_channels=available_channels,
        current_lo_settings=lo_settings["q0"][serial_num],
    )
    channel_assignments = lo_config["channel_assignments"]
    lo_frequencies = lo_config["lo_frequencies"]
    if_frequencies = lo_config["if_frequencies"]

    # Update LO settings
    lo_settings["q0"][serial_num].update(lo_frequencies)

    print("Frequencies:", freqs)
    print("Channel assignments:", channel_assignments)
    print("LO frequencies:", lo_frequencies)
    print("IF frequencies:", if_frequencies)

    bs_ST_ch = channel_assignments["bs"]
    dump_ch = channel_assignments["storage_dump"]
    bs_ST_lo_name = CHANNEL_TO_LO[bs_ST_ch]
    dump_lo_name = CHANNEL_TO_LO[dump_ch]
    bs_ST_lo = lo_frequencies[bs_ST_lo_name]
    dump_lo = lo_frequencies[dump_lo_name]

    freq_swp.start -= dump_lo
    freq_swp.stop -= dump_lo

    # Create Experiment
    exp = Experiment(
        uid=exp_id,
        signals=[
            ExperimentSignal("qb_drive"),
            ExperimentSignal("bs_ST"),
            ExperimentSignal("dump"),
            ExperimentSignal("measure"),
            ExperimentSignal("acquire"),
        ],
    )
    with exp.acquire_loop_rt(
        uid="shots", count=pow(2, average_exponent), acquisition_type=acquisition_type
    ):
        with exp.sweep(
            uid="spect_sweep", parameter=freq_swp, reset_oscillator_phase=True
        ):
            with exp.section(uid="ge_excitation", play_after=None, on_system_grid=True):
                exp.play(signal="qb_drive", pulse=ge_X180)

            with exp.section(
                uid="bs_ST", play_after="ge_excitation", on_system_grid=True
            ):
                exp.play(signal="bs_ST", pulse=snail_transmon)

            with exp.section(uid="dump", play_after="bs_ST", on_system_grid=True):
                exp.play(
                    signal="dump",
                    pulse=dump,
                    length=dump_length,
                    amplitude=dump_amplitude if dump_amplitude is not None else None,
                )

            with exp.section(uid="bs_ST_2", play_after="dump", on_system_grid=True):
                exp.play(signal="bs_ST", pulse=snail_transmon)

            with exp.section(uid="readout", play_after="bs_ST_2", on_system_grid=True):
                exp.measure(
                    measure_signal="measure",
                    measure_pulse=readout_pulse,
                    acquire_signal="acquire",
                    integration_kernel=kernels,
                    handle="ac_0",
                    reset_delay=qubit_parameters["q0"]["snail_01_t1"] * 5,
                    acquire_delay=qubit_parameters["q0"]["acquire_delay"],
                )

    # setup calibration and signal map for the experiment
    sig_freq_map = create_default_map_and_calibration(
        exp,
        serial_num,
        qubit_parameters,
        lo_settings,
        rotate_ro=rotate_ro,
        thresholds=thresholds,
    )

    ch = bs_ST_ch
    sig_freq_map[serial_num][ch]["bs_ST"] = {}
    sig_freq_map[serial_num][ch]["bs_ST"]["frequency"] = snail_transmon_freq - bs_ST_lo
    sig_freq_map[serial_num][ch]["bs_ST"]["range"] = snail_transmon_range

    ch = dump_ch
    sig_freq_map[serial_num][ch]["dump"] = {}
    sig_freq_map[serial_num][ch]["dump"]["frequency"] = freq_swp
    sig_freq_map[serial_num][ch]["dump"]["range"] = dump_range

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

    return exp, dump_lo
