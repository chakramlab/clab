import json
from pathlib import Path

from laboneq.simple import (
    AcquisitionType,
    AveragingMode,
    Experiment,
    ExperimentSignal,
    LinearSweepParameter,
    pulse_library,
)

from .calib_settings import create_default_map_and_calibration
from .laboneq_helper import (
    default_signal_map_and_calibration,
    parsing_single_alice_bob_cav_and_sb_transitions,
)
from .lo_optimizer_spectroscopy import find_lo_configuration_spectroscopy
from .load_qubit_params import load_qubit_params

file_path = Path(__file__).parent / "channel_to_lo.json"
with open(file_path, "r", encoding="utf-8") as file:
    CHANNEL_TO_LO = json.load(file)


def bs_spectroscopy_with_snail_dumps(
    device_setup,
    serial_num,
    qubit_params_file_path,
    exp_id="bs_spectroscopy_with_snail_dumps",
    average_exponent=5,  # 2^n averages, n=average_exponent, maximum: n = 17. You can modify the code to average for any integer number if needed.
    freq_swp=LinearSweepParameter(
        uid="freq_swp_param", start=-700e6, stop=700e6, count=6
    ),
    bs_freq=None,
    bs_range=None,
    bs_length=None,
    bs_ramp=None,
    bs_amplitude=None,
    reset_delay=None,
    acquisition_type=AcquisitionType.INTEGRATION,
    alice_or_bob="alice",
    max_fock_state=1,  # only works for 1 now
    rotate_ro=False,
    thresholds=None,
    swp_amp=False,
    storage_mode=1,
    sb_delay=0,
    single_shot=False,
    three_state=False,
    chunk_count=1,
    dump_storage_mode=5,
    FT_dump_bool=True,
    available_channels=["SG3", "SG4"],
):

    # Load device and config params
    qubit_params_module = load_qubit_params(qubit_params_file_path)
    lo_settings = qubit_params_module.create_lo_settings(serial_num)
    readout_pulse = qubit_params_module.readout_pulse
    qubit_parameters = qubit_params_module.__dict__["qubit_parameters"]
    kernels = qubit_params_module.acquire_kernel
    ge_X180 = qubit_params_module.ge_X180
    ef_X180 = qubit_params_module.ef_X180
    sb_f0g1_alice = qubit_params_module.sb_pulses["alice"]["f0g1"]
    sb_f0g1_bob = qubit_params_module.sb_pulses["bob"]["f0g1"]

    bs = qubit_params_module.sb_pulses[alice_or_bob][f"bs{storage_mode}"]
    if bs_length is None:
        bs_length = bs.length
    if bs_amplitude is not None:
        bs.amplitude = 1
    if bs_range is None:
        bs_range = qubit_parameters["q0"][f"bs_{alice_or_bob}_dBm_ranges"][storage_mode]
    if bs_freq is None:
        bs_freq = qubit_parameters["q0"][f"bs_{alice_or_bob}_freqs"][storage_mode]
    if bs_ramp is not None:
        bs.pulse_parameters["ramp"] = bs_ramp

    storage_dump = qubit_params_module.snail_storage_bs_pulses[
        f"bs_snail_{dump_storage_mode}"
    ]
    storage_dump_freq = qubit_parameters["q0"]["bs_snail_freqs"][dump_storage_mode - 1]
    storage_dump_range = qubit_parameters["q0"]["bs_snail_dBm_ranges"][
        dump_storage_mode - 1
    ]

    if FT_dump_bool:
        FT_dump = qubit_params_module.sb_snail_FT_f0g1
        FT_dump_freq = qubit_parameters["q0"]["sb_snail_FT_freq"]
        FT_dump_range = qubit_parameters["q0"]["sb_snail_FT_dBm_range"]

    # lo handling using optimizer
    freqs = {
        "bs": {"start": freq_swp.start, "stop": freq_swp.stop},
        "storage_dump": storage_dump_freq,
    }
    if FT_dump_bool:
        freqs.update({"FT_dump": FT_dump_freq})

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

    bs_ch = channel_assignments["bs"]
    dump_ch = channel_assignments["storage_dump"]
    if FT_dump_bool:
        FT_dump_ch = channel_assignments["FT_dump"]
    bs_lo_name = CHANNEL_TO_LO[bs_ch]
    dump_lo_name = CHANNEL_TO_LO[dump_ch]
    if FT_dump_bool:
        FT_dump_lo_name = CHANNEL_TO_LO[FT_dump_ch]
    bs_lo = lo_frequencies[bs_lo_name]
    dump_lo = lo_frequencies[dump_lo_name]
    if FT_dump_bool:
        FT_dump_lo = lo_frequencies[FT_dump_lo_name]

    freq_swp.start -= bs_lo
    freq_swp.stop -= bs_lo

    transitions = [f"f{i}g{i+1}" for i in range(max_fock_state)]
    sb_drive_lines = {}
    sb_drive_pulses = {}
    for transition in transitions:
        if alice_or_bob == "alice":
            sb_drive_lines[transition] = f"sb_drive_alice_{transition}"
        else:
            sb_drive_lines[transition] = f"sb_drive_bob_{transition}"

    signals = [
        ExperimentSignal("qb_drive"),
        ExperimentSignal("qb_ef_drive"),
        ExperimentSignal("bs"),
        ExperimentSignal("storage_dump"),
        *[ExperimentSignal(sb_drive_lines[_]) for _ in transitions],
        ExperimentSignal("measure"),
        ExperimentSignal("acquire"),
    ]
    if FT_dump_bool:
        signals.append(ExperimentSignal("FT_dump"))
    # Create Experiment
    exp = Experiment(
        uid=exp_id,
        signals=signals,
    )

    averaging_mode = AveragingMode.SINGLE_SHOT if single_shot else AveragingMode.CYCLIC
    with exp.acquire_loop_rt(
        uid="shots",
        count=pow(2, average_exponent),
        acquisition_type=acquisition_type,
        averaging_mode=averaging_mode,
    ):

        with exp.sweep(
            uid="spect_sweep", parameter=freq_swp, reset_oscillator_phase=True
        ):

            with exp.section(uid="ge_excitation", play_after=None, on_system_grid=True):
                exp.play(signal="qb_drive", pulse=ge_X180)

            with exp.section(
                uid="ef_excitation", play_after="ge_excitation", on_system_grid=True
            ):
                exp.play(signal="qb_ef_drive", pulse=ef_X180)

            with exp.section(
                uid="sb_transition_f0g1_1",
                play_after="ef_excitation",
                on_system_grid=True,
            ):
                exp.play(
                    signal=sb_drive_lines["f0g1"],
                    pulse=sb_f0g1_alice if alice_or_bob == "alice" else sb_f0g1_bob,
                )
                exp.delay(signal=sb_drive_lines["f0g1"], time=sb_delay)
            with exp.section(
                uid="bs", play_after="sb_transition_f0g1_1", on_system_grid=True
            ):
                exp.play(
                    signal="bs",
                    pulse=bs,
                    length=bs_length,
                    amplitude=bs_amplitude if bs_amplitude is not None else None,
                )
            if FT_dump_bool:
                with exp.section(uid="FT_dump", play_after="bs", on_system_grid=True):
                    exp.play(signal="FT_dump", pulse=FT_dump)
                play_after = "FT_dump"
            else:
                play_after = "bs"
            with exp.section(
                uid="storage_dump", play_after=play_after, on_system_grid=True
            ):
                exp.play(signal="storage_dump", pulse=storage_dump)
            with exp.section(
                uid="sb_transition_f0g1_2",
                play_after="storage_dump",
                on_system_grid=True,
            ):
                exp.delay(signal=sb_drive_lines["f0g1"], time=sb_delay)
                exp.play(
                    signal=sb_drive_lines["f0g1"],
                    pulse=sb_f0g1_alice if alice_or_bob == "alice" else sb_f0g1_bob,
                )
            with exp.section(
                uid="ef_excitation_2",
                play_after="sb_transition_f0g1_2",
                on_system_grid=True,
            ):
                exp.play(signal="qb_ef_drive", pulse=ef_X180)

            with exp.section(
                uid="readout", play_after="ef_excitation_2", on_system_grid=True
            ):
                exp.measure(
                    measure_signal="measure",
                    measure_pulse=readout_pulse,
                    acquire_signal="acquire",
                    integration_kernel=kernels,
                    handle="ac_0",
                    reset_delay=(
                        qubit_parameters["q0"]["cavity_reset_delay"]
                        if reset_delay is None
                        else reset_delay
                    ),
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
        single_shot=three_state if single_shot else False,
    )

    ch = bs_ch
    sig_freq_map[serial_num][ch]["bs"] = {}
    sig_freq_map[serial_num][ch]["bs"]["frequency"] = freq_swp
    sig_freq_map[serial_num][ch]["bs"]["range"] = bs_range

    ch = dump_ch
    sig_freq_map[serial_num][ch]["storage_dump"] = {}
    sig_freq_map[serial_num][ch]["storage_dump"]["frequency"] = (
        storage_dump_freq - dump_lo
    )
    sig_freq_map[serial_num][ch]["storage_dump"]["range"] = storage_dump_range

    if FT_dump_bool:
        ch = FT_dump_ch
        sig_freq_map[serial_num][ch]["FT_dump"] = {}
        sig_freq_map[serial_num][ch]["FT_dump"]["frequency"] = FT_dump_freq - FT_dump_lo
        sig_freq_map[serial_num][ch]["FT_dump"]["range"] = FT_dump_range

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

    return exp, bs_lo
