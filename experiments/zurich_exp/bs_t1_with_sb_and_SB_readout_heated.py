"""Copy of bs_t1_with_sb_and_SB_readout (storage T1) with an optional BS pump on during the wait (11/30). Lines marked NEW (11/30) differ from the original.
The pump shares SG4 and its LO with the BS: own pump detuned a few MHz works for every mode; another pair's pump only if within 0.5 GHz.
"""
from laboneq.simple import (
    AcquisitionType,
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
from .load_qubit_params import load_qubit_params


def bs_t1_with_sb_and_SB_readout_heated(
    device_setup,
    serial_num,
    qubit_params_file_path,
    exp_id="bs_with_sb_t1_heated",
    average_exponent=5,  # 2^n averages, n=average_exponent, maximum: n = 17. You can modify the code to average for any integer number if needed.
    swp_param=LinearSweepParameter(uid="swp_param", start=1e-9, stop=10e-6, count=6),
    bs_freq=None,
    bs_range=None,
    bs_length=None,
    bs_amplitude=None,
    acquisition_type=AcquisitionType.INTEGRATION,
    alice_or_bob="alice",
    max_fock_state=1,  # only works for 1 now
    rotate_ro=False,
    thresholds=None,
    storage_mode=1,
    channel=None,
    lo_name=None,
    pump_alice_or_bob=None,  # NEW (11/30): BS pump on during the wait (storage T1 with pump on), e.g. "alice"
    pump_mode=None,  # NEW (11/30): storage mode of that pump. None = plain storage T1 (unchanged)
    pump_detuning=0,  # NEW (11/30): Hz added to that pump's frequency. Needs to be nonzero (a few MHz) when it is this mode's own BS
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

    ch = "SG4" if channel is None else channel
    lo_name = "SG4_LO" if lo_name is None else lo_name
    lo = lo_settings["q0"][serial_num][lo_name]

    lo_range = 500e6  # on either side of the lo
    lo_min = 1e9
    step = 200e6

    new_lo = bs_freq
    new_lo = round(new_lo / step) * step
    print(f"Trying new LO frequency: {new_lo/1e9} GHz")

    if new_lo < lo_min:
        print("Warning: LO frequency is too low. Adjusting to 1 GHz.")
        new_lo = lo_min

    lo = new_lo
    lo_settings["q0"][serial_num][lo_name] = lo
    print(f"Warning: LO ({lo_name}) frequency changed to {lo/1e9} GHz")
    lo_change = True

    lo = lo_settings["q0"][serial_num]["SG4_LO"]
    lo_range = 0.5e9
    if bs_freq < lo - lo_range or bs_freq > lo + lo_range:
        old_lo = lo
        new_lo = bs_freq
        step = 200e6
        new_lo = round(new_lo / step) * step
        if new_lo < 1e9:
            new_lo = 0
        lo_settings["q0"][serial_num]["SG4_LO"] = new_lo
        lo = new_lo
        print(f"Warning: LO frequency changed to {new_lo/1e9} GHz")
        lo_change = True

    # NEW (11/30): pump on SG4 next to the BS, so it has to fit around the same LO
    if pump_mode is not None:
        pump = qubit_params_module.sb_pulses[pump_alice_or_bob][f"bs{pump_mode}"]
        if pump is bs and bs_amplitude is not None:
            raise ValueError("bs_amplitude sets bs.amplitude = 1, which would also set the pump (same pulse) to 1")
        pump_freq = qubit_parameters["q0"][f"bs_{pump_alice_or_bob}_freqs"][pump_mode] + pump_detuning
        pump_range = qubit_parameters["q0"][f"bs_{pump_alice_or_bob}_dBm_ranges"][pump_mode]
        if pump_range != bs_range:
            raise ValueError("pump and BS dBm ranges differ, but they share SG4")
        if abs(pump_freq - lo) > 0.5e9:
            raise ValueError(f"pump ({pump_freq/1e9:.3f} GHz) is more than 0.5 GHz from the SG4 LO ({lo/1e9:.1f} GHz)")

    transitions = [f"f{i}g{i+1}" for i in range(max_fock_state)]
    sb_drive_lines = {}
    sb_drive_pulses = {}
    for transition in transitions:
        if alice_or_bob == "alice":
            sb_drive_lines[transition] = f"sb_drive_alice_{transition}"
        else:
            sb_drive_lines[transition] = f"sb_drive_bob_{transition}"

    # Create Experiment
    exp = Experiment(
        uid=exp_id,
        signals=[
            ExperimentSignal("qb_drive"),
            ExperimentSignal("qb_ef_drive"),
            # ExperimentSignal("qb_drive_resolved"),
            ExperimentSignal("bs"),
            *([ExperimentSignal("bs_pump")] if pump_mode is not None else []),  # NEW (11/30)
            *[ExperimentSignal(sb_drive_lines[_]) for _ in transitions],
            ExperimentSignal("measure"),
            ExperimentSignal("acquire"),
        ],
    )
    with exp.acquire_loop_rt(
        uid="shots", count=pow(2, average_exponent), acquisition_type=acquisition_type
    ):

        with exp.sweep(
            uid="time_or_amp_sweep", parameter=swp_param, reset_oscillator_phase=True
        ):

            with exp.section(uid="ge_excitation", play_after=None):
                exp.play(signal="qb_drive", pulse=ge_X180)

            with exp.section(
                uid="ef_excitation", play_after="ge_excitation", on_system_grid=True
            ):
                exp.play(signal="qb_ef_drive", pulse=ef_X180)

            with exp.section(uid="sb_transition_f0g1_1", play_after="ef_excitation"):
                exp.play(
                    signal=sb_drive_lines["f0g1"],
                    pulse=sb_f0g1_alice if alice_or_bob == "alice" else sb_f0g1_bob,
                )

            if pump_mode is None:  # NEW (11/30): this branch is the original code, unchanged
                with exp.section(uid="bs", play_after="sb_transition_f0g1_1"):
                    exp.play(
                        signal="bs",
                        pulse=bs,
                        length=bs_length,
                        amplitude=bs_amplitude if bs_amplitude is not None else None,
                    )
                    exp.delay(signal="bs", time=swp_param)
                    exp.play(
                        signal="bs",
                        pulse=bs,
                        length=bs_length,
                        amplitude=bs_amplitude if bs_amplitude is not None else None,
                    )
            else:  # NEW (11/30): same, but the wait is the pump. Own sections because bs and bs_pump share SG4
                with exp.section(uid="bs", play_after="sb_transition_f0g1_1"):
                    exp.play(
                        signal="bs",
                        pulse=bs,
                        length=bs_length,
                        amplitude=bs_amplitude if bs_amplitude is not None else None,
                    )
                with exp.section(uid="pump", play_after="bs"):
                    exp.delay(signal="bs_pump", time=16e-9)  # same reason as the gap below (the BS pulse is 2.02 us, not a multiple of 8 ns)
                    exp.play(signal="bs_pump", pulse=pump, length=swp_param)
                with exp.section(uid="bs_back", play_after="pump"):
                    exp.delay(signal="bs", time=16e-9)  # 16 ns gap, else LabOne Q fails ("Overlapping HW oscillators") when a pump length is not a multiple of 8 ns
                    exp.play(
                        signal="bs",
                        pulse=bs,
                        length=bs_length,
                        amplitude=bs_amplitude if bs_amplitude is not None else None,
                    )

            with exp.section(uid="sb_transition_f0g1_2", play_after="bs" if pump_mode is None else "bs_back"):  # NEW (11/30)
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

            with exp.section(uid="readout", play_after="ef_excitation_2"):
                exp.measure(
                    measure_signal="measure",
                    measure_pulse=readout_pulse,
                    acquire_signal="acquire",
                    integration_kernel=kernels,
                    handle="ac_0",
                    reset_delay=qubit_parameters["q0"]["cavity_reset_delay"],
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

    sig_freq_map[serial_num][ch]["bs"] = {}
    sig_freq_map[serial_num][ch]["bs"]["frequency"] = bs_freq - lo
    sig_freq_map[serial_num][ch]["bs"]["range"] = bs_range
    # NEW (11/30)
    if pump_mode is not None:
        sig_freq_map[serial_num][ch]["bs_pump"] = {"frequency": pump_freq - lo, "range": pump_range}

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

    return exp, lo
