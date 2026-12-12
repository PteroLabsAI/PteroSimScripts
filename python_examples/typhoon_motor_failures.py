"""Sweep simulated motor failures on a Typhoon H480 in PteroSim.

Use a PX4 SITL build with the motor and ESC failure modes documented in PX4
main at ec200c010b. In that build, motor WRONG stops the output without
announcing a failed motor to the allocator. Motor OFF announces a single
failure; CA_FAILURE_MODE=1 then stops the failed rotor and its opposite.
Simultaneous groups require the PX4 failure command's atomic instance mask.
The script records the physics steps bracketing each command and its ACK.
PX4 commands are asynchronous, so those windows can vary between runs.
"""

from __future__ import annotations

import argparse
import errno
import itertools
import json
import lzma
import math
import os
import shutil
import socket
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mavsdk.plugins.action import Action
    from mavsdk.plugins.failure import Failure
    from mavsdk.plugins.offboard import Offboard, PositionNedYaw
    from mavsdk.plugins.param import Param
    from mavsdk.plugins.telemetry import Telemetry
    from pterosim import PteroSim
    from pterosim.types import AircraftStatus

MOTORS = (1, 2, 3, 4, 5, 6)
FAILURE_COUNTS = (1, 2, 3, 4, 5)
PHYSICS_HZ = 250
SAMPLE_PERIOD_S = 0.02
BOOT_TIMEOUT_S = 60
CLOCK_STALL_TIMEOUT_S = 15
HOVER_HEIGHT_M = 10
HOVER_TOLERANCE_M = 1
HOVER_SETTLE_S = 2
BASELINE_MAX_HEIGHT_M = 15
SETTLE_CLEARANCE_M = 2
# Operational thresholds for this experiment's stable-hover classification.
MAX_SETTLED_TILT_DEG = 12
MAX_SETTLED_HORIZONTAL_MPS = 0.8
MAX_SETTLED_VERTICAL_MPS = 0.4
OFFBOARD_WARMUP_S = 1.25
ALTITUDE_RECOVERY_AT = 4
# Demo recovery gains in normalized thrust per meter and per meter/second.
ALTITUDE_GAIN = 0.12
DESCENT_GAIN = 0.18
OFFBOARD_PORT = 14540
LAST_STANDARD_OFFBOARD_INSTANCE = 9
GROUND_THRESHOLD_M = 0.35
RPM_OFF_FRACTION = 0.1  # Relative to each rotor's measured hover RPM.
CM_PER_M = 100
TEMP_AIRFRAME_ID = 22100  # Starting ID for the temporary ROMFS, advanced past existing profiles.
MAX_SPEED = 100


@dataclass(frozen=True)
class Case:
    """One set or ordered sequence of injected motors, numbered from one."""

    mode: str
    motors: tuple[int, ...]

    def injections(self) -> tuple[tuple[int, ...], ...]:
        """Return the batches of motor indices to stop with each command."""
        if self.mode == "simultaneous":
            return (self.motors,)
        return tuple((motor,) for motor in self.motors)


@dataclass
class Result:
    """Flight outcome and telemetry for a single case."""

    mode: str
    motors: tuple[int, ...]
    applied: tuple[int, ...]
    command_times_s: tuple[float, ...]
    command_step_windows: tuple[tuple[int, int], ...]
    observed_stopped: tuple[int, ...]
    stop_confirmed: bool
    outcome: str
    crash_reason: str
    elapsed_s: float
    altitude_loss_m: float
    max_tilt_deg: float
    max_drift_m: float
    achieved_speed: float
    recovery: str
    offboard_lost: bool
    stabilized: bool
    altitude_held: bool
    peak_recovery_thrust: float | None

    def severity(self) -> tuple[bool, bool, bool, float, float, float, float]:
        """Rank crashes, ground contact and failure to settle before smaller deviations."""
        return (
            self.outcome == "crash",
            self.outcome == "ground",
            self.outcome == "unstable",
            -self.elapsed_s if self.outcome != "airborne" else 0,
            self.altitude_loss_m,
            self.max_tilt_deg,
            self.max_drift_m,
        )


@dataclass(frozen=True)
class FlightControl:
    """MAVSDK controllers bound to the SITL instance for this flight."""

    action: Action
    offboard: Offboard
    telemetry: Telemetry
    failure: Failure
    param: Param


@contextmanager
def mavsdk_flight(instance: int) -> Iterator[FlightControl]:
    """Connect locally to the PX4 instance's standard offboard UDP port."""
    # Keep the offline case planner usable without MAVSDK.
    from mavsdk import ComponentType, Configuration, ConnectionResult, Mavsdk
    from mavsdk.plugins.action import Action
    from mavsdk.plugins.failure import Failure
    from mavsdk.plugins.offboard import Offboard
    from mavsdk.plugins.param import Param
    from mavsdk.plugins.telemetry import Telemetry

    port = OFFBOARD_PORT + min(instance, LAST_STANDARD_OFFBOARD_INSTANCE)
    with ExitStack() as cleanup:
        sdk = Mavsdk(Configuration.create_with_component_type(ComponentType.GROUND_STATION))
        cleanup.callback(sdk.destroy)
        connection = sdk.add_any_connection(f"udpin://127.0.0.1:{port}")
        if connection != ConnectionResult.SUCCESS:
            raise RuntimeError(f"Could not bind MAVSDK UDP {port}: {connection.name}")
        system = sdk.first_autopilot(BOOT_TIMEOUT_S)
        if system is None:
            raise TimeoutError(f"MAVSDK did not discover PX4 SITL on UDP {port}")
        cleanup.callback(system.destroy)
        if system.get_system_id() != instance + 1:
            raise RuntimeError(f"Unexpected MAVLink system {system.get_system_id()} on UDP {port}")
        control = FlightControl(Action(system), Offboard(system), Telemetry(system), Failure(system), Param(system))
        for plugin in (control.action, control.offboard, control.telemetry, control.failure, control.param):
            cleanup.callback(plugin.destroy)
        yield control


def cases(mode: str, min_failed: int, max_failed: int) -> Iterator[Case]:
    """Generate every subset and ordered selection within the requested range."""
    for count in range(min_failed, max_failed + 1):
        if mode in ("both", "simultaneous"):
            yield from (Case("simultaneous", motors) for motors in itertools.combinations(MOTORS, count))
        if mode in ("both", "sequential"):
            yield from (Case("sequential", motors) for motors in itertools.permutations(MOTORS, count))
        if count == 1 and mode == "detected":
            yield from (Case("detected", (motor,)) for motor in MOTORS)


def instance_mask(motors: tuple[int, ...]) -> int:
    """Encode PX4's instance mask (bit zero is motor one)."""
    return sum(1 << (motor - 1) for motor in motors)


def px4_command(args: argparse.Namespace, instance: int, module: str, *command: str) -> str:
    """Invoke a PX4 module on the temporary SITL instance and check its exit status."""
    completed = subprocess.run(
        [str(args.px4_build / "bin" / f"px4-{module}"), "--instance", str(instance), *command],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    output = completed.stdout + completed.stderr
    if completed.returncode:
        raise RuntimeError(f"PX4 {module} {' '.join(command)} failed: {output.strip()}")
    return output


def check_motor_failure_support(build: Path) -> None:
    """Reject PX4 builds predating the allocator's distinct motor and ESC failure paths."""
    metadata = build / "etc" / "extras" / "parameters.json.xz"
    if metadata.is_file():
        with lzma.open(metadata, "rt", encoding="utf-8") as compressed:
            parameters = json.load(compressed)["parameters"]
        if any(
            param["name"] == "CA_FAILURE_MODE"
            and any(
                value["value"] == 1 and "stop its opposite" in value["description"].lower()
                for value in param.get("values", [])
            )
            for param in parameters
        ):
            return
    raise ValueError(
        "Use a PX4 SITL build with the motor/ESC failure split and "
        "CA_FAILURE_MODE=1 (PX4 main at ec200c010b or a compatible build)."
    )


def prepare_romfs(args: argparse.Namespace, root: Path, link_port: int) -> int:
    """Stage the Typhoon airframe and the demo-only defaults in a temporary ROMFS."""
    etc = root / "etc"
    shutil.copytree(args.px4_build / "etc", etc)
    profiles = etc / "init.d-posix" / "airframes"
    airframe_id = TEMP_AIRFRAME_ID
    while any(profiles.glob(f"{airframe_id}_*")):
        airframe_id += 1
    airframe = args.airframe.read_text(encoding="utf-8")
    if "param set-default CA_ROTOR_COUNT 6" not in airframe:
        raise ValueError("Expected the six-rotor PteroSim Typhoon airframe")
    settings = {
        "CA_FAILURE_MODE": 1,
        "SYS_FAILURE_EN": 1,
        "MIS_TAKEOFF_ALT": HOVER_HEIGHT_M,
    }
    overrides = "\n".join(f"param set {param} {value}" for param, value in settings.items())
    (profiles / f"{airframe_id}_none_typhoon_h480").write_text(
        f"{airframe.rstrip()}\n\n{overrides}\n", encoding="utf-8"
    )
    # PX4's MAVLink SITL bridge normally hard-codes TCP 4560 + instance. Use the
    # aircraft's reported port so a reserved local PX4 instance can also be used.
    bridge = etc / "init.d-posix" / "px4-rc.mavlinksim"
    contents = bridge.read_text(encoding="utf-8")
    port_assignment = "simulator_tcp_port=$((4560+px4_instance))"
    if port_assignment not in contents:
        raise ValueError(f"Unexpected PX4 MAVLink startup script: {bridge}")
    bridge.write_text(contents.replace(port_assignment, f"simulator_tcp_port={link_port}"), encoding="utf-8")
    return airframe_id


@contextmanager
def sitl(args: argparse.Namespace, root: Path, airframe_id: int, logfile: Path) -> Iterator[subprocess.Popen[bytes]]:
    """Start a fresh PX4 process with no parameter or estimator state from earlier cases."""
    with tempfile.TemporaryDirectory(dir=root) as work, logfile.open("wb") as log:
        env = {
            **os.environ,
            "PX4_SYS_AUTOSTART": str(airframe_id),
            "PX4_SIM_HOSTNAME": args.sitl_host,
            "PX4_SIM_MODEL": "none_typhoon_h480",
            "PX4_SIMULATOR": "",
            "PX4_LOCKSTEP": "1",
            # PteroSim is the lockstep clock master and sets the actual speed.
            "PX4_SIM_SPEED_FACTOR": "1",
        }
        with subprocess.Popen(
            [str(args.px4_build / "bin" / "px4"), "-d", "-i", str(args.instance), "-w", work, str(root / "etc")],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as process:
            try:
                yield process
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()


def sample(sim: PteroSim, instance_id: int) -> tuple[float, AircraftStatus]:
    """Read one telemetry snapshot and timestamp it with its physics step."""
    (status,) = sim.aircraft_status()
    if status.instance_id != instance_id or not status.target_frequency_hz:
        raise RuntimeError("The Typhoon changed or has no physics clock")
    return status.step_count / status.target_frequency_hz, status


def wait_for_hover(
    sim: PteroSim, aircraft: AircraftStatus, process: subprocess.Popen[bytes], control: FlightControl
) -> AircraftStatus:
    """Wait for a stable, powered hover before injecting any failures."""
    start_wall = time.monotonic()
    takeoff_sent = False
    stable_since = None
    while time.monotonic() - start_wall < BOOT_TIMEOUT_S:
        if process.poll() is not None:
            raise RuntimeError(f"PX4 exited with code {process.returncode}")
        now, status = sample(sim, aircraft.instance_id)
        if status.crashed:
            raise RuntimeError(f"Baseline flight crashed: {status.crashed.name}")
        if not takeoff_sent:
            health = control.telemetry.health()
            if health.is_armable and health.is_local_position_ok and health.is_home_position_ok:
                control.action.arm()
                control.action.takeoff()
                takeoff_sent = True
        height = (status.z - aircraft.z) / CM_PER_M
        if (
            HOVER_HEIGHT_M - HOVER_TOLERANCE_M <= height <= BASELINE_MAX_HEIGHT_M
            and len(status.rpm) == len(MOTORS)
            and all(abs(rpm) > 0 for rpm in status.rpm)
            and stable_hover(control, math.hypot(status.roll, status.pitch))
        ):
            stable_since = now if stable_since is None else stable_since
            if now - stable_since >= HOVER_SETTLE_S:
                return status
        else:
            stable_since = None
        time.sleep(SAMPLE_PERIOD_S / status.time_scale)
    raise TimeoutError("Typhoon did not reach a stable hover")


def start_offboard(sim: PteroSim, baseline: AircraftStatus, control: FlightControl) -> PositionNedYaw:
    """Stream the hover setpoint before requesting PX4 Offboard mode."""
    from mavsdk.plugins.offboard import PositionNedYaw
    from mavsdk.plugins.telemetry import FlightMode

    position = control.telemetry.position_velocity_ned().position
    yaw = control.telemetry.attitude_euler().yaw_deg
    if not all(math.isfinite(value) for value in (position.north_m, position.east_m, position.down_m, yaw)):
        raise RuntimeError("PX4 has no finite local NED position or yaw")
    target = PositionNedYaw(position.north_m, position.east_m, position.down_m, yaw)
    start, _ = sample(sim, baseline.instance_id)
    deadline = time.monotonic() + BOOT_TIMEOUT_S
    requested = False
    while time.monotonic() < deadline:
        control.offboard.set_position_ned(target)
        now, status = sample(sim, baseline.instance_id)
        if status.crashed or abs(status.z - baseline.z) > HOVER_TOLERANCE_M * CM_PER_M:
            raise RuntimeError("The Typhoon lost baseline hover before starting Offboard")
        if requested and control.telemetry.flight_mode() == FlightMode.OFFBOARD:
            return target
        if not requested and now - start >= OFFBOARD_WARMUP_S:
            control.offboard.start()
            requested = True
        time.sleep(SAMPLE_PERIOD_S / status.time_scale)
    raise TimeoutError("PX4 did not enter Offboard while holding the baseline hover")


def inject(args: argparse.Namespace, control: FlightControl, case: Case, motors: tuple[int, ...]) -> None:
    """Stop one motor via MAVSDK or atomically stop multiple motors via the PX4 mask."""
    if len(motors) == 1:
        from mavsdk.plugins.failure import FailureType, FailureUnit

        # In the supported PX4 build, OFF announces the failure; WRONG cuts the exact outputs.
        kind = FailureType.OFF if case.mode == "detected" else FailureType.WRONG
        control.failure.inject(FailureUnit.SYSTEM_MOTOR, kind, motors[0])
    else:
        # MAVSDK Failure.inject takes one instance. Use one PX4 command for the whole batch.
        px4_command(args, args.instance, "failure", "motor", "wrong", "-m", str(instance_mask(motors)))


def recover(
    control: FlightControl, target: PositionNedYaw, dead_motors: int, recovery: str, hover_thrust: float
) -> float | None:
    """Hold position, or trade horizontal corrections for thrust and level attitude after four losses."""
    if recovery == "position" or dead_motors < ALTITUDE_RECOVERY_AT:
        control.offboard.set_position_ned(target)
        return None

    from mavsdk.plugins.offboard import Attitude

    estimate = control.telemetry.position_velocity_ned()
    down = estimate.position.down_m
    down_speed = estimate.velocity.down_m_s
    thrust = hover_thrust * len(MOTORS) / (len(MOTORS) - dead_motors)
    if math.isfinite(down) and math.isfinite(down_speed):
        thrust += ALTITUDE_GAIN * (down - target.down_m) + DESCENT_GAIN * down_speed
    thrust = min(1.0, max(0.0, thrust))
    control.offboard.set_attitude(Attitude(0.0, 0.0, target.yaw_deg, thrust))
    return thrust


def stable_hover(control: FlightControl, tilt_deg: float) -> bool:
    """Require low motion and a level attitude."""
    velocity = control.telemetry.position_velocity_ned().velocity
    return (
        tilt_deg <= MAX_SETTLED_TILT_DEG
        and abs(velocity.down_m_s) <= MAX_SETTLED_VERTICAL_MPS
        and math.hypot(velocity.north_m_s, velocity.east_m_s) <= MAX_SETTLED_HORIZONTAL_MPS
    )


def measure(
    sim: PteroSim,
    args: argparse.Namespace,
    case: Case,
    aircraft: AircraftStatus,
    process: subprocess.Popen[bytes],
    control: FlightControl,
    hover_thrust: float,
) -> Result:
    """Choose failure deadlines in physics time and report the observed command step windows."""
    from mavsdk.plugins.telemetry import FlightMode

    baseline = wait_for_hover(sim, aircraft, process, control)
    target = start_offboard(sim, baseline, control)
    injections = iter(case.injections())
    first = next(injections)
    start, before = sample(sim, aircraft.instance_id)
    wall_start = time.monotonic()
    inject(args, control, case, first)
    _, after = sample(sim, aircraft.instance_id)
    pending = next(injections, None)
    last_injection = start
    command_times = [0.0]
    command_steps = [(before.step_count, after.step_count)]
    applied = list(first)
    expected = set(first)
    observed: set[int] = set()
    loss = tilt = drift = 0.0
    peak_thrust: float | None = None
    offboard_lost = False
    settled_since = None
    altitude_held_since = None
    last_step = before.step_count
    last_progress = wall_start
    while True:
        if process.poll() is not None:
            raise RuntimeError(f"PX4 exited with code {process.returncode}")
        now, status = sample(sim, aircraft.instance_id)
        wall_now = time.monotonic()
        if status.step_count != last_step:
            last_step = status.step_count
            last_progress = wall_now
        elif wall_now - last_progress >= CLOCK_STALL_TIMEOUT_S:
            raise TimeoutError(f"Simulation clock stopped at step {last_step} in {case}")
        height = (status.z - aircraft.z) / CM_PER_M
        loss = max(loss, (baseline.z - status.z) / CM_PER_M)
        drift = max(drift, math.hypot(baseline.x - status.x, baseline.y - status.y) / CM_PER_M)
        vertical = math.cos(math.radians(status.roll)) * math.cos(math.radians(status.pitch))
        current_tilt = math.degrees(math.acos(max(-1.0, min(1.0, vertical))))
        tilt = max(tilt, current_tilt)
        # A crash cuts every output on its own. Do not count that as evidence of injection.
        if status.crashed:
            outcome = "crash"
            break
        if height <= GROUND_THRESHOLD_M:
            outcome = "ground"
            break
        stopped = {
            motor
            for motor, (rpm, hover_rpm) in enumerate(zip(status.rpm, baseline.rpm, strict=True), 1)
            if abs(rpm) <= RPM_OFF_FRACTION * abs(hover_rpm)
        }
        observed.update(stopped)
        offboard_lost |= control.telemetry.flight_mode() != FlightMode.OFFBOARD
        if not offboard_lost:
            thrust = recover(control, target, len(expected), args.recovery, hover_thrust)
            if thrust is not None:
                peak_thrust = thrust if peak_thrust is None else max(peak_thrust, thrust)
        if (
            not offboard_lost
            and expected <= stopped
            and height >= SETTLE_CLEARANCE_M
            and stable_hover(control, current_tilt)
        ):
            settled_since = now if settled_since is None else settled_since
            if abs(status.z - baseline.z) <= HOVER_TOLERANCE_M * CM_PER_M:
                altitude_held_since = now if altitude_held_since is None else altitude_held_since
            else:
                altitude_held_since = None
        else:
            settled_since = None
            altitude_held_since = None
        settled = settled_since is not None and now - settled_since >= args.settle_for
        if pending is not None:
            if settled and now - last_injection >= args.interval:
                _, before = sample(sim, aircraft.instance_id)
                inject(args, control, case, pending)
                _, after = sample(sim, aircraft.instance_id)
                last_injection = before.step_count / before.target_frequency_hz
                command_times.append(last_injection - start)
                command_steps.append((before.step_count, after.step_count))
                applied.extend(pending)
                expected.update(pending)
                pending = next(injections, None)
                settled_since = None
                altitude_held_since = None
            elif now - last_injection >= args.settle_timeout:
                if not expected <= observed:
                    raise RuntimeError(
                        f"PX4 accepted {case}, but RPM did not confirm motors {sorted(expected - observed)}"
                    )
                outcome = "unstable"
                break
        elif now >= last_injection + args.observe:
            if not expected <= observed:
                raise RuntimeError(f"PX4 accepted {case}, but RPM did not confirm motors {sorted(expected - observed)}")
            outcome = "airborne"
            break
        time.sleep(SAMPLE_PERIOD_S / status.time_scale)
    elapsed = now - start
    stabilized = (
        outcome == "airborne"
        and not offboard_lost
        and settled_since is not None
        and now - settled_since >= args.settle_for
    )
    altitude_held = stabilized and altitude_held_since is not None and now - altitude_held_since >= args.settle_for
    return Result(
        case.mode,
        case.motors,
        tuple(applied),
        tuple(command_times),
        tuple(command_steps),
        tuple(sorted(observed)),
        expected <= observed,
        outcome,
        status.crashed.name,
        elapsed,
        loss,
        tilt,
        drift,
        elapsed / (time.monotonic() - wall_start),
        args.recovery,
        offboard_lost,
        stabilized,
        altitude_held,
        peak_thrust,
    )


def run(args: argparse.Namespace, plan: list[Case]) -> None:
    """Reset PteroSim and PX4 between flights, and write each result as it finishes."""
    # Keep --list usable without the simulator SDK.
    from pterosim import PteroSim

    # An exited daemon can leave its Unix socket file behind. Check for a live listener.
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        state = probe.connect_ex(f"/tmp/px4-sock-{args.instance}")
        if state not in (errno.ENOENT, errno.ECONNREFUSED):
            raise RuntimeError(f"Local PX4 instance {args.instance} is occupied. Choose a free --instance")
    with PteroSim(args.grpc) as sim, tempfile.TemporaryDirectory(prefix="typhoon-failures-") as temp:
        initial = sim.status()
        aircraft_list = sim.aircraft_status()
        if len(aircraft_list) != 1:
            raise RuntimeError("Open an idle PteroSim session with exactly one typhoon_h480 set to PX4")
        (aircraft,) = aircraft_list
        if (
            initial.is_running
            or aircraft.flight_stack != "PX4"
            or not aircraft.link_port
            or "typhoon_h480" not in aircraft.aircraft_name.lower()
        ):
            raise RuntimeError("Open an idle PteroSim session with exactly one typhoon_h480 set to PX4")
        airframe_id = prepare_romfs(args, Path(temp), aircraft.link_port)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        log_dir = args.output.with_suffix(".logs")
        with args.output.open("x", encoding="utf-8") as output:
            log_dir.mkdir(exist_ok=True)
            try:
                sim.set_physics_frequency(PHYSICS_HZ)
                sim.set_time_scale(args.speed)
                if not math.isclose(sim.status().time_scale, args.speed, rel_tol=1e-5):
                    raise RuntimeError("PteroSim did not apply the requested speed (time scale requires Pro)")
                results = []
                check_mask = any(case.mode == "simultaneous" and len(case.motors) > 1 for case in plan)
                for index, case in enumerate(plan, 1):
                    log = log_dir / f"{index:04d}-{case.mode}.log"
                    print(f"[{index}/{len(plan)}] {case.mode} {case.motors}", flush=True)
                    try:
                        sim.start()
                        with (
                            sitl(args, Path(temp), airframe_id, log) as process,
                            mavsdk_flight(args.instance) as control,
                        ):
                            if check_mask:
                                help_text = px4_command(args, args.instance, "failure", "help")
                                if "instance bitmask" not in help_text:
                                    raise RuntimeError("Simultaneous failures need PX4 failure's atomic -m mask")
                                check_mask = False
                            hover_thrust = float(control.param.get_param_float("MPC_THR_HOVER"))
                            if not 0 < hover_thrust <= 1:
                                raise ValueError(f"Invalid PX4 MPC_THR_HOVER: {hover_thrust}")
                            result = measure(sim, args, case, aircraft, process, control, hover_thrust)
                    except Exception as error:
                        raise RuntimeError(f"{case} failed ({log}): {error}") from error
                    finally:
                        if sim.status().is_running:
                            sim.stop()
                    results.append(result)
                    print(json.dumps(asdict(result)), file=output, flush=True)
            finally:
                sim.set_time_scale(initial.time_scale)
                sim.set_physics_frequency(initial.physics_frequency_hz)
    for mode, count in dict.fromkeys((result.mode, len(result.motors)) for result in results):
        group = [result for result in results if result.mode == mode and len(result.motors) == count]
        print(f"Most severe: {mode}, {count} motor(s)")
        for result in sorted(group, key=Result.severity, reverse=True)[: args.top]:
            print(json.dumps(asdict(result)))


def main() -> None:
    """Parse arguments and run or print the case matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--px4-build", type=Path, help="SITL build directory on Linux/WSL")
    parser.add_argument("--airframe", type=Path, help="Aircrafts typhoon_h480/firmwares/px4_typhoon_h480")
    parser.add_argument("--grpc", default="127.0.0.1:10010")
    parser.add_argument("--sitl-host", default="127.0.0.1", help="PteroSim host as seen from PX4")
    parser.add_argument("--instance", type=int, default=0, help="Unused local PX4 instance ID")
    parser.add_argument("--speed", type=float, default=4.0, help="PteroSim time multiplier")
    parser.add_argument("--interval", type=float, default=2.0, help="Minimum physics seconds between sequential losses")
    parser.add_argument(
        "--settle-for", type=float, default=2.0, help="Continuous stable hover required before another loss"
    )
    parser.add_argument(
        "--settle-timeout",
        type=float,
        default=12.0,
        help="Maximum physics seconds to recover before aborting a sequence",
    )
    parser.add_argument("--observe", type=float, default=8.0, help="Seconds of physics after the last command")
    parser.add_argument(
        "--recovery",
        choices=("position", "altitude"),
        default="altitude",
        help="Hold position throughout, or prioritize level attitude and thrust after four motor losses",
    )
    parser.add_argument(
        "--mode",
        choices=("both", "simultaneous", "sequential", "detected"),
        default="both",
        help="both sweeps exact cuts; detected tests the allocator response to one announced failure",
    )
    parser.add_argument("--min-failed", type=int, choices=FAILURE_COUNTS, default=1)
    parser.add_argument("--max-failed", type=int, choices=FAILURE_COUNTS, default=max(FAILURE_COUNTS))
    parser.add_argument("--limit", type=int, help="Stop after this many cases, for a smoke run")
    parser.add_argument("--top", type=int, default=3, help="Number of worst cases printed per mode and failure count")
    parser.add_argument("--output", type=Path, default=Path("typhoon_motor_failures.jsonl"))
    parser.add_argument("--list", action="store_true", help="Print the matrix without starting PteroSim or PX4")
    args = parser.parse_args()
    if (
        args.min_failed > args.max_failed
        or args.top < 1
        or (args.limit is not None and args.limit < 1)
        or args.instance < 0
        or not (1 <= args.speed <= MAX_SPEED)
        or any(
            not math.isfinite(value) or value <= 0
            for value in (args.interval, args.observe, args.settle_for, args.settle_timeout)
        )
        or args.settle_timeout < max(args.interval, args.settle_for)
        or args.observe < args.settle_for
    ):
        parser.error("Invalid failure range, speed, timing, instance, limit or top count")
    plan = list(itertools.islice(cases(args.mode, args.min_failed, args.max_failed), args.limit))
    if not plan:
        parser.error("No cases match the selection")
    if args.list:
        for case in plan:
            print(json.dumps(asdict(case)))
        return
    if args.px4_build is None or args.airframe is None:
        parser.error("A live run needs --px4-build and --airframe")
    args.px4_build = args.px4_build.resolve()
    for name in ("px4", "px4-failure"):
        if not os.access(args.px4_build / "bin" / name, os.X_OK):
            parser.error(f"Missing executable {name} in {args.px4_build / 'bin'}")
    try:
        check_motor_failure_support(args.px4_build)
    except ValueError as error:
        parser.error(str(error))
    run(args, plan)


if __name__ == "__main__":
    main()
