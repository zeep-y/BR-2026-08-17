"""
MFCS 4 (OPC UA, N nodes) + Flow Sensor (Sensirion SLI-2000 / SHDLC) -> MongoDB
=============================================================================

One process, any number of OPC UA nodes, one MongoDB collection:

  - Every value you list in OPCUA_NODES below is actively POLLED from
    MFCS's OPC UA server every WEIGHT_POLL_INTERVAL_MS, via a plain read
    (node.read_data_value()), all in parallel. This is deliberately NOT a
    change-based subscription: MFCS's Deadband / Event-based storage
    strategy filters subscription notifications so they only fire when a
    value moves past a threshold, which produced long, irregular gaps
    between saves. Reading the live values directly on a timer bypasses
    that filter and gives evenly spaced data regardless of whether any
    value actually changed.
  - Flow is polled continuously from both the SLI-2000 (COM4, uL/min) and
    the SLS (COM8, mL/min - converted to uL/min) sensors in background
    threads as fast as each sensor allows, each keeping its own rolling
    moving average over the last MOVING_AVERAGE_WINDOW readings (same
    window size for both).

Every WEIGHT_POLL_INTERVAL_MS, we read all configured OPC UA nodes AND
grab whatever the current flow moving average is, then save ONE combined
document containing everything - so both the save rate and the node
values themselves are on a steady clock, not gated by MFCS's internal
change-detection.

Rev3 change: rather than a separate node-id variable + a dedicated
read_..._value()/save-field per node (which meant editing multiple places
whenever a node was added or removed), OPC UA nodes are now a single
config list (OPCUA_NODES). Adding a node means adding one entry to that
list - nothing else in the file needs to change. All nodes are read
concurrently each cycle via asyncio.gather, and the resulting document is
built dynamically from whatever nodes are configured.

(Note: Rev2 called node.read_surge_data_value() / read_perm_pump_data_value(),
which aren't real asyncua Node methods - that would have raised
AttributeError at runtime. This rev uses the real method, read_data_value(),
for every node.)

Install dependencies first:
    pip install asyncua pymongo pyserial

Then edit the CONFIGURATION block below and run:
    python SLIxMFCS_Logger_LS_Rev3.py
"""

# FIX THE BELOW NEXT TIME YOU SEE IT
#### NOTE SOMETHING IS WRONG WITH THE MA FUNCTION IN THIS SCRIPT
# -------------------------------------------------------------
# =============================================================================
# CONFIGURATION - edit these values for your setup
# =============================================================================

# --- MongoDB ---
MONGO_URI = "mongodb://biopal:cho@10.20.18.70:27117/mydb?authSource=admin"
MONGO_DATABASE = "Flow-Data"
MONGO_COLLECTION = "br-20260817-l-cho-permflow"  # change per run/trial

# --- MFCS 4 OPC UA (any number of nodes) ---
OPCUA_ENDPOINT = "opc.tcp://10.20.18.60:4840"
OPCUA_USERNAME = ""  # leave blank for anonymous access
OPCUA_PASSWORD = ""

# One entry per value you want polled + saved together each cycle.
#   "field"       - the MongoDB document key this value is stored under.
#                   Can be anything you want (spaces are fine).
#   "node_id"     - the confirmed working NodeId (found via browse_opcua.py) -
#                   must point at the actual Variable node, not a parent
#                   Object node, e.g. "ns=2;s=U02.FWEIGHT_A.Value".
#   "description" - free-text note for your own reference, shown in logs.
#
# To add a node: add one entry here. Nothing else in the file needs to change.
OPCUA_NODES = [
    {
        "field": "surge_weight",
        "node_id": "ns=2;s=U02.FWEIGHT_C.Value",
        "description": "Surge Vessel",
    },
    {
        "field": "permeate_pump_setpoint",
        "node_id": "ns=2;s=U02.SUBS_B.Output",
        "description": "Permeate Pump",
    },
]

# How often WE actively read the configured nodes from MFCS (ms). This also
# sets the save cadence for the combined document, since a save happens on
# every read cycle. Can't usefully be set faster than MFCS's own device
# polling rate (found under ADMINISTRATION -> DEVICES -> Polling rate),
# since the live values themselves won't have refreshed any faster than
# that regardless of how often we ask for them.
WEIGHT_POLL_INTERVAL_MS = 5000

# --- Flow sensors (Sensirion SHDLC) ---
# SLI-2000 - reports flow directly in uL/min, no conversion needed.
SLI_FLOW_SENSOR_PORT = "COM4"
SLI_FLOW_SENSOR_BAUDRATE = 115200
SLI_FLOW_SENSOR_DEVICE_ADDRESS = 0

# SLS - reports flow in mL/min, so it's divided by 1000 below to bring it
# in line with the SLI's uL/min units.
SLS_FLOW_SENSOR_PORT = "COM8"
SLS_FLOW_SENSOR_BAUDRATE = 115200
SLS_FLOW_SENSOR_DEVICE_ADDRESS = 0

# Number of raw flow readings averaged together for the moving average
# saved alongside each weight reading. Same window size is applied to
# both flow sensors.
MOVING_AVERAGE_WINDOW = 300

# --- Reconnect behavior (applies to both OPC UA and the flow sensor) ---
RECONNECT_DELAY_SECONDS = 1

# =============================================================================
# Implementation - shouldn't need to touch anything below this line
# =============================================================================

import asyncio
import logging
import threading
import time
import traceback
from collections import deque
from datetime import datetime, timezone
from typing import Optional

import serial
from asyncua import Client, ua
from pymongo import MongoClient
from pymongo.errors import PyMongoError

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("mfcs_flow_weight_logger")


# -----------------------------------------------------------------------
# Flow sensor driver: Sensirion SLI-2000 over SHDLC
# -----------------------------------------------------------------------

START_STOP = 0x7E
ESCAPE = 0x7D
ESCAPE_BYTES = {0x7E, 0x7D, 0x11, 0x13}


def _checksum(body: bytes) -> int:
    """Compute SHDLC checksum."""
    return (~sum(body)) & 0xFF


def _shdlc_escape(data: bytes) -> bytes:
    """Escape SHDLC payload bytes."""
    out = bytearray()
    for b in data:
        if b in ESCAPE_BYTES:
            out.append(ESCAPE)
            out.append(b ^ 0x20)
        else:
            out.append(b)
    return bytes(out)


def _shdlc_unescape(data: bytes) -> bytes:
    """Unescape SHDLC payload bytes."""
    out = bytearray()
    i = 0
    while i < len(data):
        b = data[i]
        if b == ESCAPE:
            if i + 1 >= len(data):
                raise ValueError("Dangling SHDLC escape byte.")
            out.append(data[i + 1] ^ 0x20)
            i += 2
        else:
            out.append(b)
            i += 1
    return bytes(out)


def _make_frame(addr: int, cmd: int, data: bytes = b"") -> bytes:
    """Build a complete SHDLC frame."""
    body = bytes([addr, cmd, len(data)]) + data
    chk = _checksum(body)
    stuffed = _shdlc_escape(body + bytes([chk]))
    return bytes([START_STOP]) + stuffed + bytes([START_STOP])


def _read_frame(ser: "serial.Serial", timeout: float = 1.5) -> bytes:
    """Read one complete SHDLC frame."""
    t0 = time.time()

    while True:
        if time.time() - t0 > timeout:
            raise TimeoutError("Timed out waiting for SHDLC frame start.")
        b = ser.read(1)
        if b == bytes([START_STOP]):
            break

    frame = bytearray([START_STOP])

    while True:
        if time.time() - t0 > timeout:
            raise TimeoutError(f"Incomplete SHDLC frame: {bytes(frame)!r}")
        b = ser.read(1)
        if not b:
            continue
        frame.extend(b)
        if b == bytes([START_STOP]):
            return bytes(frame)


def _parse_frame(frame: bytes) -> dict:
    """Parse one SHDLC frame."""
    if len(frame) < 2 or frame[0] != START_STOP or frame[-1] != START_STOP:
        raise ValueError(f"Bad SHDLC frame wrapper: {frame!r}")

    inner = _shdlc_unescape(frame[1:-1])

    if len(inner) < 5:
        raise ValueError(f"SHDLC frame too short after unescape: {inner!r}")

    addr = inner[0]
    cmd = inner[1]
    state = inner[2]
    n = inner[3]
    expected_len = 4 + n + 1

    if len(inner) != expected_len:
        raise ValueError(
            f"Unexpected SHDLC length: got {len(inner)}, expected {expected_len}, inner={inner!r}"
        )

    data = inner[4 : 4 + n]
    chk = inner[4 + n]

    if chk != _checksum(inner[:-1]):
        raise ValueError(f"Bad SHDLC checksum: {inner!r}")

    return {"addr": addr, "cmd": cmd, "state": state, "data": data}


class SLI2000:
    """Minimal Sensirion SLI-2000 reader over SCC1 RS485/USB using SHDLC."""

    CMD_GET_SENSOR_STATUS = 0x30
    CMD_START_SINGLE_MEASUREMENT = 0x31
    CMD_GET_SINGLE_MEASUREMENT = 0x32
    CMD_GET_MEASUREMENT_TYPE = 0x40
    CMD_SET_MEASUREMENT_TYPE = 0x40
    CMD_GET_UNIT = 0x52
    CMD_GET_SCALE_FACTOR = 0x53

    STATE_OK = 0x00
    STATE_BUSY = 0x20

    MEAS_TYPE_FLOW = 0x00

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        device_address: int = 0x00,
        timeout: float = 0.1,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.device_address = device_address
        self.timeout = timeout
        self.ser: Optional["serial.Serial"] = None
        self.scale_factor: Optional[int] = None
        self.unit_code: Optional[int] = None

    def open(self) -> None:
        if self.ser is None or not self.ser.is_open:
            self.ser = serial.Serial(self.port, self.baudrate, timeout=self.timeout)

    def close(self) -> None:
        if self.ser is not None and self.ser.is_open:
            self.ser.close()

    def __enter__(self) -> "SLI2000":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def transact(self, cmd: int, data: bytes = b"") -> dict:
        """Send one SHDLC command and return parsed response."""
        if self.ser is None or not self.ser.is_open:
            raise RuntimeError("Serial port is not open.")

        tx = _make_frame(self.device_address, cmd, data)
        self.ser.reset_input_buffer()
        self.ser.write(tx)
        rx = _read_frame(self.ser)
        return _parse_frame(rx)

    def get_measurement_type(self) -> int:
        r = self.transact(self.CMD_GET_MEASUREMENT_TYPE)
        if r["state"] != self.STATE_OK or len(r["data"]) != 1:
            raise RuntimeError(f"Failed to get measurement type: {r}")
        return r["data"][0]

    def set_flow_mode(self) -> None:
        r = self.transact(self.CMD_SET_MEASUREMENT_TYPE, bytes([self.MEAS_TYPE_FLOW]))
        if r["state"] != self.STATE_OK:
            raise RuntimeError(f"Failed to set flow mode: {r}")

    def get_scale_factor(self) -> int:
        r = self.transact(self.CMD_GET_SCALE_FACTOR)
        if r["state"] != self.STATE_OK or len(r["data"]) != 2:
            raise RuntimeError(f"Failed to get scale factor: {r}")
        self.scale_factor = int.from_bytes(r["data"], byteorder="big", signed=False)
        return self.scale_factor

    def initialize(self) -> None:
        """Ensure flow mode is active and cache the scale factor."""
        self.set_flow_mode()
        time.sleep(0.05)  # let the sensor settle after mode change
        self.get_scale_factor()

    def start_single_measurement(self) -> None:
        r = self.transact(self.CMD_START_SINGLE_MEASUREMENT)
        if r["state"] != self.STATE_OK:
            raise RuntimeError(f"Failed to start single measurement: {r}")

    def get_single_measurement_raw(self) -> Optional[int]:
        r = self.transact(self.CMD_GET_SINGLE_MEASUREMENT)
        if r["state"] != self.STATE_OK:
            raise RuntimeError(f"Failed to get single measurement: {r}")
        if len(r["data"]) == 0:
            return None
        if len(r["data"]) != 2:
            raise RuntimeError(f"Unexpected single-measurement payload: {r}")
        return int.from_bytes(r["data"], byteorder="big", signed=True)

    def read_flow(self, poll_interval: float = 0.01, max_polls: int = 100) -> float:
        """Trigger and read one flow value."""
        if self.scale_factor is None:
            self.get_scale_factor()

        self.start_single_measurement()

        for _ in range(max_polls):
            time.sleep(poll_interval)
            raw = self.get_single_measurement_raw()
            if raw is not None:
                return raw / self.scale_factor

        raise TimeoutError("Timed out waiting for flow measurement.")


# -----------------------------------------------------------------------
# Background flow-reading thread with moving average
# -----------------------------------------------------------------------


class FlowReader:
    """
    Continuously reads the flow sensor in a background thread and keeps a
    moving average over the last MOVING_AVERAGE_WINDOW readings. Call
    .latest() from any other thread to get a thread-safe snapshot.
    """

    def __init__(
        self,
        port: str,
        baudrate: int,
        device_address: int,
        window_size: int,
        unit_divisor: float = 1.0,
    ):
        self._port = port
        self._baudrate = baudrate
        self._device_address = device_address
        self._unit_divisor = unit_divisor
        self._window = deque(maxlen=window_size)
        self._lock = threading.Lock()
        self._latest_flow: Optional[float] = None
        self._latest_ma: Optional[float] = None
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                with SLI2000(
                    self._port,
                    baudrate=self._baudrate,
                    device_address=self._device_address,
                ) as sensor:
                    sensor.initialize()
                    logger.info(
                        f"Flow sensor on {self._port} connected and initialized."
                    )
                    while not self._stop_event.is_set():
                        flow = sensor.read_flow() / self._unit_divisor
                        with self._lock:
                            self._window.append(flow)
                            self._latest_flow = flow
                            self._latest_ma = sum(self._window) / len(self._window)
            except Exception as e:
                logger.warning(
                    f"Flow sensor on {self._port} error ({e}). Retrying in {RECONNECT_DELAY_SECONDS}s..."
                )
                time.sleep(RECONNECT_DELAY_SECONDS)

    def latest(self):
        """Return (latest_flow, moving_average_flow); either may be None if no reading yet."""
        with self._lock:
            return self._latest_flow, self._latest_ma


# -----------------------------------------------------------------------
# OPC UA node polling -> combined MongoDB write
# -----------------------------------------------------------------------


def save_reading(
    mongo_collection,
    resolved_nodes: list,
    data_values: list,
    sli_flow_reader: FlowReader,
    sls_flow_reader: FlowReader,
) -> None:
    """
    Build the combined document from one read of every configured OPC UA
    node + the current flow averages from both flow sensors, and save it.

    resolved_nodes: list of dicts (from OPCUA_NODES, plus "node"/"browse_name"
                     added once connected) - see run_opcua().
    data_values:     list of ua.DataValue, same order/length as resolved_nodes,
                     one per node.read_data_value() result this cycle.
    """
    recorded_at = datetime.now(timezone.utc)
    sli_flow, sli_flow_ma = sli_flow_reader.latest()
    sls_flow, sls_flow_ma = sls_flow_reader.latest()

    doc = {
        "time": recorded_at,
        # "setpoint": -1,
        "sli_flow_uL_min": sli_flow,
        "sli_flow_moving_avg_uL_min": sli_flow_ma,
        "sls_flow_uL_min": sls_flow,
        "sls_flow_moving_avg_uL_min": sls_flow_ma,
        "flow_moving_avg_window": MOVING_AVERAGE_WINDOW,
    }

    # Node metadata (node id + server timestamp) is kept separate from the
    # values themselves so the top-level value fields stay exactly what you
    # named them in OPCUA_NODES, regardless of how many nodes are configured.
    node_meta = {}
    summary_parts = []

    for cfg, dv in zip(resolved_nodes, data_values):
        field = cfg["field"]
        value = dv.Value.Value
        doc[field] = value
        node_meta[field] = {
            "node_id": cfg["node_id"],
            "server_timestamp": dv.SourceTimestamp,
            "description": cfg["description"],
        }
        summary_parts.append(f"{field}={value!r}")

    doc["_nodes"] = node_meta

    try:
        mongo_collection.insert_one(doc)
        summary_parts.append(f"sli_flow={sli_flow!r}")
        summary_parts.append(f"sli_flow_ma={sli_flow_ma!r}")
        summary_parts.append(f"sls_flow={sls_flow!r}")
        summary_parts.append(f"sls_flow_ma={sls_flow_ma!r}")
        logger.info("Saved: " + "  ".join(summary_parts))
    except PyMongoError as e:
        logger.error(f"Failed to write to MongoDB: {e}")


async def run_opcua(
    mongo_collection, sli_flow_reader: FlowReader, sls_flow_reader: FlowReader
) -> None:
    if not OPCUA_NODES:
        raise SystemExit(
            "OPCUA_NODES is empty in the CONFIGURATION block at the top of this "
            "file. Add at least one {'field': ..., 'node_id': ...} entry. Use "
            "browse_opcua.py to find NodeIds."
        )

    poll_interval_seconds = WEIGHT_POLL_INTERVAL_MS / 1000.0

    while True:
        try:
            logger.info(f"Connecting to OPC UA server: {OPCUA_ENDPOINT}")
            client = Client(url=OPCUA_ENDPOINT)

            if OPCUA_USERNAME:
                client.set_user(OPCUA_USERNAME)
                client.set_password(OPCUA_PASSWORD)

            async with client:
                logger.info("Connected to OPC UA server.")

                # Resolve every configured node once per connection and keep
                # the asyncua Node objects around for the polling loop below.
                resolved_nodes = []
                for cfg in OPCUA_NODES:
                    node = client.get_node(cfg["node_id"])
                    browse_name = (await node.read_browse_name()).Name
                    resolved_nodes.append(
                        {**cfg, "node": node, "browse_name": browse_name}
                    )
                    logger.info(
                        f"Resolved '{cfg['field']}' -> {browse_name} ({cfg['node_id']})"
                        + (
                            f"  [{cfg['description']}]"
                            if cfg.get("description")
                            else ""
                        )
                    )

                logger.info(
                    f"Polling {len(resolved_nodes)} node(s) every {poll_interval_seconds:g}s."
                )

                while True:
                    loop_start = time.monotonic()

                    # Read every node concurrently rather than one await per
                    # node in sequence. Let read errors (e.g. dropped session)
                    # propagate to the outer except blocks below, which
                    # trigger a reconnect - only the Mongo write itself is
                    # caught locally, inside save_reading().
                    data_values = await asyncio.gather(
                        *(rn["node"].read_data_value() for rn in resolved_nodes)
                    )

                    save_reading(
                        mongo_collection,
                        resolved_nodes,
                        data_values,
                        sli_flow_reader,
                        sls_flow_reader,
                    )

                    elapsed = time.monotonic() - loop_start
                    await asyncio.sleep(max(0.0, poll_interval_seconds - elapsed))

        except (ConnectionError, ua.UaError, OSError) as e:
            logger.warning(
                f"OPC UA connection lost ({e}). Retrying in {RECONNECT_DELAY_SECONDS}s..."
            )
            await asyncio.sleep(RECONNECT_DELAY_SECONDS)
        except KeyboardInterrupt:
            raise
        except Exception:
            logger.error("Unexpected OPC UA error - full details below:")
            traceback.print_exc()
            await asyncio.sleep(RECONNECT_DELAY_SECONDS)


def main() -> None:
    mongo_client = MongoClient(MONGO_URI)
    mongo_collection = mongo_client[MONGO_DATABASE][MONGO_COLLECTION]
    mongo_collection.create_index("time")
    logger.info("Connected to MongoDB.")

    sli_flow_reader = FlowReader(
        SLI_FLOW_SENSOR_PORT,
        SLI_FLOW_SENSOR_BAUDRATE,
        SLI_FLOW_SENSOR_DEVICE_ADDRESS,
        MOVING_AVERAGE_WINDOW,
        unit_divisor=-1,
    )
    sli_flow_reader.start()
    logger.info(
        f"SLI flow sensor reader started on {SLI_FLOW_SENSOR_PORT} "
        f"(moving average window = {MOVING_AVERAGE_WINDOW})."
    )

    sls_flow_reader = FlowReader(
        SLS_FLOW_SENSOR_PORT,
        SLS_FLOW_SENSOR_BAUDRATE,
        SLS_FLOW_SENSOR_DEVICE_ADDRESS,
        MOVING_AVERAGE_WINDOW,
        unit_divisor=0.001,  # sensor reports mL/min; convert to uL/min
    )
    sls_flow_reader.start()
    logger.info(
        f"SLS flow sensor reader started on {SLS_FLOW_SENSOR_PORT} "
        f"(moving average window = {MOVING_AVERAGE_WINDOW})."
    )

    try:
        asyncio.run(run_opcua(mongo_collection, sli_flow_reader, sls_flow_reader))
    except KeyboardInterrupt:
        logger.info("Stopped by user.")
    finally:
        sli_flow_reader.stop()
        sls_flow_reader.stop()


if __name__ == "__main__":
    main()
