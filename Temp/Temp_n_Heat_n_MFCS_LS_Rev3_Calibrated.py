import os
import time
import struct
import logging
import serial
import asyncio
import threading
from datetime import datetime, timezone

from redis import Redis
from pymongo import MongoClient
from pyModbusTCP.client import ModbusClient
from asyncua import Client, ua

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ATF_PLC = os.environ.get("ATF_PLC", "10.20.20.17")
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "Temp-Logger-Test-02")
MONGO_DB_CONNECTION = os.environ.get(
    "MONGO_DB_CONNECTION",
    "mongodb://biopal:cho@10.20.18.70:27117/mydb?authSource=admin",
)

BAUD = 19200
PORT = os.environ.get("COM_PORT", "COM3")
MONGO_URL = os.environ.get("MONGO_URL", "mongodb://localhost:27117")
REDIS_URL = os.environ.get("REDIS_URL", "127.0.0.1")

# calibration values (added to raw float reading)
T1_cali = 0.285
T2_cali = 0.673
T3_cali = 0.575
T4_cali = 0.635

# ---------------------------------------------------------------------------
# Column-heater calibration
#
# Empirical relationship supplied from calibration:
#
#     heater error, y = 0.15*x - 3.52
#     sensor temperature = heater temperature - y
#
# Therefore:
#
#     sensor temperature = 0.85 * heater temperature + 3.52
#
# Redis now represents the DESIRED SENSOR/PROCESS TEMPERATURE. Before sending
# a setpoint to the MonoSleeve, the code applies the inverse calibration:
#
#     heater setpoint = (desired sensor temperature - 3.52) / 0.85
#
# Example:
#     desired sensor temperature = 37.0 C
#     heater command             = 39.388... C
#
# Keep the original heater-command safety limits. Because Redis is now in
# sensor-temperature units, its allowed range is derived from these limits.
HEATER_MIN_SETPOINT_C = 15.0
HEATER_MAX_SETPOINT_C = 85.0

HEATER_TO_SENSOR_SLOPE = 0.85
HEATER_TO_SENSOR_INTERCEPT = 3.52


def heater_to_sensor_temp(heater_temp_c: float) -> float:
    """Convert a heater temperature/setpoint to its sensor-equivalent temperature."""
    return (
        HEATER_TO_SENSOR_SLOPE * heater_temp_c
        + HEATER_TO_SENSOR_INTERCEPT
    )


def sensor_to_heater_setpoint(sensor_temp_c: float) -> float:
    """Convert the desired sensor/process temperature to the required heater setpoint."""
    return (
        sensor_temp_c - HEATER_TO_SENSOR_INTERCEPT
    ) / HEATER_TO_SENSOR_SLOPE


# Valid Redis range after accounting for the original 15-85 C heater limits.
MIN_SENSOR_SETPOINT_C = heater_to_sensor_temp(HEATER_MIN_SETPOINT_C)
MAX_SENSOR_SETPOINT_C = heater_to_sensor_temp(HEATER_MAX_SETPOINT_C)

# Modbus holding-register addresses for T1..T4 (2 registers each, packed as a float)
TEMP_REGISTERS = {
    "t1": (28672, T1_cali),
    "t2": (28674, T2_cali),
    "t3": (28676, T3_cali),
    "t4": (28678, T4_cali),
}

# ---------------------------------------------------------------------------
# MFCS 4 OPC UA
#
# These are actively POLLED with node.read_data_value(), matching the
# SLIxSLSxMFCS logger. This deliberately does not use an OPC UA subscription,
# so MFCS deadband/event filtering cannot create long gaps in the recorded data.
# ---------------------------------------------------------------------------
OPCUA_ENDPOINT = os.environ.get("OPCUA_ENDPOINT", "opc.tcp://10.20.18.60:4840")
OPCUA_USERNAME = os.environ.get("OPCUA_USERNAME", "")
OPCUA_PASSWORD = os.environ.get("OPCUA_PASSWORD", "")

# Add/remove MFCS values here. No other code changes are required.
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

# MFCS is polled independently from the temperature/heater loop.
# The latest successful MFCS reading is attached to every temperature document.
MFCS_POLL_INTERVAL_MS = int(os.environ.get("MFCS_POLL_INTERVAL_MS", "5000"))
MFCS_RECONNECT_DELAY_SECONDS = float(
    os.environ.get("MFCS_RECONNECT_DELAY_SECONDS", "1")
)


def timestamp():
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


# ---------------------------------------------------------------------------
# PLC temperature reading (single-shot; was previously an infinite loop that
# crashed on its first iteration due to an undefined `obs_count`).
# ---------------------------------------------------------------------------
def read_plc_temps(plc: ModbusClient) -> dict:
    """Take one reading of T1-T4 from the PLC. Returns a dict with a UTC
    timestamp plus t1..t4 (float, or 'none' if that channel failed)."""
    observation = {"time": datetime.now(timezone.utc)}

    for name, (address, cal) in TEMP_REGISTERS.items():
        try:
            registers = plc.read_holding_registers(address, 2)
            packed_bytes = struct.pack("HH", *registers)
            observation[name] = struct.unpack("f", packed_bytes)[0] + cal
        except Exception:
            logging.error(f"Failed to get Temp {name}")
            observation[name] = "none"

    return observation


# ---------------------------------------------------------------------------
# MFCS OPC UA reader
# ---------------------------------------------------------------------------
class MFCSReader:
    """
    Poll configured MFCS OPC UA nodes in a background thread.

    The temperature/heater loop remains synchronous and independent. If MFCS
    disconnects, this reader retries in the background while temperature
    logging and heater control continue normally.

    latest() returns:
        values:       {"surge_weight": ..., "permeate_pump_setpoint": ...}
        node_meta:    per-node NodeId / server timestamp / description
        polled_at:    UTC time when the latest successful group read completed
    """

    def __init__(self, endpoint, nodes, poll_interval_ms):
        self._endpoint = endpoint
        self._nodes_cfg = nodes
        self._poll_interval_seconds = poll_interval_ms / 1000.0

        self._lock = threading.Lock()
        self._latest_values = {}
        self._latest_node_meta = {}
        self._latest_polled_at = None

        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._thread_main,
            name="MFCS-OPCUA-Reader",
            daemon=True,
        )

    def start(self):
        if not self._nodes_cfg:
            logging.warning("OPCUA_NODES is empty; MFCS logging is disabled.")
            return

        self._thread.start()
        logging.info(
            "MFCS reader started: %d node(s), %.3f s polling interval.",
            len(self._nodes_cfg),
            self._poll_interval_seconds,
        )

    def stop(self):
        self._stop_event.set()

        if self._thread.is_alive():
            self._thread.join(
                timeout=max(5.0, self._poll_interval_seconds + 2.0)
            )

    def latest(self):
        """Return a thread-safe snapshot of the latest successful MFCS read."""
        with self._lock:
            return (
                dict(self._latest_values),
                {k: dict(v) for k, v in self._latest_node_meta.items()},
                self._latest_polled_at,
            )

    def _thread_main(self):
        try:
            asyncio.run(self._run_async())
        except Exception:
            logging.exception("MFCS reader thread stopped unexpectedly.")

    async def _run_async(self):
        while not self._stop_event.is_set():
            try:
                logging.info("Connecting to MFCS OPC UA server: %s", self._endpoint)
                client = Client(url=self._endpoint)

                if OPCUA_USERNAME:
                    client.set_user(OPCUA_USERNAME)
                    client.set_password(OPCUA_PASSWORD)

                async with client:
                    logging.info("Connected to MFCS OPC UA server.")

                    # Resolve nodes once for this connection.
                    resolved_nodes = []
                    for cfg in self._nodes_cfg:
                        node = client.get_node(cfg["node_id"])
                        browse_name = (await node.read_browse_name()).Name
                        resolved_nodes.append({**cfg, "node": node})

                        logging.info(
                            "Resolved MFCS '%s' -> %s (%s)%s",
                            cfg["field"],
                            browse_name,
                            cfg["node_id"],
                            (
                                f" [{cfg['description']}]"
                                if cfg.get("description")
                                else ""
                            ),
                        )

                    # Active polling loop. Reads all configured nodes concurrently.
                    while not self._stop_event.is_set():
                        loop_start = time.monotonic()

                        data_values = await asyncio.gather(
                            *(
                                item["node"].read_data_value()
                                for item in resolved_nodes
                            )
                        )

                        polled_at = datetime.now(timezone.utc)
                        values = {}
                        node_meta = {}
                        summary_parts = []

                        for cfg, dv in zip(resolved_nodes, data_values):
                            field = cfg["field"]
                            value = dv.Value.Value

                            values[field] = value
                            node_meta[field] = {
                                "node_id": cfg["node_id"],
                                "server_timestamp": dv.SourceTimestamp,
                                "description": cfg.get("description", ""),
                            }
                            summary_parts.append(f"{field}={value!r}")

                        with self._lock:
                            self._latest_values = values
                            self._latest_node_meta = node_meta
                            self._latest_polled_at = polled_at

                        logging.info(
                            "MFCS poll: %s",
                            "  ".join(summary_parts),
                        )

                        elapsed = time.monotonic() - loop_start
                        sleep_seconds = max(
                            0.0,
                            self._poll_interval_seconds - elapsed,
                        )

                        # Sleep in short chunks so Ctrl+C can stop cleanly
                        # instead of waiting the full poll interval.
                        sleep_end = time.monotonic() + sleep_seconds
                        while (
                            not self._stop_event.is_set()
                            and time.monotonic() < sleep_end
                        ):
                            await asyncio.sleep(
                                min(0.25, sleep_end - time.monotonic())
                            )

            except asyncio.CancelledError:
                raise
            except (ConnectionError, ua.UaError, OSError) as e:
                logging.warning(
                    "MFCS OPC UA connection lost (%s). Retrying in %.1f s...",
                    e,
                    MFCS_RECONNECT_DELAY_SECONDS,
                )
            except Exception:
                logging.exception(
                    "Unexpected MFCS OPC UA error. Retrying in %.1f s...",
                    MFCS_RECONNECT_DELAY_SECONDS,
                )

            # Reconnect delay that also respects shutdown.
            delay_end = time.monotonic() + MFCS_RECONNECT_DELAY_SECONDS
            while (
                not self._stop_event.is_set()
                and time.monotonic() < delay_end
            ):
                await asyncio.sleep(min(0.25, delay_end - time.monotonic()))


# ---------------------------------------------------------------------------
# Serial heater controller
# ---------------------------------------------------------------------------
class MonoSleeve:
    def __init__(self, port=PORT, baudrate=BAUD):
        self.ser = serial.Serial(
            port,
            baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=1,
        )
        time.sleep(1)
        print(f"[{timestamp()}] Connected to {port}")

    def _checksum(self, payload: str) -> str:
        return f"{sum(payload.encode()) % 256:02x}"

    def _build_command(self, payload: str) -> bytes:
        return f"*{payload}{self._checksum(payload)}\r".encode("ascii")

    def _send(self, payload: str) -> bytes:
        self.ser.reset_input_buffer()
        cmd = self._build_command(payload)
        self.ser.write(cmd)
        time.sleep(0.2)
        return self.ser.read_until(b"^")

    def _parse_response(self, rx: bytes):
        try:
            if not (rx.startswith(b"*") and rx.endswith(b"^")):
                return None
            body = rx[1:-1]
            data = body[:-2]
            return int(data.decode(), 16)
        except Exception as e:
            print("Parse error:", e)
            return None

    def _read_scaled(self, payload: str, scale: float = 1.0):
        raw = self._parse_response(self._send(payload))
        if raw is None:
            return None
        return raw / scale

    def read_temperature(self):
        return self._read_scaled("010000", 100.0)

    def read_column(self):
        return {
            "timestamp": timestamp(),
            "sensor_temp": self._read_scaled("010000", 100.0),
            "current_counts": self._read_scaled("030000", 1.0),
            "pcb_temp": self._read_scaled("040000", 100.0),
            "setpoint": self._read_scaled("050000", 100.0),
            "heater_output": self._read_scaled("080000", 230.4),
        }

    def print_column(self, column: dict):
        print("---------------------------------------------------")
        print(f"Time----------------: {column['timestamp']}")
        print(f"Temp----------------: {column['sensor_temp']:.2f} °C")
        print(f"CurrentCount--------: {column['current_counts']:.2f}")
        print(f"PCBTemp-------------: {column['pcb_temp']:.2f} °C")
        print(f"Setpoint------------: {column['setpoint']:.2f} °C")
        print(f"HeaterOut-----------: {column['heater_output']:.2f} %")

    def monitor_column(self, interval=1.0):
        column = self.read_column()
        if column is None:
            print("Column: no response")
            return None
        self.print_column(column)
        time.sleep(interval)
        return column

    def read_setpoint(self):
        return self._read_scaled("050000", 100.0)

    def read_output(self):
        return self._read_scaled("080000", 230.4)

    def set_temperature(self, temp_c):
        value = int(round(temp_c * 10))
        temp_hex = f"{value:04x}"
        responses = []
        responses.append(self._send(f"78{temp_hex}"))
        time.sleep(0.05)
        responses.append(self._send("1f0003"))
        return responses

    def close(self):
        self.ser.close()
        print(f"[{timestamp()}] Connection closed")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    r = Redis(REDIS_URL, decode_responses=True)
    var = "TempTesting"

    mongo_client = MongoClient(MONGO_DB_CONNECTION)
    mongo_db = mongo_client["Temp-Data"]
    mongo_collection = mongo_db["Testy"]

    # PLC temp-logger collection/connection, set up ONCE (previously this was
    # reopened on every single call inside main(), every ~2 seconds, forever)
    plc_mongo_client = MongoClient(MONGO_DB_CONNECTION, port=27017)
    plc_collection = plc_mongo_client.get_database("ATF-Data").get_collection(
        COLLECTION_NAME
    )
    plc = ModbusClient(ATF_PLC)

    # MFCS runs independently so a lost OPC UA connection cannot interrupt
    # the existing temperature/heater control loop.
    mfcs_reader = MFCSReader(
        OPCUA_ENDPOINT,
        OPCUA_NODES,
        MFCS_POLL_INTERVAL_MS,
    )
    mfcs_reader.start()

    heater = MonoSleeve(PORT)

    obs_count = 0

    try:
        while True:
            observation = read_plc_temps(plc)

            logging.info(
                f"({obs_count}) - {observation['time']}: "
                f"t1: {observation['t1']}, t2: {observation['t2']}, "
                f"t3: {observation['t3']}, t4: {observation['t4']}"
            )
            obs_count += 1

            # write the raw PLC readings to their own collection
            plc_collection.insert_one(observation)

            column = heater.monitor_column(interval=2)
            if column is None:
                continue

            # The MonoSleeve reports its own heater setpoint here.
            current_heater_setpoint = column["setpoint"]

            # Redis now stores the desired SENSOR/PROCESS temperature, not the
            # raw MonoSleeve heater setpoint.
            try:
                RedisTemp = float(r.get(var))
            except (TypeError, ValueError):
                # If Redis is missing/invalid, initialize it to the
                # sensor-equivalent of the heater's present setpoint. This
                # prevents the calibration change from causing a sudden jump.
                RedisTemp = heater_to_sensor_temp(current_heater_setpoint)
                r.set(var, RedisTemp)

            # Preserve the original 15-85 C heater-command limits by converting
            # them into the corresponding allowable Redis/sensor range.
            if RedisTemp > MAX_SENSOR_SETPOINT_C:
                logging.warning(
                    "Requested sensor setpoint %.2f C exceeds calibrated maximum "
                    "%.2f C (heater limit %.2f C). Clamping Redis target.",
                    RedisTemp,
                    MAX_SENSOR_SETPOINT_C,
                    HEATER_MAX_SETPOINT_C,
                )
                RedisTemp = MAX_SENSOR_SETPOINT_C
                r.set(var, RedisTemp)
            elif RedisTemp < MIN_SENSOR_SETPOINT_C:
                logging.warning(
                    "Requested sensor setpoint %.2f C is below calibrated minimum "
                    "%.2f C (heater limit %.2f C). Clamping Redis target.",
                    RedisTemp,
                    MIN_SENSOR_SETPOINT_C,
                    HEATER_MIN_SETPOINT_C,
                )
                RedisTemp = MIN_SENSOR_SETPOINT_C
                r.set(var, RedisTemp)

            # Convert the desired sensor/process temperature into the heater
            # setpoint required by the empirical calibration.
            corrected_heater_setpoint = sensor_to_heater_setpoint(RedisTemp)

            if abs(corrected_heater_setpoint - current_heater_setpoint) > 0.05:
                print(
                    f"\nDesired sensor temperature: {RedisTemp:.2f} °C"
                    f"\nCurrent heater setpoint:   {current_heater_setpoint:.2f} °C"
                    f"\nCorrected heater setpoint: {corrected_heater_setpoint:.2f} °C"
                )
                responses = heater.set_temperature(corrected_heater_setpoint)
                print("Set responses:", responses)

            # Snapshot the latest successful MFCS poll. If MFCS has not
            # connected yet, mfcs_values will simply be empty and the existing
            # temperature logging still proceeds.
            mfcs_values, mfcs_node_meta, mfcs_polled_at = mfcs_reader.latest()

            combined_document = {
                "time": datetime.now(timezone.utc),
                "ColumnTemp": round(column["sensor_temp"], 2),
                # Actual setpoint reported by the MonoSleeve.
                "ColumnSetpoint": round(column["setpoint"], 2),
                "ColumnHeaterOutput": round(column["heater_output"], 2),

                # Calibrated control values:
                # RedisRequestedTemp is the desired sensor/process temperature.
                # CorrectedHeaterSetpoint is what we command to the heater.
                "RedisRequestedTemp": round(RedisTemp, 3),
                "CorrectedHeaterSetpoint": round(corrected_heater_setpoint, 3),
                "HeaterCalibrationCorrection": round(
                    corrected_heater_setpoint - RedisTemp, 3
                ),

                "t1": observation["t1"],
                "t2": observation["t2"],
                "t3": observation["t3"],
                "t4": observation["t4"],
            }

            # Keep MFCS values as top-level MongoDB fields, matching the
            # SLIxSLSxMFCS logger's dynamic OPCUA_NODES behavior.
            combined_document.update(mfcs_values)

            # Store MFCS metadata separately so the value fields stay simple.
            combined_document["_mfcs"] = {
                "polled_at": mfcs_polled_at,
                "poll_interval_ms": MFCS_POLL_INTERVAL_MS,
                "nodes": mfcs_node_meta,
            }

            mongo_collection.insert_one(combined_document)

    except KeyboardInterrupt:
        print("\nMonitoring stopped.")

    finally:
        mfcs_reader.stop()
        heater.close()
