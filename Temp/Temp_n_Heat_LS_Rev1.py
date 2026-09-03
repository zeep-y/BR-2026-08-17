import os
import time
import struct
import logging
import serial
from datetime import datetime, timezone

from redis import Redis
from pymongo import MongoClient
from pyModbusTCP.client import ModbusClient

logging.basicConfig(level=logging.INFO)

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

# Modbus holding-register addresses for T1..T4 (2 registers each, packed as a float)
TEMP_REGISTERS = {
    "t1": (28672, T1_cali),
    "t2": (28674, T2_cali),
    "t3": (28676, T3_cali),
    "t4": (28678, T4_cali),
}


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

            current = column["setpoint"]

            try:
                RedisTemp = float(r.get(var))
            except (TypeError, ValueError):
                RedisTemp = current
                r.set(var, RedisTemp)

            # heater operating limits
            if RedisTemp > 85.0:
                RedisTemp = 85.0
                r.set(var, RedisTemp)
            elif RedisTemp < 15.0:
                RedisTemp = 15.0
                r.set(var, RedisTemp)

            if abs(RedisTemp - current) > 0.05:
                print(f"\nChanging setpoint from {current:.2f} to {RedisTemp:.2f} °C")
                responses = heater.set_temperature(RedisTemp)
                print("Set responses:", responses)

            mongo_collection.insert_one(
                {
                    "time": datetime.now(timezone.utc),
                    "ColumnTemp": round(column["sensor_temp"], 2),
                    "ColumnSetpoint": round(column["setpoint"], 2),
                    "ColumnHeaterOutput": round(column["heater_output"], 2),
                    "t1": observation["t1"],
                    "t2": observation["t2"],
                    "t3": observation["t3"],
                    "t4": observation["t4"],
                }
            )

    except KeyboardInterrupt:
        print("\nMonitoring stopped.")

    finally:
        heater.close()
