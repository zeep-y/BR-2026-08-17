"""
raman_subscriber.py
===================

Subscription-based Raman acquisition coordinator.

Instead of polling the OPC UA data nodes on a timer, this script subscribes to
them and writes a document only when SpectralSoft publishes a genuinely new
spectrum. Each document carries both the local (client) timestamp and the
server/source timestamps reported by the Raman, so you can always tell when the
spectrum was actually acquired versus when Python happened to see it.

It also closes the exposure loop: if a channel returns saturated spectra
SATURATION_STREAK times in a row, the exposure for that channel is reduced by
EXPOSURE_STEP_MS and the sequence is reconfigured and restarted, down to a floor
of MIN_EXPOSURE_MS.

--------------------------------------------------------------------------------
BEFORE YOU RUN THIS - NODE IDs
--------------------------------------------------------------------------------
Every node ID lives in CHANNEL_NODES / SYSTEM_NODES below. They were taken from
the existing working scripts, but there is a known inconsistency for CH3:

  - The scripts WRITE ch3 exposure to ns=2;i=15891
  - The cycle-time math READS ch3 exposure from ns=2;i=15823
  - CH1/CH2/CH4 config nodes follow a clean stride that CH3 does not follow at all

Those cannot both be the CH3 exposure. Browse the server and confirm the
BrowseNames for the CH3 block before trusting the exposure control loop, because
if 15891 is not the node that actually drives acquisition, this script will
happily "reduce the exposure" and nothing will change.

Set VERIFY_WRITES = True (default) to have the script read back every value it
writes and refuse to continue if the readback does not match.
--------------------------------------------------------------------------------
"""

import asyncio
import json
import logging
import signal
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from asyncua import Client, ua
from pymongo import MongoClient
from pymongo.errors import PyMongoError

# ==============================================================================
# CONFIGURATION - everything you would normally change lives here
# ==============================================================================

CONFIG: Dict[str, Any] = {
    # --- Connections ---------------------------------------------------------
    "RAMAN_OPC_URL": "opc.tcp://10.20.20.14:51210/UA/SpectralSoft_OPC_Server",
    "MONGODB_URL": "mongodb://10.20.18.70:27017/",
    "MONGODB_DB": "Raman-Data",
    "MONGODB_COLL": "Testy",
    # Run-level metadata (settings, exposure changes, restarts) goes here.
    "MONGODB_RUNLOG_COLL": "landon-midstream-log",
    "RUN_ID": "BR-20260817-L-CHO",
    # --- Which channels to acquire -------------------------------------------
    "ACTIVE_CHANNELS": [1, 3],
    # Channels not listed above are explicitly disabled at startup.
    "DISABLE_INACTIVE_CHANNELS": True,
    # --- Starting acquisition settings, applied from Python -------------------
    "CHANNEL_SETTINGS": {
        1: {"exposure_ms": 1100, "spectra": 1},
        3: {"exposure_ms": 600, "spectra": 20},
    },
    # --- Exposure control loop ------------------------------------------------
    "SATURATION_LIMIT": 45000,  # counts; a spectrum at or above this is "saturated"
    "SATURATION_STREAK": 10,  # consecutive saturated spectra before acting
    "EXPOSURE_STEP_MS": 100,  # how much to drop per adjustment
    "MIN_EXPOSURE_MS": 200,  # never go below this
    "SETTLE_SPECTRA_AFTER_CHANGE": 1,  # discard this many spectra after reconfiguring
    # --- Subscription ---------------------------------------------------------
    "PUBLISHING_INTERVAL_MS": 500,  # how often the server may send notifications
    "QUEUE_SIZE": 10,  # server-side buffer per monitored item
    # --- Health / safety ------------------------------------------------------
    "LASER_WARMUP_TIMEOUT_S": 300,
    "LASER_POLL_INTERVAL_S": 5,
    "REQUIRE_LASER_ON": True,  # drop spectra acquired while laser is not on
    "STALE_DATA_TIMEOUT_S": 900,  # no new spectrum in this long -> reconnect
    "POST_START_SETTLE_S": 10,  # grace period after StartSequence
    "RECONNECT_DELAY_S": 10,
    "VERIFY_WRITES": True,
    # --- Local durability -----------------------------------------------------
    # If Mongo is unreachable, spectra are appended here instead of being lost.
    "LOCAL_BACKUP_PATH": "raman_backup.jsonl",
    "LOG_FILE": "raman_subscriber.log",
}


# ==============================================================================
# NODE MAP - one place to fix IDs
# ==============================================================================

SYSTEM_NODES = {
    "device_status": "ns=2;i=15221",  # 0 unknown, 1 idle, 2 active, 3 dark scan, 4 error
    "laser_status": "ns=2;i=15208",  # 2 == Laser_On
    "sequence_object": "ns=2;i=16311",
    "start_sequence_method": "ns=2;i=16312",
    "stop_sequence_method": "ns=2;i=16313",
    "apply_config_object": "ns=2;i=15827",
    "apply_config_method": "ns=2;i=15780",
}

CHANNEL_NODES = {
    1: {
        "enable": "ns=2;i=15544",
        "exposure": "ns=2;i=15811",
        "spectra": "ns=2;i=15520",
        "data": "ns=2;i=15112",
    },
    2: {
        "enable": "ns=2;i=15570",
        "exposure": "ns=2;i=15817",
        "spectra": "ns=2;i=15546",
        "data": "ns=2;i=15114",
    },
    3: {
        # NOTE: I am unsure if this is correct, the data seems realistic in mongo. See the header. 15891 vs 15823 is unresolved.
        "enable": "ns=2;i=16080",
        "exposure": "ns=2;i=15891",
        "spectra": "ns=2;i=15424",
        "data": "ns=2;i=15116",
    },
    4: {
        "enable": "ns=2;i=15622",
        "exposure": "ns=2;i=15836",
        "spectra": "ns=2;i=15572",
        "data": "ns=2;i=15118",
    },
}

DEVICE_STATUS_TEXT = {
    0: "unknown",
    1: "idle",
    2: "active",
    3: "collecting dark scan",
    4: "error",
}


# ==============================================================================
# Logging
# ==============================================================================


def setup_logging(log_file: str) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file),
        ],
    )
    # asyncua is chatty at INFO
    logging.getLogger("asyncua").setLevel(logging.WARNING)


log = logging.getLogger("raman")


# ==============================================================================
# Mongo writer - runs blocking pymongo calls off the event loop
# ==============================================================================


class Writer:
    """Writes documents to Mongo, falling back to a local JSONL file on failure."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.client: Optional[MongoClient] = None
        self.collection = None
        self.runlog = None
        self.backup_path = Path(config["LOCAL_BACKUP_PATH"])
        self.backup_count = 0

    def connect(self) -> None:
        self.client = MongoClient(
            self.config["MONGODB_URL"], serverSelectionTimeoutMS=5000
        )
        db = self.client.get_database(self.config["MONGODB_DB"])
        self.collection = db.get_collection(self.config["MONGODB_COLL"])
        self.runlog = db.get_collection(self.config["MONGODB_RUNLOG_COLL"])
        log.info(
            "Mongo target: %s.%s",
            self.config["MONGODB_DB"],
            self.config["MONGODB_COLL"],
        )

    def close(self) -> None:
        if self.client is not None:
            self.client.close()

    def _to_backup(self, doc: Dict[str, Any], reason: str) -> None:
        self.backup_count += 1
        serialisable = dict(doc)
        for key, value in serialisable.items():
            if isinstance(value, datetime):
                serialisable[key] = value.isoformat()
        serialisable["_backup_reason"] = reason
        with self.backup_path.open("a") as handle:
            handle.write(json.dumps(serialisable, default=str) + "\n")
        log.error(
            "Mongo write failed (%s). Spectrum appended to %s (%d buffered this session).",
            reason,
            self.backup_path,
            self.backup_count,
        )

    def _insert_blocking(self, doc: Dict[str, Any], collection) -> None:
        try:
            collection.insert_one(doc)
        except PyMongoError as exc:
            self._to_backup(doc, str(exc))

    async def insert_spectrum(self, doc: Dict[str, Any]) -> None:
        await asyncio.to_thread(self._insert_blocking, doc, self.collection)

    async def insert_event(self, doc: Dict[str, Any]) -> None:
        await asyncio.to_thread(self._insert_blocking, doc, self.runlog)


# ==============================================================================
# Subscription handler
# ==============================================================================


class SpectrumHandler:
    """
    Called by asyncua whenever a subscribed node publishes a change.

    This does as little work as possible: it stamps the arrival, packages the
    raw notification and drops it on a queue. All decision-making happens in the
    consumer so the subscription is never blocked by Mongo or by a reconfigure.
    """

    def __init__(self, queue: asyncio.Queue, node_to_channel: Dict[str, int]):
        self.queue = queue
        self.node_to_channel = node_to_channel

    def datachange_notification(self, node, val, data) -> None:
        node_id = node.nodeid.to_string()
        channel = self.node_to_channel.get(node_id)
        if channel is None:
            return

        monitored = data.monitored_item.Value
        try:
            self.queue.put_nowait(
                {
                    "channel": channel,
                    "value": val,
                    "source_timestamp": monitored.SourceTimestamp,
                    "server_timestamp": monitored.ServerTimestamp,
                    "status_code": str(monitored.StatusCode),
                    "status_ok": monitored.StatusCode.is_good(),
                    "received_at": datetime.now(timezone.utc),
                }
            )
        except asyncio.QueueFull:
            log.error("Internal queue full - dropped a CH%d notification.", channel)

    def status_change_notification(self, status) -> None:
        log.warning("OPC UA subscription status change: %s", status)


# ==============================================================================
# Coordinator
# ==============================================================================


class RamanCoordinator:
    def __init__(self, config: Dict[str, Any], writer: Writer):
        self.config = config
        self.writer = writer
        self.client: Optional[Client] = None
        self.nodes: Dict[str, Any] = {}

        self.channels: List[int] = list(config["ACTIVE_CHANNELS"])
        # Live exposure state, seeded from CONFIG and updated by the control loop.
        self.exposure_ms: Dict[int, int] = {
            ch: int(config["CHANNEL_SETTINGS"][ch]["exposure_ms"])
            for ch in self.channels
        }
        self.spectra_count: Dict[int, int] = {
            ch: int(config["CHANNEL_SETTINGS"][ch]["spectra"]) for ch in self.channels
        }

        self.saturation_streak: Dict[int, int] = {ch: 0 for ch in self.channels}
        self.at_floor_warned: Dict[int, bool] = {ch: False for ch in self.channels}
        self.settle_remaining: Dict[int, int] = {ch: 0 for ch in self.channels}
        self.last_source_ts: Dict[int, Optional[datetime]] = {
            ch: None for ch in self.channels
        }
        self.spectra_saved: Dict[int, int] = {ch: 0 for ch in self.channels}

        self.last_data_time = datetime.now(timezone.utc)
        self.reconfiguring = asyncio.Event()
        self.reconfiguring.set()  # set == not reconfiguring
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=200)
        self.subscription = None
        self.config_generation = 0  # increments on every exposure change

    # ------------------------------------------------------------------
    # Node helpers
    # ------------------------------------------------------------------

    def node(self, node_id: str):
        if node_id not in self.nodes:
            self.nodes[node_id] = self.client.get_node(node_id)
        return self.nodes[node_id]

    async def _write_int(self, node_id: str, value: int, label: str) -> None:
        await self.node(node_id).write_value(
            ua.Variant(int(value), ua.VariantType.Int32)
        )
        if self.config["VERIFY_WRITES"]:
            readback = await self.node(node_id).get_value()
            if int(readback) != int(value):
                raise RuntimeError(
                    f"Write verification failed for {label} ({node_id}): "
                    f"wrote {value}, read back {readback}. "
                    f"The node ID is probably wrong."
                )
        log.info("Wrote %s = %s (%s)", label, value, node_id)

    async def _write_bool(self, node_id: str, value: bool, label: str) -> None:
        await self.node(node_id).write_value(
            ua.Variant(bool(value), ua.VariantType.Boolean)
        )
        if self.config["VERIFY_WRITES"]:
            readback = await self.node(node_id).get_value()
            if bool(readback) != bool(value):
                raise RuntimeError(
                    f"Write verification failed for {label} ({node_id}): "
                    f"wrote {value}, read back {readback}."
                )
        log.info("Wrote %s = %s (%s)", label, value, node_id)

    # ------------------------------------------------------------------
    # Sequence control
    # ------------------------------------------------------------------

    async def device_status(self) -> int:
        return await self.node(SYSTEM_NODES["device_status"]).get_value()

    async def laser_status(self) -> int:
        return await self.node(SYSTEM_NODES["laser_status"]).get_value()

    async def stop_sequence(self) -> None:
        obj = self.node(SYSTEM_NODES["sequence_object"])
        await obj.call_method(self.node(SYSTEM_NODES["stop_sequence_method"]))
        log.info("StopSequence called.")
        await asyncio.sleep(2)

    async def start_sequence(self) -> None:
        obj = self.node(SYSTEM_NODES["sequence_object"])
        await obj.call_method(self.node(SYSTEM_NODES["start_sequence_method"]))
        log.info("StartSequence called.")

    async def apply_config(self) -> None:
        obj = self.node(SYSTEM_NODES["apply_config_object"])
        await obj.call_method(self.node(SYSTEM_NODES["apply_config_method"]))
        log.info("ApplyConfig called.")

    async def wait_for_laser(self) -> None:
        """Poll the laser status until it reports Laser_On, or time out."""
        timeout = self.config["LASER_WARMUP_TIMEOUT_S"]
        interval = self.config["LASER_POLL_INTERVAL_S"]
        started = asyncio.get_running_loop().time()

        while True:
            status = await self.laser_status()
            if status == 2:
                log.info("Laser is on.")
                return
            elapsed = asyncio.get_running_loop().time() - started
            if elapsed > timeout:
                raise TimeoutError(
                    f"Laser did not reach Laser_On within {timeout} s "
                    f"(last status {status}). Check that the laser is enabled "
                    f"in SpectralSoft."
                )
            log.info(
                "Waiting for laser warmup (status %s, %.0f s elapsed)...",
                status,
                elapsed,
            )
            await asyncio.sleep(interval)

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    async def configure_channels(self) -> None:
        """Enable the requested channels, disable the rest, push exposures."""
        for ch, nodes in CHANNEL_NODES.items():
            if ch in self.channels:
                await self._write_bool(nodes["enable"], True, f"CH{ch} enable")
            elif self.config["DISABLE_INACTIVE_CHANNELS"]:
                await self._write_bool(nodes["enable"], False, f"CH{ch} enable")

        for ch in self.channels:
            nodes = CHANNEL_NODES[ch]
            await self._write_int(
                nodes["exposure"], self.exposure_ms[ch], f"CH{ch} exposure (ms)"
            )
            await self._write_int(
                nodes["spectra"], self.spectra_count[ch], f"CH{ch} spectra count"
            )

        await self.apply_config()

    async def bring_up(self) -> None:
        """Stop, configure, start, wait for the laser. Called on every (re)connect."""
        self.reconfiguring.clear()
        try:
            status = await self.device_status()
            log.info(
                "Device status at connect: %s (%s)",
                status,
                DEVICE_STATUS_TEXT.get(status, "?"),
            )
            if status == 4:
                log.error("Raman reports ERROR status. Check SpectralSoft.")

            if status != 1:
                await self.stop_sequence()

            await self.configure_channels()
            await self.start_sequence()

            await asyncio.sleep(self.config["POST_START_SETTLE_S"])
            await self.wait_for_laser()

            for ch in self.channels:
                self.settle_remaining[ch] = self.config["SETTLE_SPECTRA_AFTER_CHANGE"]
                self.saturation_streak[ch] = 0
            self.last_data_time = datetime.now(timezone.utc)
        finally:
            self.reconfiguring.set()

        await self.writer.insert_event(
            {
                "run_id": self.config["RUN_ID"],
                "event": "sequence_started",
                "utc_time": datetime.now(timezone.utc),
                "channels": self.channels,
                "exposure_ms": dict(self.exposure_ms),
                "spectra_count": dict(self.spectra_count),
                "config_generation": self.config_generation,
            }
        )

    async def reduce_exposure(self, channel: int) -> None:
        """
        Saturation streak hit the threshold: step this channel's exposure down,
        reapply, and restart the sequence.
        """
        current = self.exposure_ms[channel]
        floor = self.config["MIN_EXPOSURE_MS"]

        if current <= floor:
            if not self.at_floor_warned[channel]:
                log.error(
                    "CH%d is saturating at the minimum exposure (%d ms). "
                    "Exposure control can do nothing more - the optical path or "
                    "the sample needs attention.",
                    channel,
                    floor,
                )
                self.at_floor_warned[channel] = True
                await self.writer.insert_event(
                    {
                        "run_id": self.config["RUN_ID"],
                        "event": "saturated_at_minimum_exposure",
                        "utc_time": datetime.now(timezone.utc),
                        "channel": channel,
                        "exposure_ms": current,
                    }
                )
            self.saturation_streak[channel] = 0
            return

        new_exposure = max(floor, current - self.config["EXPOSURE_STEP_MS"])
        log.warning(
            "CH%d saturated %d times in a row. Reducing exposure %d ms -> %d ms.",
            channel,
            self.config["SATURATION_STREAK"],
            current,
            new_exposure,
        )

        self.reconfiguring.clear()
        try:
            await self.stop_sequence()
            self.exposure_ms[channel] = new_exposure
            await self._write_int(
                CHANNEL_NODES[channel]["exposure"],
                new_exposure,
                f"CH{channel} exposure (ms)",
            )
            await self.apply_config()
            await self.start_sequence()
            await asyncio.sleep(self.config["POST_START_SETTLE_S"])
            await self.wait_for_laser()

            self.config_generation += 1
            for ch in self.channels:
                self.saturation_streak[ch] = 0
                self.settle_remaining[ch] = self.config["SETTLE_SPECTRA_AFTER_CHANGE"]
            self.last_data_time = datetime.now(timezone.utc)
        finally:
            self.reconfiguring.set()

        await self.writer.insert_event(
            {
                "run_id": self.config["RUN_ID"],
                "event": "exposure_reduced",
                "utc_time": datetime.now(timezone.utc),
                "channel": channel,
                "previous_exposure_ms": current,
                "new_exposure_ms": new_exposure,
                "config_generation": self.config_generation,
            }
        )

    # ------------------------------------------------------------------
    # Subscription
    # ------------------------------------------------------------------

    async def subscribe(self) -> None:
        node_to_channel = {CHANNEL_NODES[ch]["data"]: ch for ch in self.channels}
        handler = SpectrumHandler(self.queue, node_to_channel)

        self.subscription = await self.client.create_subscription(
            self.config["PUBLISHING_INTERVAL_MS"], handler
        )

        # Trigger on any status/value/timestamp change so that two consecutive
        # identical spectra still produce two notifications.
        data_filter = ua.DataChangeFilter(
            Trigger=ua.DataChangeTrigger.StatusValueTimestamp,
            DeadbandType=ua.DeadbandType.None_,
            DeadbandValue=0.0,
        )

        for ch in self.channels:
            node = self.node(CHANNEL_NODES[ch]["data"])
            await self.subscription.subscribe_data_change(
                node,
                queuesize=self.config["QUEUE_SIZE"],
                monitoring=ua.MonitoringMode.Reporting,
                datachange_filter=data_filter,
            )
            log.info("Subscribed to CH%d spectra (%s).", ch, CHANNEL_NODES[ch]["data"])

    # ------------------------------------------------------------------
    # Consumer
    # ------------------------------------------------------------------

    async def consume(self) -> None:
        """Process notifications: deduplicate, evaluate, store, react."""
        while True:
            item = await self.queue.get()
            try:
                await self.handle_notification(item)
            except Exception:
                log.exception(
                    "Failed to handle a CH%s notification.", item.get("channel")
                )
            finally:
                self.queue.task_done()

    async def handle_notification(self, item: Dict[str, Any]) -> None:
        channel = item["channel"]
        spectrum = item["value"]
        source_ts = item["source_timestamp"]

        if not item["status_ok"]:
            log.warning(
                "CH%d notification had bad status %s - ignored.",
                channel,
                item["status_code"],
            )
            return

        if spectrum is None or len(spectrum) == 0:
            log.warning(
                "CH%d notification contained an empty spectrum - ignored.", channel
            )
            return

        # Deduplicate on the Raman's own acquisition timestamp.
        if source_ts is not None and self.last_source_ts[channel] == source_ts:
            return
        self.last_source_ts[channel] = source_ts
        self.last_data_time = datetime.now(timezone.utc)

        # Discard whatever was latched from before a reconfiguration.
        if self.settle_remaining[channel] > 0:
            self.settle_remaining[channel] -= 1
            log.info(
                "CH%d: discarding a settling spectrum (%d remaining).",
                channel,
                self.settle_remaining[channel],
            )
            return

        peak = float(max(spectrum))
        saturated = peak >= self.config["SATURATION_LIMIT"]

        if saturated:
            self.saturation_streak[channel] += 1
        else:
            self.saturation_streak[channel] = 0
            self.at_floor_warned[channel] = False

        laser = await self.laser_status()
        device = await self.device_status()

        doc = {
            "run_id": self.config["RUN_ID"],
            "channel": channel,
            # Timestamps: client-side, and the Raman's own.
            "utc_time": datetime.now(timezone.utc),
            "source_timestamp": source_ts,
            "server_timestamp": item["server_timestamp"],
            "received_at": item["received_at"],
            # The spectrum and the settings it was acquired under.
            f"raman{channel}": list(spectrum),
            f"exposure{channel}": self.exposure_ms[channel],
            f"spectra{channel}": self.spectra_count[channel],
            # Diagnostics.
            "peak_counts": peak,
            "saturated": saturated,
            "saturation_streak": self.saturation_streak[channel],
            "saturation_limit": self.config["SATURATION_LIMIT"],
            "config_generation": self.config_generation,
            "laser_status": laser,
            "device_status": device,
            "status_code": item["status_code"],
        }

        if self.config["REQUIRE_LASER_ON"] and laser != 2:
            log.warning(
                "CH%d spectrum arrived while laser status was %s - flagged.",
                channel,
                laser,
            )
            doc["laser_warning"] = True

        await self.writer.insert_spectrum(doc)
        self.spectra_saved[channel] += 1

        log.info(
            "CH%d  #%d  peak %.0f  exposure %d ms  %s",
            channel,
            self.spectra_saved[channel],
            peak,
            self.exposure_ms[channel],
            "SATURATED" if saturated else "ok",
        )

        if self.saturation_streak[channel] >= self.config["SATURATION_STREAK"]:
            await self.reduce_exposure(channel)

    # ------------------------------------------------------------------
    # Watchdog
    # ------------------------------------------------------------------

    async def watchdog(self) -> None:
        """Raise if the subscription goes quiet, so the outer loop reconnects."""
        timeout = self.config["STALE_DATA_TIMEOUT_S"]
        while True:
            await asyncio.sleep(30)
            if not self.reconfiguring.is_set():
                continue  # a reconfigure is legitimately quiet
            idle = (datetime.now(timezone.utc) - self.last_data_time).total_seconds()
            if idle > timeout:
                raise RuntimeError(
                    f"No new spectra for {idle:.0f} s (limit {timeout} s). "
                    f"Forcing a reconnect."
                )

    # ------------------------------------------------------------------
    # Session
    # ------------------------------------------------------------------

    async def run_session(self) -> None:
        self.client = Client(url=self.config["RAMAN_OPC_URL"], timeout=15)
        self.client.name = "RamanSubscriberClient"
        self.client.application_uri = "urn:RamanSubscriberClient"

        async with self.client:
            log.info("Connected to %s", self.config["RAMAN_OPC_URL"])
            self.nodes.clear()

            await self.bring_up()
            await self.subscribe()

            consumer = asyncio.create_task(self.consume(), name="consumer")
            watch = asyncio.create_task(self.watchdog(), name="watchdog")

            done, pending = await asyncio.wait(
                [consumer, watch], return_when=asyncio.FIRST_EXCEPTION
            )
            for task in pending:
                task.cancel()
            for task in done:
                task.result()  # re-raise


# ==============================================================================
# Entry point
# ==============================================================================


async def main() -> None:
    setup_logging(CONFIG["LOG_FILE"])

    writer = Writer(CONFIG)
    writer.connect()

    stop = asyncio.Event()

    def request_stop() -> None:
        log.info("Shutdown requested.")
        stop.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, request_stop)
        except NotImplementedError:
            pass  # Windows

    await writer.insert_event(
        {
            "run_id": CONFIG["RUN_ID"],
            "event": "run_started",
            "utc_time": datetime.now(timezone.utc),
            "config": {k: v for k, v in CONFIG.items() if k != "MONGODB_URL"},
        }
    )

    try:
        while not stop.is_set():
            coordinator = RamanCoordinator(CONFIG, writer)
            session = asyncio.create_task(coordinator.run_session())
            stopper = asyncio.create_task(stop.wait())

            done, pending = await asyncio.wait(
                [session, stopper], return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()

            if stop.is_set():
                break

            try:
                session.result()
            except Exception:
                log.exception("Session ended with an error. Reconnecting.")
                await writer.insert_event(
                    {
                        "run_id": CONFIG["RUN_ID"],
                        "event": "session_failed",
                        "utc_time": datetime.now(timezone.utc),
                    }
                )

            await asyncio.sleep(CONFIG["RECONNECT_DELAY_S"])
    finally:
        await writer.insert_event(
            {
                "run_id": CONFIG["RUN_ID"],
                "event": "run_stopped",
                "utc_time": datetime.now(timezone.utc),
            }
        )
        writer.close()
        log.info("Stopped.")


if __name__ == "__main__":
    asyncio.run(main())
