# Raman OPC UA subscriber: how it works

This describes [20260831_ramanXopcua_subscriber_rev1.py](20260831_ramanXopcua_subscriber_rev1.py) as written. It covers what the script does, how it does it, and where it behaves differently from what its comments suggest.

## Summary

The script connects to the Raman's SpectralSoft OPC UA server, configures and starts an acquisition sequence, and saves every new spectrum to MongoDB. It does three things beyond plain logging:

- **It subscribes instead of polling.** The server pushes a notification when a spectrum node changes, so each spectrum is saved once, with the Raman's own acquisition timestamp.
- **It lowers exposure when a channel saturates.** Ten saturated spectra in a row on a channel drops that channel's exposure by 100 ms and restarts the sequence, down to a 200 ms floor.
- **It recovers on its own.** If no new spectrum arrives for 15 minutes, or a session fails for any reason, it disconnects, waits 10 s, reconnects and starts the sequence again.

The script never commands the laser directly. It only reads the laser status node. The laser comes on as a consequence of `StartSequence`.

## The four parts

| Part | Job |
|---|---|
| `Writer` | Inserts documents into MongoDB. If an insert fails, appends the document to `raman_backup.jsonl` instead. |
| `SpectrumHandler` | Receives notifications from the OPC UA subscription, stamps the arrival time, and puts them on an internal queue. Does nothing else, so the subscription is never held up. |
| `RamanCoordinator` | Everything else for one connection: configuring channels, starting and stopping the sequence, processing spectra, exposure control, and the watchdog. |
| `main()` | The outer loop. Creates a fresh coordinator per connection and reconnects when a session ends. |

## Overall lifecycle

```mermaid
flowchart TD
    A[Script launched] --> B[Set up logging to console and raman_subscriber.log]
    B --> C[Create Mongo client]
    C --> D["Log run_started event with the full config"]
    D --> E[Create a new RamanCoordinator from CONFIG]
    E --> F[Connect to the OPC UA server]
    F --> G["bring_up: stop, configure, start, wait for laser"]
    G --> H[Subscribe to the data node of each active channel]
    H --> I[Run two tasks side by side]
    I --> J[Consumer: process each spectrum from the queue]
    I --> K[Watchdog: check every 30 s for stale data]
    J --> L{Session ended?}
    K --> L
    F -. connect fails .-> M
    G -. any step fails .-> M
    H -. subscribe fails .-> M
    L -- error raised --> M["Log session_failed event"]
    M --> N[Wait 10 s]
    N --> E
    L -- shutdown requested --> O["Log run_stopped event, close Mongo"]
    O --> P[Exit. The sequence is left running.]
```

Each reconnect builds a new coordinator from `CONFIG`, so exposures return to their starting values and the saved-spectrum counters restart at zero.

## Bring-up: runs on every connect

```mermaid
flowchart TD
    A[Read device status] --> B{Status is error?}
    B -- yes --> C[Log an error and carry on]
    B -- no --> D{Status is idle?}
    C --> D
    D -- no --> E[Call StopSequence, wait 2 s]
    D -- yes --> F
    E --> F[Write enable = true for active channels]
    F --> G[Write enable = false for all other channels]
    G --> H[Write exposure and spectra count for each active channel]
    H --> I{Readback matches each write?}
    I -- no --> X[Raise error. Session fails with the sequence stopped.]
    I -- yes --> J[Call ApplyConfig]
    J --> K[Call StartSequence]
    K --> L[Wait 10 s]
    L --> M{Laser status = 2 within 300 s? Polled every 5 s.}
    M -- no --> Y[Raise timeout. Session fails, reconnect retries.]
    M -- yes --> N[Mark 1 spectrum per channel to discard, reset saturation streaks]
    N --> O["Log sequence_started event"]
```

## Processing one spectrum

The subscription is created with a 500 ms publishing interval, a server-side queue of 10 per channel, and a trigger on status, value or timestamp change with no deadband. Two identical spectra in a row therefore still produce two notifications.

```mermaid
flowchart TD
    A[Server publishes a change on a channel data node] --> B[Handler stamps arrival time and queues it]
    B --> B2{Internal queue full at 200?}
    B2 -- yes --> B3[Drop it and log an error]
    B2 -- no --> C[Consumer takes the next item]
    C --> D{OPC status good?}
    D -- no --> Z1[Ignore, log a warning]
    D -- yes --> E{Spectrum empty?}
    E -- yes --> Z2[Ignore, log a warning]
    E -- no --> F{Same source timestamp as the last one on this channel?}
    F -- yes --> Z3[Ignore silently as a duplicate]
    F -- no --> G[Record it as new data. Resets the stale-data clock.]
    G --> H{Settling spectra left to discard?}
    H -- yes --> Z4[Discard it]
    H -- no --> I[Peak = highest count in the spectrum]
    I --> J{Peak >= 45000?}
    J -- yes --> K[Saturation streak + 1]
    J -- no --> L[Saturation streak = 0]
    K --> M[Read laser status and device status]
    L --> M
    M --> N{Laser status = 2?}
    N -- no --> O["Add laser_warning = true to the document"]
    N -- yes --> P
    O --> P[Insert the document into MongoDB]
    P --> Q{Insert succeeded?}
    Q -- no --> R[Append to raman_backup.jsonl]
    Q -- yes --> S
    R --> S{Streak >= 10?}
    S -- yes --> T[Run exposure reduction]
    S -- no --> U[Done]
```

Any error raised while processing one spectrum is logged and that spectrum is skipped. It does not end the session.

## Exposure reduction

```mermaid
flowchart TD
    A[Channel hit 10 saturated spectra in a row] --> B{Exposure already at 200 ms?}
    B -- yes --> C["Log an error and a saturated_at_minimum_exposure event, once"]
    C --> D[Reset streak. No restart.]
    B -- no --> E[New exposure = current - 100 ms, not below 200 ms]
    E --> F[Call StopSequence, wait 2 s]
    F --> G[Write the new exposure and verify the readback]
    G --> H[Call ApplyConfig]
    H --> I[Call StartSequence]
    I --> J[Wait 10 s, then wait for laser status = 2]
    J --> K[config_generation + 1]
    K --> L[Reset streaks on all channels, discard 1 spectrum per channel]
    L --> M["Log exposure_reduced event"]
    G -. write or readback fails .-> N[Error is logged. Sequence stays stopped.]
    H -. fails .-> N
    N --> O[Watchdog reconnects after 900 s with no data]
```

Only the saturating channel's exposure changes, but the restart affects every channel. From the starting values this allows up to 9 reductions on CH1 (1100 to 200 ms) and 4 on CH3 (600 to 200 ms). Exposure is never raised again.

## Watchdog

Every 30 s the watchdog compares the current time with the time of the last new spectrum. If the gap exceeds 900 s it raises an error, which ends the session and triggers a reconnect. It skips the check while a bring-up or exposure reduction is in progress. This is also the only mechanism that notices a dropped OPC UA connection.

## What gets saved

**Spectra** go to `Raman-Data.Testy`, one document per spectrum:

| Field | Meaning |
|---|---|
| `run_id`, `channel` | Run label and channel number |
| `raman{N}` | The spectrum, as a list |
| `exposure{N}`, `spectra{N}` | The exposure (ms) and spectra count the script believes were in force |
| `source_timestamp`, `server_timestamp` | Timestamps reported by the Raman |
| `received_at` | When the notification reached Python |
| `utc_time` | When the document was built |
| `peak_counts`, `saturated`, `saturation_streak`, `saturation_limit` | Saturation diagnostics |
| `config_generation` | Counts exposure reductions in this session |
| `laser_status`, `device_status` | Read when the spectrum was processed, not when it was acquired |
| `status_code` | OPC UA status of the notification |
| `laser_warning` | Present and true only if the laser was not on |

**Events** go to `Raman-Data.landon-midstream-log`: `run_started`, `sequence_started`, `exposure_reduced`, `saturated_at_minimum_exposure`, `session_failed`, `run_stopped`.

## Settings

| Setting | Value | Effect |
|---|---|---|
| `ACTIVE_CHANNELS` | 1, 3 | Channels enabled and subscribed. Channels 2 and 4 are disabled at each bring-up. |
| `CHANNEL_SETTINGS` | CH1: 1100 ms, 1 spectrum. CH3: 600 ms, 20 spectra. | Starting values written at each bring-up |
| `SATURATION_LIMIT` | 45000 counts | Peak at or above this counts as saturated |
| `SATURATION_STREAK` | 10 | Consecutive saturated spectra before reducing exposure |
| `EXPOSURE_STEP_MS` | 100 | Size of each reduction |
| `MIN_EXPOSURE_MS` | 200 | Exposure floor |
| `SETTLE_SPECTRA_AFTER_CHANGE` | 1 | Spectra discarded per channel after each start |
| `PUBLISHING_INTERVAL_MS` | 500 | Subscription publishing interval |
| `QUEUE_SIZE` | 10 | Server-side buffer per channel |
| `LASER_WARMUP_TIMEOUT_S` | 300 | How long to wait for the laser after a start |
| `LASER_POLL_INTERVAL_S` | 5 | Laser status polling interval while waiting |
| `STALE_DATA_TIMEOUT_S` | 900 | Silence that triggers a reconnect |
| `POST_START_SETTLE_S` | 10 | Pause after `StartSequence` |
| `RECONNECT_DELAY_S` | 10 | Pause before each reconnect |
| `VERIFY_WRITES` | True | Read back every written value and fail on a mismatch |

## When the sequence is started or restarted

`StartSequence` is called in two places.

**Bring-up**, once per connection:

| Case | Why |
|---|---|
| Script launch | The first session always runs bring-up. A running sequence is stopped and restarted. |
| No new spectra for 900 s | The watchdog ends the session and the reconnect runs bring-up. |
| Laser not on within 300 s of a start | Bring-up fails and is retried on reconnect, indefinitely, about every 5.5 minutes. |
| Subscription setup fails | It runs after the start, so the next session stops and restarts the sequence. |
| OPC UA connect fails | Nothing happens until a connection succeeds, then bring-up runs. |

**Exposure reduction**, when a channel saturates 10 times in a row above the exposure floor.

## Things to know

- **CH3 node IDs are unconfirmed.** The script writes CH3 exposure to `ns=2;i=15891`, while older scripts read it from `ns=2;i=15823`. If 15891 is not the node that drives acquisition, exposure reductions on CH3 will pass the readback check and change nothing.
- **Reconnects undo exposure reductions.** Exposures return to 1100 and 600 ms, so a saturating sample goes through the whole step-down series of restarts again.
- **Spectra taken with the laser off are saved, not dropped.** The comment on `REQUIRE_LASER_ON` says "drop", but the code only adds `laser_warning`.
- **A failed config write leaves the sequence off.** During bring-up the stop happens before the writes, and the start is never reached. Retries fail the same way.
- **Shutdown does not stop the sequence.** The script never calls `StopSequence` on exit.
- **Mongo connectivity is not checked at startup.** The first sign of an unreachable database is spectra going to `raman_backup.jsonl`. That file is written relative to the directory the script is launched from, and nothing re-uploads it.
- **Exposure labels can be wrong briefly after a reduction.** Only one spectrum per channel is discarded, so any further spectra acquired before the change are saved with the new exposure value.
- **Laser and device status are read late.** They reflect the moment of processing, which can be after a reconfiguration if the queue has backed up.
