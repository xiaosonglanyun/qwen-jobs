# Qwen jobs

Local Qwen inference and job orchestration on Raspberry Pi with Tinygrad,
the Chestnut bridge and an AMD GPU. The Git history reconstructs the
development stages from the working deployment and surviving snapshots.
This public reconstruction uses generic deployment settings and synthetic fixtures.

The Pi-side math pilot and its diagnostic helpers predate the resident queue.
They are kept as the hardware-specific foundation, separate from Tinygrad.

## Worker and client

One process owns the GPU for the lifetime of a resident session. Other
processes submit requests to its SQLite queue through the client. A session
contains one service row (open/draining) and job rows (id, request JSON,
state). The worker picks the lowest queued ID; completed requests and
results are retained under the numbered job directories. The shared GPU
lock and per-session lease are separate from SQLite's transaction locks.

## Example pipeline

    python3 examples/manuscript_review.py
    python3 examples/manuscript_review.py --submit --run-dir ./runs/first-review

The first command prints the prompts without contacting the worker. The second
submits extraction, blind review, then a comparison built from both saved
answers. The example uses a synthetic source, never the active manuscripts.
A receipt documents the assigned worker path; if a submission is uncertain,
the example stops rather than blindly submitting again. For ordered projects,
pass prior DONE markers with repeatable --wait-for flags. This example does
not enforce FIFO for other independent controllers; FIFO at the worker applies
to accepted calls. Retain the same run directory to resume.

## Install on a Pi

    make test
    make install PREFIX="$HOME/.local/lib/qwen-jobs"
    "$HOME/.local/lib/qwen-jobs/qwen-hip" status

The status command reports no session until a worker has been started. To
inspect the existing deployment without starting another worker, set
QWEN_RESIDENT_ROOT to its existing resident directory and run only status.
The install target copies source and examples; it does not install Docker,
Tinygrad, firmware, COMGR, drivers, or weights, and does not start a service.

To start a new isolated deployment, first gracefully stop any existing GPU
owner. Use serve-hip.sh in the installation directory. It expects Linux
on a Pi, one accessible Chestnut, the rootless Docker context and the
prepared HIP image. It uses the same Pi hardware lock as the pilot.
Set TINYGRAD_DIR, QWEN_GGUF, QWEN_FW_DIR, and QWEN_HIP_IMAGE as needed.
The worker uses the launcher's own resident directory for state. The live
installation and Tinygrad checkout are not managed by this repository.

### Append a project at the tail

For known older projects, supply their completion markers and the same worker's
resident directory with --wait-idle-root. These are separate conditions: the
database can briefly be empty while an older controller is writing its next
prompt. A closed or unavailable database does not pass the idle check.

This is a start barrier, not a reservation against unrelated future submitters.
For strictly ordered projects, have each producer wait on its immediate
predecessor's marker. Do not infer completion of a whole project from a quiet
SQLite queue alone.

## Replay the public example

    make verify-snapshot
    make replay
    make restore-snapshot RESTORE_TO="$HOME/qwen-example-snapshot"

The checksums cover these sanitised scripts, not a byte-identical copy of a
private deployment. Replay runs the project controller and real SQLite
dispatcher with synthetic inputs and a fake model: 128 planned calls, 2
conditional continuations, and zero new calls on a second invocation.
No GPU, network, or Docker is required.

For actual hardware, use the installed launcher with your own compatible image,
Tinygrad checkout, weights and firmware as described above. For an explicit
large transfer between compatible machines, first run make capture-runtime-lock
with those inputs supplied via the environment, then run make export-runtime
RUNTIME_OUT=/absolute/new/qwen-assets. The lock is machine-specific, remains
local, and should not be published. Verify the exported checksums before
importing assets, and check their individual licenses before redistribution.
