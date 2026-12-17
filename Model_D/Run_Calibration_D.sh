#!/bin/bash
# Start Model D calibration jobs on ONE department computing server:
#     bash Run_Calibration_D.sh FIRST LAST [JOBS]
# or the model recovery study:
#     SCRIPT=Model_Recov_D bash Run_Calibration_D.sh FIRST LAST [JOBS]
# Simulations FIRST..LAST are shared out over JOBS single-core jobs (default and maximum 4,
# the department's example limit for low-priority jobs on a server). Jobs go on after logout.
# PRIORITY=high-priority uses that command instead of low-priority, for at most 2 jobs per server
# (and at most 21 over all servers).
# Logs: Calibration_D/logs/ or Model_Recov_D/logs/. Set PYTHON to use another interpreter.
set -eu
FIRST=${1:?usage: bash Run_Calibration_D.sh FIRST LAST [JOBS]}
LAST=${2:?usage: bash Run_Calibration_D.sh FIRST LAST [JOBS]}
JOBS=${3:-4}
SCRIPT=${SCRIPT:-Calibration_D}
PRIORITY=${PRIORITY:-low-priority}
PYTHON=${PYTHON:-$HOME/venvs/monkey-env/bin/python}
cd "$(dirname "$0")"
case "$PRIORITY" in low-priority) MAX=4 ;; high-priority) MAX=2 ;; *) echo "PRIORITY is low-priority or high-priority."; exit 1 ;; esac
if [ "$JOBS" -gt "$MAX" ]; then echo "At most $MAX $PRIORITY jobs per server."; exit 1; fi
case "$(hostname -s)" in compute*) ;; *) echo "Run this on a computing server (ssh compute05), not on $(hostname -s)."; exit 1 ;; esac
command -v "$PRIORITY" >/dev/null || { echo "'$PRIORITY' not found."; exit 1; }
"$PYTHON" -c "import pymc, arviz" || { echo "PyMC is not installed for $PYTHON."; exit 1; }
HOST=$(hostname -s)
mkdir -p "$SCRIPT/logs"
for ((k = 0; k < JOBS; k++)); do
    # compiled code goes to the server's own disk: the home directory is shared and slow
    CACHE=/tmp/$(id -un)_model_D/${SCRIPT}_${PRIORITY}_${FIRST}_$k
    mkdir -p "$CACHE"
    PYTENSOR_FLAGS="base_compiledir=$CACHE" NUMBA_CACHE_DIR="$CACHE" MPLCONFIGDIR="$CACHE" \
        nohup "$PRIORITY" "$PYTHON" -u "$SCRIPT.py" fit --first $((FIRST + k)) --last "$LAST" --step "$JOBS" \
        > "$SCRIPT/logs/${HOST}_${FIRST}_job$k.log" 2>&1 < /dev/null &
    echo "started job $k (process $!)"
done
