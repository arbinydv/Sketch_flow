#!/bin/bash --login
#SBATCH --account=project_2009907
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=/scratch/project_2009907/sketch_flow/results/final_runs/logs/%x_%j.out
#SBATCH --error=/scratch/project_2009907/sketch_flow/results/final_runs/logs/%x_%j.err
#SBATCH --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes
# =============================================================================
# SketchFlow · generic GPU job with time and resource tracking.
#
# Runs any command (usually one of the existing run_*.sh scripts) and records, next to it:
#   resources/<tag>.gpu.csv    nvidia-smi every MONITOR_INTERVAL s: GPU and memory use, power, temperature
#   resources/<tag>.host.csv   CPU load and resident memory (RSS) of this user's processes on the node
#   resources/<tag>.json       summary: wall time, GPU hours, mean/peak GPU use, peak GPU memory, energy, exit status
#   resources/jobs.jsonl       one line per finished job (all summaries, read by 11_collect_results.ipynb)
# Folder: /scratch/project_2009907/sketch_flow/results/final_runs/
#
# Normally submitted by submit_all.sh. By hand:
#   sbatch --job-name=my_test --time=01:00:00 \
#       /projappl/project_2009907/sketch_flow/07_experiments/final_runs/job_tracked.sh \
#       bash -l /projappl/project_2009907/sketch_flow/06_evaluation/run_compare_e2_t1.sh "T1:e2ft_T1_10k:ema_final.pt" 2.0 val 6
# Optional environment (pass with --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes,TRACK_GROUP=...):
#   TRACK_GROUP (train | sweep | infer | stage1 | test | benchmark), TRACK_LABEL, MONITOR_INTERVAL (default 10 s)
# =============================================================================
export SLURM_EXPORT_ENV=ALL
FINAL=/scratch/project_2009907/sketch_flow/results/final_runs
RES="${FINAL}/resources"
mkdir -p "${RES}" "${FINAL}/logs" /scratch/project_2009907/sketch_flow/training/logs
JOB_ID="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}"
TAG="${SLURM_JOB_NAME:-job}_${JOB_ID}${SLURM_ARRAY_TASK_ID:+_${SLURM_ARRAY_TASK_ID}}"
INTERVAL="${MONITOR_INTERVAL:-10}"

module purge
module load "${PYTORCH_MODULE:-python-pytorch}" || { echo "ERROR: could not load python-pytorch"; exit 1; }
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export HF_HOME=/scratch/project_2009907/sketch_flow/hf_cache
export TORCH_HOME=/scratch/project_2009907/sketch_flow/hf_cache/torch

# ── monitors (stopped after the command) ─────────────────────────────────────
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
    --format=csv,nounits -l "${INTERVAL}" > "${RES}/${TAG}.gpu.csv" 2>/dev/null &
GPU_MONITOR=$!
(
    echo "timestamp,load1,rss_gb"
    while true; do
        RSS=$(ps -u "${USER:-$(id -un)}" -o rss= | awk '{s += $1} END {printf "%.2f", s / 1048576}')
        echo "$(date +%FT%T),$(cut -d' ' -f1 /proc/loadavg),${RSS}"
        sleep "${INTERVAL}"
    done
) > "${RES}/${TAG}.host.csv" &
HOST_MONITOR=$!

START=$(date +%s)
START_ISO=$(date -Iseconds)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
echo "== ${TAG} · group ${TRACK_GROUP:-none} · $(hostname) · ${GPU_NAME} · ${START_ISO}"
echo "== command: $*"

"$@"
STATUS=$?

END=$(date +%s)
kill "${GPU_MONITOR}" "${HOST_MONITOR}" 2>/dev/null
wait "${GPU_MONITOR}" "${HOST_MONITOR}" 2>/dev/null

# ── summary of this job ──────────────────────────────────────────────────────
python - "${RES}" "${TAG}" "${START}" "${END}" "${START_ISO}" "${STATUS}" "${GPU_NAME}" "$*" <<'PY'
import csv, fcntl, json, os, socket, sys
from datetime import datetime
from pathlib import Path

res, tag, start, end, start_iso, status, gpu_name, command = sys.argv[1:9]
start, end, elapsed = int(start), int(end), int(end) - int(start)


def numbers(rows, column):
    """Numeric values of one CSV column; '[N/A]' and similar are skipped."""
    out = []
    for row in rows:
        try:
            out.append(float(str(row.get(column, "")).strip()))
        except ValueError:
            pass
    return out


def read(path):
    if not Path(path).exists():
        return []
    with open(path) as handle:
        return [{k.strip(): v for k, v in row.items() if k} for row in csv.DictReader(handle, skipinitialspace=True)]


gpu = read(f"{res}/{tag}.gpu.csv")
host = read(f"{res}/{tag}.host.csv")
col = lambda prefix: next((c for c in (gpu[0].keys() if gpu else []) if c.startswith(prefix)), prefix)
util, mem_util = numbers(gpu, col("utilization.gpu")), numbers(gpu, col("utilization.memory"))
mem_used, mem_total = numbers(gpu, col("memory.used")), numbers(gpu, col("memory.total"))
power, temp = numbers(gpu, col("power.draw")), numbers(gpu, col("temperature.gpu"))
rss, load = numbers(host, "rss_gb"), numbers(host, "load1")
mean = lambda v: round(sum(v) / len(v), 2) if v else None
summary = {
    "tag": tag, "job_name": os.environ.get("SLURM_JOB_NAME", ""), "job_id": os.environ.get("SLURM_JOB_ID", ""),
    "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID", ""), "array_task": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
    "group": os.environ.get("TRACK_GROUP", ""), "label": os.environ.get("TRACK_LABEL", ""),
    "partition": os.environ.get("SLURM_JOB_PARTITION", ""), "cpus": os.environ.get("SLURM_CPUS_PER_TASK", ""),
    "node": socket.gethostname(), "gpu": gpu_name, "command": command, "exit_status": int(status),
    "start": start_iso, "end": datetime.fromtimestamp(end).astimezone().isoformat(timespec="seconds"),
    "elapsed_s": elapsed, "elapsed_h": round(elapsed / 3600, 3), "gpu_hours": round(elapsed / 3600, 3),
    "gpu_util_mean_pct": mean(util), "gpu_util_max_pct": max(util) if util else None,
    "gpu_mem_util_mean_pct": mean(mem_util),
    "gpu_mem_peak_gb": round(max(mem_used) / 1024, 2) if mem_used else None,
    "gpu_mem_total_gb": round(max(mem_total) / 1024, 2) if mem_total else None,
    "power_mean_w": mean(power), "power_max_w": max(power) if power else None,
    "energy_wh": round(mean(power) * elapsed / 3600, 1) if power else None,
    "temp_max_c": max(temp) if temp else None,
    "host_rss_peak_gb": max(rss) if rss else None, "host_load_mean": mean(load), "samples": len(gpu),
}
Path(f"{res}/{tag}.json").write_text(json.dumps(summary, indent=1))
with open(f"{res}/jobs.jsonl", "a") as ledger:
    fcntl.flock(ledger, fcntl.LOCK_EX)
    ledger.write(json.dumps(summary) + "\n")
print("== resources:", json.dumps({k: summary[k] for k in ("elapsed_h", "gpu_util_mean_pct", "gpu_mem_peak_gb",
                                                           "energy_wh", "host_rss_peak_gb", "exit_status")}))
PY

echo "== end $(date -Iseconds) · exit ${STATUS} · $(( (END - START) / 60 )) min"
exit "${STATUS}"
