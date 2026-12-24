#!/bin/bash
# Four dask workers with 8 threads each per node of 32 cores. Adapt the numbers and the
# environment, then:
#     sbatch gp2scale_cluster.slurm
#SBATCH --job-name=fvgp
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00

# source ~/fvgp-env/bin/activate      # the same environment must be visible on every node

# One worker per node also works; several made better use of the cores in our tests.
# fvGP runs its own threads in a worker; BLAS threads on top of them would only get in the way
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

SCHEDULER_FILE="$PWD/scheduler-$SLURM_JOB_ID.json"
# On a cluster with a fast network add its interface to both commands, e.g. --interface ib0
dask scheduler --scheduler-file "$SCHEDULER_FILE" --no-dashboard &
srun dask worker --scheduler-file "$SCHEDULER_FILE" --nworkers 1 --nthreads "$SLURM_CPUS_PER_TASK" \
     --local-directory "${TMPDIR:-/tmp}" --no-dashboard &

python gp2scale_cluster.py --scheduler-file "$SCHEDULER_FILE" --workers "$SLURM_NTASKS" --points 1000000

rm -f "$SCHEDULER_FILE"
scancel "$SLURM_JOB_ID"               # stops the scheduler and the workers
