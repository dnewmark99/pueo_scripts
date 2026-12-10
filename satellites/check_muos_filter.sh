#!/bin/sh
#SBATCH --cpus-per-task=1        #Cpu-Cores per task
#SBATCH --mem=10G
#SBATCH --time=20:00:00          #Max Time Needed (HH:MM:SS)
#SBATCH --account=pi-avieregg
#SBATCH -p avieregg
#SBATCH --output=/scratch/midway3/darcynewmark/slurm_scripts/res_%j.txt
#SBATCH --array=0-750

source ~/.bashrc
python /home/darcynewmark/pueo_scripts/satellites/check_muos_filter.py --array $SLURM_ARRAY_TASK_ID
