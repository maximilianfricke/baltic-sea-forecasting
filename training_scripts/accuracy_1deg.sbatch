#!/bin/bash -l
# Submit from the repository root. Optionally pass your own global_ocean_1.yaml.
#SBATCH --job-name=njord-accuracy-1g
#SBATCH --account=dphpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=njord-accuracy-1g-%j.out
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
if [[ ${SLURM_GPUS_ON_NODE:?} != 1 || $# -gt 1 ]]; then
    echo "Expected one GPU and at most one argument (the ocean dataset YAML)." >&2
    exit 2
fi
scratch="/scratch/users/$USER"
candidates=(
    "$scratch/baltic-sea-forecasting-data/data/global_ocean_1.yaml"
    "$scratch/njord-data/global_ocean_1.yaml"
    "$scratch/njord-data/sample_data/global_ocean_1.yaml"
    "$scratch/baltic-sea-forecasting-data/global_ocean_1.yaml"
    "$scratch/baltic-sea-forecasting-data/sample_data/global_ocean_1.yaml"
    "$HOME/baltic-sea-forecasting/data/global_ocean_1.yaml"
    "$HOME/baltic-sea-forecasting/sample_data/global_ocean_1.yaml"
    "$PWD/data/global_ocean_1.yaml"
    "$PWD/sample_data/global_ocean_1.yaml"
)
if [[ $# == 1 ]]; then
    candidates=("$1")
fi
for config in "${candidates[@]}"; do
    folder=$(dirname -- "$config")
    if [[ -r "$config" && -d "$folder/global_ocean_1_mdp_config.zarr" &&
          -d "$folder/global_era5_1_mdp_config.zarr" ]]; then
        echo "1-degree dataset: $config"
        exec bash -l training_scripts/run_experiment.sbatch \
            training_scripts/experiments/njord_1deg_accuracy.yaml --config_path "$config"
    fi
done
printf 'Could not find the January dataset and both Zarr stores. Tried:\n' >&2
printf '  %s\n' "${candidates[@]}" >&2
echo "Pass the full path to your January global_ocean_1.yaml after the sbatch filename." >&2
exit 1
