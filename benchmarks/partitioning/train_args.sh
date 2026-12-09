# Training benchmark settings (1° by default, hidden 256, batch 2, one AR step,
# no checkpointing; model layers and widths from common.sh), as runner arguments.
COST=${COST:-neural_lam/graph_viewer/weights/global_hierarchical_graph_h256.json}
TRAIN=(--impl parallel --mode train --period 1m --epochs 6 --warmup-steps 6
       --config_path "${CONFIG_PATH:-$CONFIG1}" --graph "${GRAPH:-global_hierarchical_graph}"
       --hidden_dim "${HIDDEN:-256}" "${MODEL[@]}" --batch_size 2
       --ar_steps_train 1 --ar_steps_eval 1 --num_workers 2 --preload
       --no-grad_checkpointing --halo-backend "${BACKEND:-physicsnemo}")

# strategy_args <name>: partition options for a strategy label
strategy_args() {
    case $1 in
        lon_bands_cost) echo --partition lon_bands --partition-cost-model "$COST" ;;
        rcb_cost) echo --partition rcb --partition-cost-model "$COST" ;;
        model_*) echo --partition "$1" --partition-cost-model "${MODEL_COST:-$COST}" ;;
        *) echo --partition "$1" ;;
    esac
}
