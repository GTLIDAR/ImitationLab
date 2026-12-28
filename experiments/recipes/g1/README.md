# G1 finishB

Use the standalone Isaac Lab environment from the repository root. This
recipe requires an externally prepared 129,514-motion BONES-SEED Omni v4
bank in Isaac Lab joint order. The sampler checks the ordered set of 809
severe initial contacts against the vendor XML. Other banks should use the
standard [training workflow](../../../docs/training.md).

Set `BANK` to the directory containing `reference_arrays_manifest.json` and
`qpos.memmap`. Choose a new directory for `RUN`. Build the reset distribution
once per bank, then train with the same reference ID.

```bash
RUN=outputs/finishb
mkdir -p "$RUN"
ID=$(pixi run --locked python -c 'import json,sys; print(json.load(open(sys.argv[1]))["key"]["source"]["persist_id"])' "$BANK/reference_arrays_manifest.json")
pixi run --locked -e isaaclab python experiments/recipes/g1/build_finishb_sampling.py \
  --bank "$BANK" --out "$RUN/risk.npz"
pixi run --locked -e isaaclab python -m imitationlab.runners.train \
  --args-file experiments/recipes/g1/finishb.args \
  "env.data.reference_arrays_dir=$BANK" "env.data.persist_id=$ID" \
  "env.reset_risk_path=$RUN/risk.npz" "agent.logger.log_dir=$RUN/training"
```

The 300-second training clock starts after the first collected batch. Cold
compilation inside an update can consume part of this budget. Initialization,
sampling preprocessing, checkpoint export and evaluation take additional time.
The recipe uses physical self-collision, domain randomization, a 1 cm initial
leg gap with a 0.12 rad step bound, and a differentiable 3 cm clearance loss.
The imagined horizon changes from 16 to 32 after 2,200 updates.

The primary actor average uses decay 0.995. To evaluate the 0.992 shadow
average, set `CHECKPOINT` to a trusted local training checkpoint and run

```bash
pixi run --locked -e isaaclab python experiments/recipes/g1/export_ema.py \
  "$CHECKPOINT" "$RUN/e992.pt"
```

Use the exported file for inference only. Report the evaluation reset gap
explicitly. A raw start uses `env.start_gap=0.0` and a corrected start uses
`env.start_gap=0.01`.
