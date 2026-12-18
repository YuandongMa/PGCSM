#!/bin/sh
set -eu
python -m pgcsm.run demo --data demo_data
python -m pgcsm.run train --validate-every 1 --data demo_data --out demo_run
python -m pgcsm.run infer --input demo_data/pair.npz --ckpt demo_run/best.pt --grid 32 --out demo_run
python -m pgcsm.run eval --data demo_data --ckpt demo_run/best.pt --out demo_run
