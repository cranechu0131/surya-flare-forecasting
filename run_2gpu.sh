#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1
cd /data/youcheng/surya-flare-forecasting
python -m scripts.train --config config.yaml
