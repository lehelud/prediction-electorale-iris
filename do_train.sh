#!/bin/bash
# Simple training launcher
export PATH="/home/ubuntu/.local/bin:$PATH"
export PYTHONUNBUFFERED=1

# Change to app directory
cd /home/ubuntu/app2

# Run training
python3 src/train.py --force > /home/ubuntu/app2/train.log 2>&1
echo "Training exit code: $?" >> /home/ubuntu/app2/train.log
