#!/bin/bash
export PATH="$HOME/.local/bin:$PATH"
cd /home/ubuntu/app2
python3 src/train.py --force > /tmp/train_output.txt 2>&1
echo "Exit code: $?" >> /tmp/train_output.txt
