#!/bin/bash
set -eu
echo 0 > /logs/verifier/reward.txt
if python -I -B /tests/verify.py; then
    echo 1 > /logs/verifier/reward.txt
fi
