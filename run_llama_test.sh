#!/bin/bash

# Script to push and run llama.cpp style kernel test on Android device

set -e

DEVICE_PATH="/data/local/tmp"

echo "=== Pushing files to device ==="
adb push build-android/test_llama_style $DEVICE_PATH/
adb push matmul.cl $DEVICE_PATH/
adb push matmul_llama_style.cl $DEVICE_PATH/

echo ""
echo "=== Setting permissions ==="
adb shell chmod 755 $DEVICE_PATH/test_llama_style

echo ""
echo "=== Running llama.cpp style kernel test ==="
adb shell "cd $DEVICE_PATH && LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 ./test_llama_style"
