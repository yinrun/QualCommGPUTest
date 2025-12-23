#!/bin/bash

# 高通GPU MatMul测试程序构建脚本（Android NDK）

set -e

BUILD_DIR="build-android"

# 默认NDK路径
DEFAULT_NDK="/home/yinrun/Android/Sdk/ndk/29.0.13599879"

# 检查是否提供了NDK路径
if [ -n "$ANDROID_NDK" ]; then
    NDK_PATH="$ANDROID_NDK"
elif [ -d "$DEFAULT_NDK" ]; then
    NDK_PATH="$DEFAULT_NDK"
    echo "使用默认NDK路径: $NDK_PATH"
else
    echo "错误: 未找到Android NDK"
    echo "请设置ANDROID_NDK环境变量或确保默认路径存在: $DEFAULT_NDK"
    exit 1
fi

if [ ! -d "$NDK_PATH" ]; then
    echo "错误: NDK路径不存在: $NDK_PATH"
    exit 1
fi

echo "使用Android NDK编译..."
echo "NDK路径: $NDK_PATH"
mkdir -p $BUILD_DIR
cd $BUILD_DIR

cmake .. -DCMAKE_TOOLCHAIN_FILE=$NDK_PATH/build/cmake/android.toolchain.cmake \
         -DANDROID_ABI=arm64-v8a \
         -DANDROID_PLATFORM=android-21 \
         -DANDROID_STL=c++_shared

cmake --build .
echo "编译完成！"
echo "可执行文件位置: $BUILD_DIR/matmul_test"
echo "Kernel文件位置: $BUILD_DIR/matmul.cl"
