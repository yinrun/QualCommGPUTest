#!/bin/bash
# MatMul性能测试脚本

echo "=== MatMul性能测试 ==="
echo ""

# 检查设备连接
if ! adb devices | grep -q "device$"; then
    echo "错误: 未检测到Android设备"
    echo "请确保设备已通过USB连接并启用USB调试"
    exit 1
fi

echo "✅ Android设备已连接"
echo ""

# 推送文件
echo "推送文件到设备..."
adb push build-android/matmul_test /data/local/tmp/ 2>/dev/null
adb push build-android/matmul.cl /data/local/tmp/ 2>/dev/null
adb shell "chmod 755 /data/local/tmp/matmul_test" 2>/dev/null

if [ $? -ne 0 ]; then
    echo "⚠️  文件推送失败，尝试使用root权限..."
    adb root >/dev/null 2>&1
    sleep 2
    adb push build-android/matmul_test /data/local/tmp/
    adb push build-android/matmul.cl /data/local/tmp/
    adb shell "chmod 755 /data/local/tmp/matmul_test"
fi

echo "✅ 文件已推送"
echo ""

# 运行测试
echo "运行测试..."
echo ""

if [ $# -eq 0 ]; then
    # 默认测试
    echo "使用默认矩阵大小: [256, 14336] * [14336, 4096]"
    adb shell "cd /data/local/tmp && LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 ./matmul_test"
elif [ $# -eq 1 ]; then
    # 只指定M维度
    echo "矩阵大小: [$1, 14336] * [14336, 4096]"
    adb shell "cd /data/local/tmp && LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 ./matmul_test $1"
elif [ $# -eq 3 ]; then
    # 指定完整维度
    echo "矩阵大小: [$1, $3] * [$3, $2]"
    adb shell "cd /data/local/tmp && LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 ./matmul_test $1 $2 $3"
else
    echo "用法: $0 [M] [N] [K]"
    echo "  默认: [256, 14336] * [14336, 4096]"
    echo "  示例: $0 512 1024 2048  # [512, 2048] * [2048, 1024]"
    exit 1
fi
