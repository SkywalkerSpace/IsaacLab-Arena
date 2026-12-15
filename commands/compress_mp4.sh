
#!/usr/bin/env bash
set -Eeuo pipefail

# ============================================================
# 微信风格视频压缩
# - 默认目标体积：原视频的 10%
# - 默认开启降噪
# - 两遍 H.264 编码，控制输出体积
# - 支持 Ubuntu / macOS
# ============================================================

# -------------------- 可配置参数 --------------------

FFMPEG="${FFMPEG:-ffmpeg}"
FFPROBE="${FFPROBE:-ffprobe}"

# 目标体积比例：0.10 = 原视频的 10%
TARGET_RATIO="${TARGET_RATIO:-0.10}"

# 是否开启降噪：1=开启，0=关闭
DENOISE_ENABLED="${DENOISE_ENABLED:-0}"

# 降噪强度，仅在 DENOISE_ENABLED=1 时生效
#DENOISE_FILTER="${DENOISE_FILTER:-hqdn3d=6:4:10:8}"
#DENOISE_FILTER="${DENOISE_FILTER:-nlmeans=s=2.0:p=7:r=15}"
#DENOISE_FILTER="${DENOISE_FILTER:-nlmeans=s=3.0:p=7:r=21}"
DENOISE_FILTER="${DENOISE_FILTER:-nlmeans=s=2.0:p=7:r=15,atadenoise=s=7}"

# 编码参数
PRESET="${PRESET:-slow}"
AUDIO_KBPS="${AUDIO_KBPS:-48}"

# 原视频备份目录
BAK_DIR="${BAK_DIR:-./bak}"

# 临时文件目录
TMP_DIR="${TMP_DIR:-./.compress_tmp}"

# -------------------- 基础检查 --------------------

for cmd in "$FFMPEG" "$FFPROBE" awk grep; do
    command -v "$cmd" >/dev/null 2>&1 || {
        echo "错误：找不到命令 $cmd"
        exit 1
    }
done

encoders=$("$FFMPEG" -hide_banner -encoders 2>/dev/null) || {
    echo "错误：无法读取 FFmpeg 编码器列表"
    exit 1
}

if ! grep -Eq '^[[:space:]]*V[^[:space:]]*[[:space:]]+libx264[[:space:]]' <<< "$encoders"; then
    echo "错误：当前 FFmpeg 不支持 libx264"
    exit 1
fi

if ! awk -v r="$TARGET_RATIO" 'BEGIN { exit !(r > 0 && r < 1) }'; then
    echo "错误：TARGET_RATIO 必须大于 0 且小于 1"
    exit 1
fi

if [[ "$DENOISE_ENABLED" != "0" && "$DENOISE_ENABLED" != "1" ]]; then
    echo "错误：DENOISE_ENABLED 只能为 0 或 1"
    exit 1
fi

mkdir -p "$BAK_DIR" "$TMP_DIR"

# macOS 使用 /dev/null；Linux 同样支持
NULL_DEVICE="/dev/null"

# -------------------- 文件大小格式化 --------------------

format_size() {
    awk -v bytes="$1" 'BEGIN {
        if (bytes >= 1073741824)
            printf "%.2f GB", bytes/1073741824
        else if (bytes >= 1048576)
            printf "%.2f MB", bytes/1048576
        else
            printf "%.2f KB", bytes/1024
    }'
}

# -------------------- 视频处理 --------------------

shopt -s nullglob nocaseglob
files=( *.mp4 )

if (( ${#files[@]} == 0 )); then
    echo "当前目录没有 MP4 文件"
    exit 0
fi

echo "========================================"
echo "视频压缩配置"
echo "目标体积比例：${TARGET_RATIO}"
echo "降噪开关：${DENOISE_ENABLED}"
echo "编码预设：${PRESET}"
echo "音频码率：${AUDIO_KBPS} kbps"
echo "========================================"

for input in "${files[@]}"; do

    filename="$(basename "$input")"
    backup="$BAK_DIR/$filename"

    # 避免重复处理
    if [[ -f "$backup" ]]; then
        echo
        echo "跳过：$filename（备份文件已存在）"
        continue
    fi

    echo
    echo "========================================"
    echo "处理：$filename"
    echo "========================================"

    original_size=$(wc -c < "$input" | tr -d ' ')
    duration=$("$FFPROBE" -v error \
        -show_entries format=duration \
        -of default=noprint_wrappers=1:nokey=1 \
        "$input")

    if [[ -z "$duration" ]] ||
       ! awk -v d="$duration" 'BEGIN { exit !(d > 0) }'; then
        echo "错误：无法读取视频时长，跳过"
        continue
    fi

    # 检测是否存在音轨
    has_audio=$("$FFPROBE" -v error \
        -select_streams a \
        -show_entries stream=index \
        -of csv=p=0 "$input" | grep -c . || true)

    # 读取帧率
    fps=$("$FFPROBE" -v error \
        -select_streams v:0 \
        -show_entries stream=avg_frame_rate \
        -of default=noprint_wrappers=1:nokey=1 \
        "$input" | head -n 1)

    if [[ -z "$fps" || "$fps" == "0/0" ]]; then
        fps=$("$FFPROBE" -v error \
            -select_streams v:0 \
            -show_entries stream=r_frame_rate \
            -of default=noprint_wrappers=1:nokey=1 \
            "$input" | head -n 1)
    fi

    fps_value=$(awk -v f="$fps" 'BEGIN {
        split(f, a, "/")
        if (a[2] > 0) print a[1]/a[2]
        else print 0
    }')

    # 计算目标平均码率
    total_kbps=$(awk \
        -v size="$original_size" \
        -v ratio="$TARGET_RATIO" \
        -v duration="$duration" \
        'BEGIN {
            printf "%.0f", size * ratio * 8 / duration / 1000
        }')

    # 预留 4% 容器开销
    if (( has_audio > 0 )); then
        video_kbps=$(awk \
            -v total="$total_kbps" \
            -v audio="$AUDIO_KBPS" \
            'BEGIN {
                v = total * 0.96 - audio
                if (v < 100) v = 100
                printf "%.0f", v
            }')
    else
        video_kbps=$(awk \
            -v total="$total_kbps" \
            'BEGIN {
                v = total * 0.96
                if (v < 100) v = 100
                printf "%.0f", v
            }')
    fi

    # 根据码率预算选择最大边长
    if (( video_kbps >= 1500 )); then
        MAX_SIDE=1280
    elif (( video_kbps >= 900 )); then
        MAX_SIDE=960
    elif (( video_kbps >= 500 )); then
        MAX_SIDE=854
    else
        MAX_SIDE=640
    fi

    # 超过 30fps 时降至 30fps
    FPS_FILTER=""
    if awk -v f="$fps_value" 'BEGIN { exit !(f > 30) }'; then
        FPS_FILTER="fps=30,"
    fi

    SCALE_FILTER="scale=w='min(${MAX_SIDE},iw)':h='min(${MAX_SIDE},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2"

    # 组合视频滤镜
    if [[ "$DENOISE_ENABLED" == "1" ]]; then
        VIDEO_FILTER="${DENOISE_FILTER},${FPS_FILTER}${SCALE_FILTER}"
    else
        VIDEO_FILTER="${FPS_FILTER}${SCALE_FILTER}"
    fi

    echo "原始大小：$(format_size "$original_size")"
    echo "视频时长：${duration}s"
    echo "原始帧率：${fps}"
    echo "目标码率：${video_kbps} kbps"
    echo "最大分辨率边长：${MAX_SIDE}"
    echo "降噪：$([[ "$DENOISE_ENABLED" == "1" ]] && echo 开启 || echo 关闭)"

    # 临时文件
    tmp_prefix="$TMP_DIR/${filename%.*}_$$"
    tmp_mkv="${tmp_prefix}.mkv"
    tmp_mp4="${tmp_prefix}.mp4"
    passlog="${tmp_prefix}_pass"

    cleanup() {
        rm -f "$tmp_mkv" "$tmp_mp4" "${passlog}"*
    }

    # -------------------- 第一阶段：降噪 --------------------

    if [[ "$DENOISE_ENABLED" == "1" ]]; then
        echo
        echo "[阶段 1/2] 降噪预处理..."

        "$FFMPEG" -hide_banner -y \
            -i "$input" \
            -map 0:v:0 \
            -vf "$DENOISE_FILTER" \
            -c:v ffv1 -level 3 \
            -an \
            "$tmp_mkv"

        echo "降噪预处理完成"
        ENCODE_INPUT="$tmp_mkv"
        ENCODE_FILTER="${FPS_FILTER}${SCALE_FILTER}"
    else
        echo
        echo "[阶段 1/1] 跳过降噪，直接编码..."

        ENCODE_INPUT="$input"
        ENCODE_FILTER="$VIDEO_FILTER"
    fi

    # -------------------- 第二阶段：两遍编码 --------------------

    echo
    echo "[编码] Pass 1/2..."

    "$FFMPEG" -hide_banner -y \
        -i "$ENCODE_INPUT" \
        -map 0:v:0 \
        -vf "$ENCODE_FILTER" \
        -c:v libx264 \
        -preset "$PRESET" \
        -pix_fmt yuv420p \
        -b:v "${video_kbps}k" \
        -pass 1 \
        -passlogfile "$passlog" \
        -an \
        -f null "$NULL_DEVICE"

    echo "[编码] Pass 2/2..."

    if (( has_audio > 0 )); then
        "$FFMPEG" -hide_banner -y \
            -i "$ENCODE_INPUT" \
            -map 0:v:0 \
            -map 0:a:0? \
            -vf "$ENCODE_FILTER" \
            -c:v libx264 \
            -preset "$PRESET" \
            -pix_fmt yuv420p \
            -b:v "${video_kbps}k" \
            -pass 2 \
            -passlogfile "$passlog" \
            -c:a aac \
            -b:a "${AUDIO_KBPS}k" \
            -ac 2 \
            -movflags +faststart \
            "$tmp_mp4"
    else
        "$FFMPEG" -hide_banner -y \
            -i "$ENCODE_INPUT" \
            -map 0:v:0 \
            -vf "$ENCODE_FILTER" \
            -c:v libx264 \
            -preset "$PRESET" \
            -pix_fmt yuv420p \
            -b:v "${video_kbps}k" \
            -pass 2 \
            -passlogfile "$passlog" \
            -an \
            -movflags +faststart \
            "$tmp_mp4"
    fi

    # -------------------- 输出验证 --------------------

    echo
    echo "[验证] 检查输出视频..."

    if ! "$FFMPEG" -v error -i "$tmp_mp4" -f null -; then
        echo "错误：输出文件解码验证失败，保留原视频"
        cleanup
        continue
    fi

    compressed_size=$(wc -c < "$tmp_mp4" | tr -d ' ')

    echo "压缩前：$(format_size "$original_size")"
    echo "压缩后：$(format_size "$compressed_size")"

    reduction=$(awk \
        -v a="$original_size" \
        -v b="$compressed_size" \
        'BEGIN {
            if (a > 0) printf "%.1f", (1-b/a)*100
            else print 0
        }')

    echo "体积缩减：${reduction}%"

    # -------------------- 替换原文件 --------------------

    echo
    echo "[替换] 备份原视频..."

    if ! mv "$input" "$backup"; then
        echo "错误：备份原视频失败"
        cleanup
        continue
    fi

    if ! mv "$tmp_mp4" "$input"; then
        echo "错误：替换失败，尝试恢复原视频"
        mv "$backup" "$input" || true
        cleanup
        continue
    fi

    cleanup

    echo "完成：$filename"
    echo "原视频备份：$backup"

done

echo
echo "========================================"
echo "全部处理完成"
echo "========================================"

