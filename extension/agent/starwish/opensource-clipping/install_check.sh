set -eu
# Starwish mounts installed files separately from /. Check after all installs.
export LC_ALL=C
sizes=$(du -sb --total /opt /usr /etc /var /home)
used=$(printf '%s\n' "$sizes" | awk '$2=="total" {print $1}')
model_bytes=$(stat -c %s "$1")
test "$model_bytes" -gt 0
test "$used" -gt "$model_bytes"
printf '%s\n' "$sizes"
echo "WORKSPACE_INSTALL_BYTES=$used TARGET_BYTES=14000000000"
test "$used" -le 14000000000
