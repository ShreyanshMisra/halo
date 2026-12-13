#!/bin/bash
# Prepare a secret-free, immutable system Python runtime for the per-episode chroots.
set -eu
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-pytest libseccomp2
root=/tmp/ft_mt_pytest_runtime
mkdir -p "$root"/{usr/bin,usr/lib/python3,dev,tmp}
cp -L /usr/bin/python3 "$root/usr/bin/python3"
stdlib=$(/usr/bin/python3 -c 'import sysconfig; print(sysconfig.get_path("stdlib"))')
cp -a "$stdlib" "$root/usr/lib/"
cp -aL /usr/lib/python3/dist-packages "$root/usr/lib/python3/"
# Native modules load their dynamic dependencies after the child enters its private root.
{ ldd /usr/bin/python3; find "$stdlib/lib-dynload" -name '*.so' -exec ldd {} \;; } |
  awk '/=> \// {print $3} /^\s*\// {print $1} $1 ~ /^\// {print $1}' | sort -u |
  while read -r lib; do mkdir -p "$root$(dirname "$lib")"; cp -L "$lib" "$root$lib"; done
chmod -R go-w "$root"
# pytest opens this sink for logging. Keep its parent immutable and its writes bounded.
install -m 0666 /dev/null "$root/dev/null"
