#!/usr/bin/env bash
set -Eeuo pipefail

if [[ "$(. /etc/os-release && printf '%s' "$VERSION_ID")" != "20.04" ]]; then
  printf 'Warning: this snapshot was verified on Ubuntu 20.04.\n' >&2
fi

sudo apt-get update
sudo apt-get install -y \
  build-essential \
  ca-certificates \
  cmake \
  git \
  libapr1-dev \
  libaprutil1-dev \
  libboost-all-dev \
  libssl-dev \
  libusb-1.0-0-dev \
  ninja-build \
  pkg-config

printf 'System build dependencies are installed.\n'

