#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p keys

if [ ! -f keys/fractal_aws ]; then
  ssh-keygen -t ed25519 -N "" -C "fractal-aws" -f keys/fractal_aws
fi

chmod 600 keys/fractal_aws
chmod 644 keys/fractal_aws.pub
echo "private key: $(pwd)/keys/fractal_aws"
echo "public key:  $(pwd)/keys/fractal_aws.pub"
