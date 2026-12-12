# AWS experiment infrastructure

Terraform provisions one EC2 instance for CPU or GPU experiments. A separate
wrapper uploads the experiment runner over SSH, starts it, waits, and downloads
the results. **You start and destroy the instance manually.**

## Prerequisites

- Terraform >= 1.5
- AWS credentials with EC2 permissions
- An SSH client
- GPU profile only: g4dn service quota in the selected region
- A git remote for this repository

## 1. Generate the SSH key once

```bash
bash infra/keygen.sh
```

This creates `infra/keys/fractal_aws` and `.pub`. The private key stays local.
The public key is registered with EC2 by Terraform.

## 2. Start an instance

From the repository root:

```bash
cd infra/terraform
terraform init
terraform apply -var-file=cpu.tfvars
```

For GPU:

```bash
terraform apply -var-file=gpu.tfvars
```

Defaults:

- CPU: `c7i.4xlarge`, Ubuntu 24.04
- GPU: `g4dn.xlarge`, AWS Deep Learning Base OSS Nvidia Driver AMI (Ubuntu 22.04)
- Region: `us-east-1`
- Root volume: 50 GB CPU / 80 GB GPU, encrypted gp3
- SSH: port 22 from your current public IP only

Override region/AMI/network if needed:

```bash
terraform apply \
  -var-file=gpu.tfvars \
  -var 'region=us-west-2' \
  -var 'allowed_cidr=203.0.113.10/32'
```

The default VPC is used. If the account has no default VPC, set `subnet_id` to
a subnet in the default VPC or adapt `main.tf`.

## 3. Run experiments and download results

From the repository root:

```bash
./infra/run_remote.sh --profile cpu --experiment all
```

or:

```bash
./infra/run_remote.sh --profile gpu --experiment all
```

If the NVIDIA driver needs a different CUDA wheel, pass the index through:

```bash
CUDA_INDEX=https://download.pytorch.org/whl/cu121 \
  ./infra/run_remote.sh --profile gpu --experiment all
```

The script:

1. Reads Terraform outputs for the public IP, SSH user, and GPU flag.
2. Waits for SSH and cloud-init.
3. Uploads the remote experiment runner.
4. Clones the configured git branch on the instance.
5. Installs the CPU or CUDA environment.
6. Runs a smoke test, then the selected experiment suite.
7. Downloads reports, logs, checkpoints, environment details, and the run log.
8. Leaves the instance running.

Results are stored under:

```text
infra/results/<timestamp>-<profile>/
  results.tar.gz
  out/reports/...
  out/logs/...
  out/checkpoints/...
  out/environment.txt
  out/manifest.txt
  run.log
  terraform-output.json
```

### Repository and branch

By default, `run_remote.sh` converts `git remote get-url origin` to HTTPS and
uses branch `main`. Override with:

```bash
./infra/run_remote.sh \
  --profile gpu \
  --repo-url https://github.com/you/fractal.git \
  --branch main
```

For a private repository, use a short-lived token:

```bash
GIT_TOKEN=ghp_xxx ./infra/run_remote.sh --profile gpu
```

or a dedicated deploy key:

```bash
./infra/run_remote.sh \
  --profile gpu \
  --git-ssh-key ~/.ssh/fractal_deploy
```

Do not pass tokens in the URL; they can end up in logs.

### Experiment suites

| Name | What it runs |
| --- | --- |
| `smoke` | One 10-step FSM-LA run, eval, and benchmarks |
| `phase1` | GPT 2k/4.2k steps and FSM-LA 2k/4.2k steps, seed 1337 |
| `k_sweep` | FSM-LA K=2, 3, 6 at 2k steps |
| `data` | 30 MB slice, 20k stories, 5k steps, GPT and FSM-LA |
| `all` | `phase1`, then `k_sweep`, then `data` |

`all` is the default and can take a while, especially on CPU.

## 4. Destroy the instance

```bash
cd infra/terraform
terraform destroy -var-file=cpu.tfvars
```

Use the same tfvars file/region/variables used for apply.

## How it works

Terraform creates:

- default-VPC subnet selection
- SSH key pair
- security group restricted to the operator CIDR
- one EC2 instance with IMDSv2 required
- encrypted gp3 root volume
- user data that installs `git`, `curl`, and `uv`

The wrapper does not run `terraform apply` or `terraform destroy`. It only talks
to the instance over SSH.

## Troubleshooting

- **SSH timeout**: check `allowed_cidr`, the instance security group, and the
  key from `infra/keygen.sh`. Re-run `terraform apply` if you changed the CIDR.
- **GPU profile but `cuda_available: False`**: check `nvidia-smi` in the run
  log, then try `CUDA_INDEX=https://download.pytorch.org/whl/cu121` when
  installing. The remote runner calls `scripts/setup_cuda.sh`.
- **GPU quota**: g4dn.xlarge requires the `g4dn`/`g` quota in the target region.
- **No default VPC**: set `subnet_id` or adapt `main.tf`.
- **AMI not found**: pass `ami_id` explicitly or use another region.
- **Results missing**: the wrapper still downloads logs when the remote command
  fails; inspect `infra/results/<run>/run.log` and `out/logs/`.
- **Instance left running**: destroy it with the matching tfvars file.
