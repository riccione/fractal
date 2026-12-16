# AWS experiment infrastructure

Terraform provisions one EC2 instance for CPU or GPU experiments. A separate
wrapper uploads the experiment runner over SSH, starts it, waits, and downloads
the results. You can start and destroy the instance manually, or use
`infra/run_matrix.sh` to apply, run the selected experiment suite, download
results, and destroy in one command.

## Prerequisites

- Terraform >= 1.5
- AWS API credentials for EC2 (see below)
- An SSH client (`ssh`, `scp`, and `ssh-keygen`)
- AWS CLI v2 (optional; used by the credential setup/verification examples)
- GPU profile only: g4dn service quota in the selected region
- A git remote for this repository

## AWS credentials and keys

Two different kinds of keys are involved. Neither belongs in the repository.

### 1. AWS API credentials (for Terraform and AWS CLI)

Terraform uses the standard AWS SDK credential chain. Configure credentials in
one of these ways:

**Local IAM user (development only):**

```bash
aws configure --profile fractal
export AWS_PROFILE=fractal
```

This writes the access key and secret to `~/.aws/credentials` and the default
region to `~/.aws/config`.

**IAM Identity Center / SSO:**

```bash
aws configure sso
aws sso login --profile fractal
export AWS_PROFILE=fractal
```

**Temporary role credentials or CI:** set `AWS_ACCESS_KEY_ID`,
`AWS_SECRET_ACCESS_KEY`, and (when present) `AWS_SESSION_TOKEN` in the
environment, and optionally `AWS_REGION`. An EC2 instance role or CloudShell
session also works without any key files.

Verify the identity before running Terraform:

```bash
aws sts get-caller-identity
```

The credentials need EC2 permissions in the region set by `var.region`
(default `us-east-1`). Do not put AWS keys in `*.tfvars`, Terraform files,
git URLs, or READMEs. `infra/keys/` and Terraform state are already ignored by
`.gitignore`.

For a sandbox account, `AmazonEC2FullAccess` plus `sts:GetCallerIdentity` is
sufficient; no IAM, S3, or DynamoDB permissions are required by this stack.
A tighter least-privilege policy needs at least:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "ec2:Describe*",
        "ec2:ImportKeyPair",
        "ec2:CreateKeyPair",
        "ec2:DeleteKeyPair",
        "ec2:CreateSecurityGroup",
        "ec2:DeleteSecurityGroup",
        "ec2:AuthorizeSecurityGroupIngress",
        "ec2:RevokeSecurityGroupIngress",
        "ec2:RunInstances",
        "ec2:TerminateInstances",
        "ec2:CreateTags",
        "ec2:DeleteTags",
        "ec2:CreateVolume",
        "ec2:DeleteVolume",
        "ec2:AttachVolume",
        "ec2:DetachVolume",
        "sts:GetCallerIdentity"
      ],
      "Resource": "*"
    }
  ]
}
```

If `terraform plan` or `apply` reports an `AccessDenied` for another EC2
action (provider versions occasionally refresh extra attributes), add that
action or use broader EC2 permissions for the account.

Before provisioning, check in the chosen region:

- **Quota:** `c7i.4xlarge` uses standard On-Demand vCPU quota; `g4dn.xlarge`
  needs On-Demand G/VT quota (new accounts often start at zero—request an
  increase via Service Quotas before running the GPU profile).
- **Networking:** the config uses the account's default VPC and a public IP;
  if there is no default VPC, set `subnet_id` (and adapt the VPC lookup). The
  instance needs outbound internet for GitHub, PyPI/uv, PyTorch/CUDA wheels,
  and the TinyStories download.
- **SSH access:** leave `allowed_cidr` empty to auto-detect your current public
  IP via `https://checkip.amazonaws.com`, or set e.g.
  `-var 'allowed_cidr=203.0.113.10/32'`. Port 22 is restricted to that CIDR.

Useful variables are in `infra/terraform/variables.tf`:
`region`, `gpu`, `instance_type`, `ami_id`, `root_volume_gb`, `name_prefix`,
`allowed_cidr`, `subnet_id`, `public_key_path`, and `ssh_user`. The checked-in
`cpu.tfvars` and `gpu.tfvars` contain only non-secret sizing defaults.

Terraform uses a local state file (`infra/terraform/terraform.tfstate`,
ignored by git). No S3 bucket or DynamoDB lock table is required. Keep the
state file until the instance is destroyed; deleting it while resources exist
loses Terraform's tracking of the instance. `run_matrix.sh` applies and then
destroys with the same local state.

You can check configuration without creating infrastructure:

```bash
cd infra/terraform
terraform init -input=false
terraform validate
terraform plan -var-file=cpu.tfvars
```

`terraform plan` reads AWS state but does not provision resources. Do not run
`terraform apply` until you intend to create a billable instance.
`run_matrix.sh` also supports `--dry-run` to print its commands without
provisioning.

### 2. EC2 SSH key pair (for logging into the instance)

This is separate from AWS API credentials. Generate a local Ed25519 key pair
once:

```bash
bash infra/keygen.sh
```

It writes:

- `infra/keys/fractal_aws` — private key, stays local and is git-ignored;
- `infra/keys/fractal_aws.pub` — public key, registered as an EC2 key pair by
  Terraform.

You do **not** need to create or download a `.pem` key pair in the AWS console.
`run_remote.sh` and `run_matrix.sh` use the local private key over SSH. Never
commit `infra/keys/`.

### 3. Optional non-AWS credentials

If the repository is private, the instance needs a GitHub credential to clone
it: pass a short-lived `GIT_TOKEN=...` environment variable or
`--git-ssh-key PATH` to `run_remote.sh`/`run_matrix.sh`. This is separate from
AWS credentials. For the GPU profile, `CUDA_INDEX` optionally overrides the
PyTorch CUDA wheel index and is just a URL, not a key.

## Start an instance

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

Override region/CIDR/AMI/subnet if needed:

```bash
terraform apply \
  -var-file=gpu.tfvars \
  -var 'region=us-west-2' \
  -var 'allowed_cidr=203.0.113.10/32' \
  -var 'ami_id=ami-0123456789abcdef0'
```

The default VPC is used. If the account has no default VPC, set `subnet_id` to
a subnet in the default VPC or adapt `main.tf`.

## Run experiments and download results

From the repository root:

```bash
./infra/run_remote.sh --profile cpu --experiment all
```

or:

```bash
./infra/run_remote.sh --profile gpu --experiment all
```

For the full comparison matrix, use the one-command wrapper. It applies
Terraform, runs the matrix (or another selected suite), downloads the results,
and destroys the instance unless `--keep` is set:

```bash
./infra/run_matrix.sh \
  --profile cpu \
  --experiment matrix \
  --branch main \
  --threads 8 \
  --seeds "1337 1338 1339"
```

Use `--dry-run` to inspect the commands without launching anything, and
`--keep` to leave the instance running for debugging.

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
6. Runs the selected experiment suite (`all` starts with the smoke/verification
   checks, then phase1, k_sweep, data, matrix, and research).
7. Downloads reports, logs, checkpoints, environment details, and the run log.
8. Leaves the instance running unless `--destroy` is passed.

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

By default, `run_remote.sh` uses `git remote get-url origin` (converting a
GitHub SSH URL to HTTPS) and branch `main`. `run_matrix.sh` defaults to the
current local branch, which is usually what you want while developing. The
chosen branch must exist on the remote because the EC2 instance clones it from
GitHub—push your branch before running (or pass `--branch` for a pushed
branch). Override with:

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
| `smoke` | Per seed: one short FSM-LA run with eval/bench, plus `verify_research.py`, `smoke_models.py`, and `src.parity` |
| `phase1` | Per seed: GPT 2k/4.2k steps and FSM-LA 2k/4.2k steps |
| `k_sweep` | Per seed: FSM-LA K=2, 3, 6 at 2k steps |
| `data` | 30 MB slice, up to 20k stories (10k if the slice is smaller), 5k steps, GPT and FSM-LA, per seed |
| `matrix` | `src.compare` across the curated full variant set, with eval, benchmarks, and probes |
| `research` | `scripts/research_cheaper.py` across research-only variants (local context, Muon, prior/distillation, EMA, value residuals, non-transformers) |
| `all` | `smoke`, `phase1`, `k_sweep`, `data`, `matrix`, and `research` |

`matrix` is the suite for architecture/optimizer comparisons. Its default list
covers the historical baselines and the new efficiency/non-transformer work:

```text
gpt-sdpa gpt-2l gpt-3l
fsm-la-chunk fsm-la-k1 gpt-hybrid-1-1 gpt-hybrid-1-3 fsm-r
lru gla recursive-2x2 recursive-1x4 fractal vsa nca mdlm
mor-2 mor-4 lowrank-r32 lowrank-r16 mod-c33 mod-c50
value-residual local-conv5 local-bigram local-hist3 local-both
local-hist3-adam1e3 local-noattn local-lru-hist3 local-gla-hist3 nca-hist3
adam-1e3 muon-gpt muon-local-hist3 muon-local-noattn muon-nca muon-fsm-la
```

`research` runs the research harness variants that need special training
objectives (for example n-gram soft-target distillation and prior schedules).
Its default `--research-variants all` runs every registered research variant.
Use `--research-variants` to select a subset:

```bash
./infra/run_matrix.sh \
  --profile gpu \
  --experiment research \
  --research-variants "gpt adam-1e3 local-hist3 local-noattn muon-nest-lr01-local-hist3 muon-nest-lr01-local-hist3-distill-b1" \
  --seeds "1337 1338 1339" \
  --stories 2000 --steps 2000
```

`matrix` writes `compare_*.json`/`.md`, per-run eval reports, benchmark reports,
probe JSON files (`reports/<variant>_s<seed>_probes.json`), and checkpoints.
`research` writes `research_*.json`/`.md` (it does not save checkpoints or run
benchmarks/probes). All are written under the run's `out/` directory.

Run everything in one go:

```bash
./infra/run_matrix.sh --profile gpu --experiment all --threads 4 --max-wait 43200
```

Use a smaller `--max-wait` if you want the wrapper to stop waiting earlier;
results collected so far are still downloaded.

Matrix options:

```bash
./infra/run_remote.sh \
  --profile cpu \
  --experiment matrix \
  --branch main \
  --threads 8 \
  --seeds "1337 1338 1339" \
  --variants "lru gla mdlm recursive-2x2 fractal vsa nca" \
  --stories 2000 --steps 2000 --eval-every 250 \
  --batch 16 --block-size 128 --test-stories 500
```

For a token-matched long-context run:

```bash
./infra/run_remote.sh \
  --profile cpu --experiment matrix \
  --branch main --threads 8 \
  --seeds "1337 1338 1339" \
  --block-size 512 --steps 500
```

Use `--threads 8` on `c7i.4xlarge` and `--threads 4` on `g4dn.xlarge`.
`--threads 0` uses every vCPU and can oversubscribe the physical cores.

For BPE:

```bash
./infra/run_matrix.sh \
  --profile cpu --threads 8 \
  --tokenizer bpe --bpe-vocab-size 16384 \
  --seeds "1337 1338 1339" \
  --target-bpc 1.8
```

`run_remote.sh` accepts the same `--tokenizer`, `--bpe-vocab-size`, and
`--bpe-min-frequency` options. `run_matrix.sh` forwards them automatically.
The checkpoint stores the tokenizer state, so `evaluate`, `bench`, and
`probes` work without rebuilding it.

For Token Superposition Training, note that `--data-unit bags` is only
supported for `gpt`, `fsm-la`, `gpt-hybrid`, `lru`, `gla`, `recursive`,
`fractal`, and `nca`. Pass a compatible subset rather than the full matrix
default:

```bash
./infra/run_matrix.sh \
  --profile cpu --threads 8 \
  --tokenizer unicode \
  --data-unit bags --bag-size 4 --bag-ratio 0.3 \
  --variants "gpt-sdpa fsm-la-chunk lru gla recursive-2x2 fractal nca" \
  --seeds "1337 1338 1339" \
  --target-bpc 1.8
```

`run_remote.sh` and `run_matrix.sh` also accept `--data-unit`, `--bag-size`,
`--bag-ratio`, and `--bag-weight`. The remote runner passes them to every
training run and records them in the manifest.

Use `--destroy` with `run_remote.sh` to destroy the instance after downloading
results. The `run_matrix.sh` wrapper does this automatically.

`all` is the default for `run_remote.sh` and can take a long time, especially on
CPU. The default `--max-wait` is 43200 seconds (12 hours); use `--max-wait` to
adjust. `research` is char/token-only; for BPE/byte tokenizers use `matrix` or
the individual `phase1`/`k_sweep`/`data` suites.

## Destroy the instance

`run_matrix.sh` destroys the instance automatically after downloading results
unless `--keep` is set. `run_remote.sh --destroy` does the same for a manual
run. Otherwise, destroy it explicitly:

```bash
cd infra/terraform
terraform destroy -var-file=cpu.tfvars
```

Use the same tfvars file/region/variables used for apply. For example:

```bash
cd infra/terraform
terraform destroy -var-file=gpu.tfvars -var 'region=us-west-2'
```

## How it works

Terraform creates:

- default-VPC subnet selection
- SSH key pair
- security group restricted to the operator CIDR
- one EC2 instance with IMDSv2 required
- encrypted gp3 root volume
- user data that installs `git`, `curl`, and `uv`

`run_remote.sh` does not run `terraform apply`; it only talks to an existing
instance over SSH. Pass `--destroy` to tear the instance down after results are
downloaded. `run_matrix.sh` is the full wrapper: it runs `terraform init` and
`terraform apply`, calls `run_remote.sh` with the selected `--experiment`, and
runs `terraform destroy` on exit unless `--keep` is set.

## Troubleshooting

- **SSH timeout**: check `allowed_cidr`, the instance security group, and the
  key from `infra/keygen.sh`. Re-run `terraform apply` if you changed the CIDR.
- **GPU profile but `cuda_available: False`**: check `nvidia-smi` in the run
  log, then try `CUDA_INDEX=https://download.pytorch.org/whl/cu121` when
  installing. The remote runner calls `scripts/setup_cuda.sh`.
- **GPU quota**: g4dn.xlarge requires the `g4dn`/`g` quota in the target region.
- **`matrix` rejects a variant**: the instance cloned an older branch. Use
  `--branch main` (or a newer branch) and make sure the variant exists in
  `src/compare.py`.
- **`research` takes very long**: lower `--research-variants` from `all` to a
  subset, or reduce `--stories`/`--steps` for a screening run.
- **CPU run is slower than expected**: use `--threads 8` on `c7i.4xlarge`.
  `--threads 0` selects all 16 vCPUs and can oversubscribe the 8 physical cores.
- **`terraform destroy` fails after a custom apply**: pass the same
  `TF_VAR_*` environment variables or tfvars used for `apply`.
- **No default VPC**: set `subnet_id` or adapt `main.tf`.
- **AMI not found**: pass `ami_id` explicitly or use another region.
- **Results missing**: the wrapper still downloads logs when the remote command
  fails; inspect `infra/results/<run>/run.log` and `out/logs/`.
- **Instance left running**: destroy it with the matching tfvars file.
