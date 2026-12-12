provider "aws" {
  region = var.region
}

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

data "http" "my_ip" {
  count = var.allowed_cidr == "" ? 1 : 0
  url   = "https://checkip.amazonaws.com"
}

data "aws_ami" "ubuntu" {
  count       = var.gpu || var.ami_id != "" ? 0 : 1
  most_recent = true
  owners      = ["099720109477"]

  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*"]
  }

  filter {
    name   = "architecture"
    values = ["x86_64"]
  }

  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }
}

data "aws_ami" "dlami" {
  count       = var.gpu && var.ami_id == "" ? 1 : 0
  most_recent = true
  owners      = ["amazon"]

  filter {
    name   = "name"
    values = ["Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) *"]
  }

  filter {
    name   = "architecture"
    values = ["x86_64"]
  }

  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }
}

locals {
  selected_ami = var.ami_id != "" ? var.ami_id : (
    var.gpu ? try(data.aws_ami.dlami[0].id, "") : try(data.aws_ami.ubuntu[0].id, "")
  )
  subnet_id    = var.subnet_id != "" ? var.subnet_id : sort(data.aws_subnets.default.ids)[0]
  allowed_cidr = var.allowed_cidr != "" ? var.allowed_cidr : "${trimspace(try(data.http.my_ip[0].response_body, ""))}/32"
  public_key   = startswith(var.public_key_path, "/") ? var.public_key_path : "${path.module}/${var.public_key_path}"
}

resource "random_id" "suffix" {
  byte_length = 4
}

resource "aws_key_pair" "this" {
  key_name   = "${var.name_prefix}-${random_id.suffix.hex}"
  public_key = file(local.public_key)

  tags = {
    Project = "fractal"
    RunId   = random_id.suffix.hex
  }
}

resource "aws_security_group" "this" {
  name_prefix = "${var.name_prefix}-"
  description = "SSH access for fractal experiments"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description = "SSH from operator"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [local.allowed_cidr]
  }

  egress {
    description = "All outbound"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Project = "fractal"
    RunId   = random_id.suffix.hex
  }

  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_instance" "this" {
  ami                         = local.selected_ami
  instance_type               = var.instance_type
  key_name                    = aws_key_pair.this.key_name
  subnet_id                   = local.subnet_id
  vpc_security_group_ids      = [aws_security_group.this.id]
  associate_public_ip_address = true
  user_data                   = file("${path.module}/user_data.sh.tftpl")
  user_data_replace_on_change = true

  instance_initiated_shutdown_behavior = "terminate"

  root_block_device {
    volume_size = var.root_volume_gb
    volume_type = "gp3"
    encrypted   = true
  }

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 2
  }

  tags = {
    Name    = "${var.name_prefix}-${var.gpu ? "gpu" : "cpu"}"
    Project = "fractal"
    RunId   = random_id.suffix.hex
    GPU     = tostring(var.gpu)
  }

  depends_on = [aws_security_group.this]

  lifecycle {
    precondition {
      condition     = local.selected_ami != ""
      error_message = "No AMI found. Set ami_id or use a region with the requested AMI."
    }
  }
}
