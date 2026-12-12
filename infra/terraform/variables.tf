variable "region" {
  description = "AWS region."
  type        = string
  default     = "us-east-1"
}

variable "gpu" {
  description = "Use the NVIDIA Deep Learning AMI instead of Ubuntu."
  type        = bool
  default     = false
}

variable "instance_type" {
  description = "EC2 instance type."
  type        = string
  default     = "c7i.4xlarge"
}

variable "ami_id" {
  description = "Optional explicit AMI override. Empty means auto-select."
  type        = string
  default     = ""
}

variable "root_volume_gb" {
  description = "Encrypted gp3 root volume size."
  type        = number
  default     = 50
}

variable "name_prefix" {
  description = "Prefix for AWS resource names."
  type        = string
  default     = "fractal"
}

variable "allowed_cidr" {
  description = "CIDR allowed to SSH. Empty auto-detects the current public IP."
  type        = string
  default     = ""
}

variable "subnet_id" {
  description = "Optional subnet ID. Empty uses the first subnet in the default VPC."
  type        = string
  default     = ""
}

variable "public_key_path" {
  description = "Path to the SSH public key registered with EC2."
  type        = string
  default     = "../keys/fractal_aws.pub"
}

variable "ssh_user" {
  description = "Linux login user for the AMI."
  type        = string
  default     = "ubuntu"
}
