output "public_ip" {
  description = "Public IP of the experiment instance."
  value       = aws_instance.this.public_ip
}

output "instance_id" {
  description = "EC2 instance ID."
  value       = aws_instance.this.id
}

output "instance_type" {
  description = "EC2 instance type."
  value       = aws_instance.this.instance_type
}

output "ssh_user" {
  description = "SSH login user."
  value       = var.ssh_user
}

output "gpu" {
  description = "Whether this is a GPU profile."
  value       = var.gpu
}

output "region" {
  description = "AWS region."
  value       = var.region
}

output "run_id" {
  description = "Random suffix used for this deployment."
  value       = random_id.suffix.hex
}

output "key_name" {
  description = "EC2 key pair name."
  value       = aws_key_pair.this.key_name
}
