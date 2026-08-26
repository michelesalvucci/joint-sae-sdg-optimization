import sys
from pathlib import Path

from aws.constants import AZ_SUBNETS, STACK_NAME
sys.path.append(str(Path(__file__).parent.parent.parent))
from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet
from aws.resources.tags import get_cost_tags, get_iu_tags


def config_to_network(resources: dict, config: AwsSdgConfigurationSet, storage_type: str) -> dict:
    resources["PipelineVPC"] = {
        "Type": "AWS::EC2::VPC",
        "Properties": {
            "CidrBlock": "10.0.0.0/16",
            "EnableDnsSupport": True,
            "EnableDnsHostnames": True,
            "Tags": [{"Key": "Name", "Value": f"{STACK_NAME}-vpc"}] + get_cost_tags(config) + get_iu_tags(),
        },
    }

    # ─── Subnets (EC2/ECS worker tier – outbound via IGW) ───────────
    for _az_suffix, _az_name, _az_cidr in AZ_SUBNETS:
        resources[f"PipelineSubnet{_az_suffix}"] = {
            "Type": "AWS::EC2::Subnet",
            "Properties": {
                "VpcId": {"Ref": "PipelineVPC"},
                "CidrBlock": _az_cidr,
                "MapPublicIpOnLaunch": True,
                "AvailabilityZone": _az_name,
                "Tags": [{"Key": "Name", "Value": f"{STACK_NAME}-subnet-{_az_name}"}] + get_cost_tags(config) + get_iu_tags(),
            },
        }

    # ─── Internet Gateway ────────────────────────────────────────────
    resources["InternetGateway"] = {
        "Type": "AWS::EC2::InternetGateway",
        "Properties": {
            "Tags": get_cost_tags(config) + get_iu_tags(),
        },
    }
    resources["AttachGateway"] = {
        "Type": "AWS::EC2::VPCGatewayAttachment",
        "Properties": {
            "VpcId": {"Ref": "PipelineVPC"},
            "InternetGatewayId": {"Ref": "InternetGateway"},
        },
    }

    # ─── Route table (subnets → IGW) ────────────────────────────────
    resources["RouteTable"] = {
        "Type": "AWS::EC2::RouteTable",
        "Properties": {
            "VpcId": {"Ref": "PipelineVPC"},
            "Tags": [{"Key": "Name", "Value": f"{STACK_NAME}-rt"}] + get_cost_tags(config) + get_iu_tags(),
        },
    }
    resources["DefaultRoute"] = {
        "Type": "AWS::EC2::Route",
        "DependsOn": "AttachGateway",
        "Properties": {
            "RouteTableId": {"Ref": "RouteTable"},
            "DestinationCidrBlock": "0.0.0.0/0",
            "GatewayId": {"Ref": "InternetGateway"},
        },
    }
    for _az_suffix, _az_name, _az_cidr in AZ_SUBNETS:
        resources[f"SubnetRouteTableAssociation{_az_suffix}"] = {
            "Type": "AWS::EC2::SubnetRouteTableAssociation",
            "Properties": {
                "SubnetId": {"Ref": f"PipelineSubnet{_az_suffix}"},
                "RouteTableId": {"Ref": "RouteTable"},
            },
        }

    # ─── Security Group ──────────────────────────────────────────────
    # No inbound rules from internet – instances are reachable only via SSM.
    # Egress: HTTPS to internet (ECR, ECS, CloudWatch, SSM),
    # plus NFS to VPC when EFS is the storage backend.
    sg_egress: list[dict] = [
        {
            "IpProtocol": "tcp",
            "FromPort": 443,
            "ToPort": 443,
            "CidrIp": "0.0.0.0/0",
            "Description": "HTTPS to internet (ECR, ECS, CloudWatch, SSM)",
        },
    ]
    if storage_type == "EFS":
        sg_egress.append({
            "IpProtocol": "tcp",
            "FromPort": 2049,
            "ToPort": 2049,
            "CidrIp": "10.0.0.0/16",
            "Description": "NFS to EFS mount targets within VPC",
        })

    resources["SecurityGroup"] = {
        "Type": "AWS::EC2::SecurityGroup",
        "Properties": {
            "GroupDescription": "Pipeline SG - no inbound from internet, HTTPS egress only",
            "VpcId": {"Ref": "PipelineVPC"},
            "SecurityGroupIngress": [],
            "SecurityGroupEgress": sg_egress,
            "Tags": get_cost_tags(config) + get_iu_tags(),
        },
    }
    if storage_type == "EFS":
        resources["EFSSecurityGroupIngress"] = {
            "Type": "AWS::EC2::SecurityGroupIngress",
            "Properties": {
                "GroupId": {"Ref": "SecurityGroup"},
                "IpProtocol": "tcp",
                "FromPort": 2049,
                "ToPort": 2049,
                "SourceSecurityGroupId": {"Ref": "SecurityGroup"},
                "Description": "Allow NFS traffic for EFS mounts",
            },
        }

    # ─── S3 Gateway Endpoint (free – associated with route table) ────
    resources["S3GatewayEndpoint"] = {
        "Type": "AWS::EC2::VPCEndpoint",
        "Properties": {
            "VpcId": {"Ref": "PipelineVPC"},
            "ServiceName": {"Fn::Sub": "com.amazonaws.${AWS::Region}.s3"},
            "VpcEndpointType": "Gateway",
            "RouteTableIds": [{"Ref": "RouteTable"}],
            "Tags": get_cost_tags(config) + get_iu_tags(),
        },
    }

    return resources
