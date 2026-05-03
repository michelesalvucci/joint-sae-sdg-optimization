import math
import sys, os
from pathlib import Path

from aws.constants import AZ_SUBNETS, STACK_NAME
sys.path.append(str(Path(__file__).parent.parent.parent))
from entity.configuration_set_aws import ConfigurationSetAWS
from aws.resources.tags import get_cost_tags, get_iu_tags


def config_to_network(resources: dict, config: ConfigurationSetAWS, storage_type: str) -> dict:
    resources["PipelineVPC"] = {
        "Type": "AWS::EC2::VPC",
        "Properties": {
            "CidrBlock": "10.0.0.0/16",
            "EnableDnsSupport": True,
            "EnableDnsHostnames": True,
            "Tags": [{"Key": "Name", "Value": f"{STACK_NAME}-vpc"}] + get_cost_tags(config) + get_iu_tags(),
        },
    }
    # One subnet per AZ so the ASG can pick whichever AZ has capacity.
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
    resources["RouteTable"] = {
        "Type": "AWS::EC2::RouteTable",
        "Properties": {
            "VpcId": {"Ref": "PipelineVPC"},
            "Tags": get_cost_tags(config) + get_iu_tags(),
        },
    }
    resources["PublicRoute"] = {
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
    resources["SecurityGroup"] = {
        "Type": "AWS::EC2::SecurityGroup",
        "Properties": {
            "GroupDescription": "Pipeline SG - egress only",
            "VpcId": {"Ref": "PipelineVPC"},
            "SecurityGroupEgress": [{
                "IpProtocol": "-1",
                "CidrIp": "0.0.0.0/0",
            }],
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

    # ================================================================ #
    #  VPC Endpoints (private connectivity – no IGW/NAT required)        #
    # ================================================================ #
    # Allow HTTPS from instances to interface endpoint ENIs (same SG).
    resources["VPCEndpointHTTPSIngress"] = {
        "Type": "AWS::EC2::SecurityGroupIngress",
        "Properties": {
            "GroupId": {"Ref": "SecurityGroup"},
            "IpProtocol": "tcp",
            "FromPort": 443,
            "ToPort": 443,
            "SourceSecurityGroupId": {"Ref": "SecurityGroup"},
            "Description": "Allow HTTPS from instances to VPC interface endpoint ENIs",
        },
    }
    # S3 Gateway endpoint (free): required for ECR image-layer pulls and S3 storage.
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
    # Interface endpoints: ECS agent registration, ECR image pulls,
    # CloudWatch Logs (log driver), and SSM (AmazonSSMManagedInstanceCore).
    for _endpoint_res, _svc_suffix in [
        ("ECSEndpoint",         "ecs"),
        ("ECSAgentEndpoint",    "ecs-agent"),
        ("ECSTelemEndpoint",    "ecs-telemetry"),
        ("ECRApiEndpoint",      "ecr.api"),
        ("ECRDkrEndpoint",      "ecr.dkr"),
        ("LogsEndpoint",        "logs"),
        ("SSMEndpoint",         "ssm"),
        ("SSMMessagesEndpoint", "ssmmessages"),
        ("EC2MessagesEndpoint", "ec2messages"),
    ]:
        resources[_endpoint_res] = {
            "Type": "AWS::EC2::VPCEndpoint",
            "Properties": {
                "VpcId": {"Ref": "PipelineVPC"},
                "ServiceName": {"Fn::Sub": f"com.amazonaws.${{AWS::Region}}.{_svc_suffix}"},
                "VpcEndpointType": "Interface",
                "SubnetIds": [{"Ref": f"PipelineSubnet{s}"} for s in ("A", "B", "C")],
                "SecurityGroupIds": [{"Ref": "SecurityGroup"}],
                "PrivateDnsEnabled": True,
                "Tags": get_cost_tags(config) + get_iu_tags(),
            },
        }

    return resources
