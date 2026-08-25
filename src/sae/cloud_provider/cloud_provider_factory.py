class CloudProviderFactory:

    @staticmethod
    def get_cloud_provider(provider_name):
        if provider_name == "AWS":
            from .aws_provider import AwsProvider
            return AwsProvider()
        elif provider_name == "Azure":
            from .azure_provider import AzureProvider
            return AzureProvider()
        else:
            raise ValueError(f"Unsupported cloud provider: {provider_name}")
