import boto3
import json
import numpy as np
from config import ENDPOINT_NAME, AWS_REGION

runtime = boto3.client("sagemaker-runtime", region_name=AWS_REGION)


def get_embeddings(texts):
    """
    Calls SageMaker endpoint and returns embeddings
    """
    payload = {
        "texts": texts
    }

    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Body=json.dumps(payload)
    )

    result = json.loads(response["Body"].read())
    embeddings = np.array(result["embeddings"])
    return embeddings