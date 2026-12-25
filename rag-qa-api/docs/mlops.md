# MLOps and deployment
## Serving a model
Wrap the model in an API such as FastAPI, validate the input, and package it in a Docker container so it runs the same everywhere.
## Keeping it healthy
Track experiments with MLflow, version code and models, test automatically in CI, and monitor for data drift: live inputs moving away from the training distribution, which is a signal to retrain.
