### Buil immagine
sudo docker build . -t synthetic-dataset-generator:2026.03.21.2

sudo docker build . -t synthetic-dataset-evaluator:2026.03.25.1

### Pull on AWS
```
aws ecr get-login-password --region us-east-1 | sudo docker login --username AWS --password-stdin "492450522567.dkr.ecr.us-east-1.amazonaws.com"

docker images
```

```
sudo docker tag "$(sudo docker images -q synthetic-dataset-generator:2026.03.21.2)" 492450522567.dkr.ecr.us-east-1.amazonaws.com/synthetic-dataset-generator:2026.03.21.2

sudo docker push 492450522567.dkr.ecr.us-east-1.amazonaws.com/synthetic-dataset-generator:2026.03.21.2
```

```
sudo docker tag "$(sudo docker images -q synthetic-dataset-evaluator:2026.03.25.1)" 492450522567.dkr.ecr.us-east-1.amazonaws.com/synthetic-dataset-evaluator:2026.03.25.1

sudo docker push 492450522567.dkr.ecr.us-east-1.amazonaws.com/synthetic-dataset-evaluator:2026.03.25.1
```
