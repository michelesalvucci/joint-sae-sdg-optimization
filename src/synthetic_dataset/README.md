### Buil immagine
sudo docker build . -t synthetic-dataset-generator:2026.03.21.2

sudo docker build . -t synthetic-dataset-evaluator:2026.03.25.1

### Pull on AWS
```
aws ecr get-login-password --region <region> | sudo docker login --username AWS --password-stdin "<account>.dkr.ecr.<region>.amazonaws.com"

docker images
```

```
sudo docker tag "$(sudo docker images -q synthetic-dataset-generator:<version>)" <account>.dkr.ecr.<region>.amazonaws.com/synthetic-dataset-generator:<version>

sudo docker push 492450522567.dkr.ecr.<region>.amazonaws.com/synthetic-dataset-generator:<version>
```

```
sudo docker tag "$(sudo docker images -q synthetic-dataset-evaluator:<version>)" <account>.dkr.ecr.<region>.amazonaws.com/synthetic-dataset-evaluator:<version>

sudo docker push 492450522567.dkr.ecr.<region>.amazonaws.com/synthetic-dataset-evaluator:<version>
```
