MOCK_IMAGE ?= quay.io/synthetic-maas/mock-inference:latest
LITELLM_IMAGE ?= quay.io/synthetic-maas/litellm-proxy:latest

.PHONY: build build-mock build-litellm push run run-local stop test verify deploy teardown

build: build-mock build-litellm

build-mock:
	podman build -t $(MOCK_IMAGE) -f mock-inference/Containerfile mock-inference/

build-litellm:
	podman build -t $(LITELLM_IMAGE) -f litellm-proxy/Containerfile litellm-proxy/

push:
	podman push $(MOCK_IMAGE)
	podman push $(LITELLM_IMAGE)

run: build
	cd deploy && docker compose up --build -d

stop:
	cd deploy && docker compose down

test-contracts: build-mock
	podman run -d --name maas-test -p 8081:8081 -p 9090:9090 $(MOCK_IMAGE)
	sleep 3
	python3 -m pytest test/ -v --tb=short; rc=$$?; podman stop maas-test; podman rm maas-test; exit $$rc

test: run
	sleep 10
	MAAS_URL=http://localhost:4000 bash scripts/verify.sh

verify:
	bash scripts/verify.sh

deploy:
	bash scripts/deploy.sh $(OVERLAY)

teardown:
	bash scripts/teardown.sh
