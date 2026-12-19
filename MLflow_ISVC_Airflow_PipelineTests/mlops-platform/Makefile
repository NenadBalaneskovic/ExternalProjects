COMPOSE ?= podman-compose
.PHONY: up down logs ps trigger test clean
up:
	$(COMPOSE) up -d --build
down:
	$(COMPOSE) down
logs:
	$(COMPOSE) logs -f --tail=100
ps:
	podman ps
trigger:
	podman exec $$(podman ps -qf name=airflow) airflow dags trigger iris_mlops_end_to_end
test:
	./smoke_test.sh
clean:
	$(COMPOSE) down -v
