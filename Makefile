.PHONY: help serve build up down test export lint format deploy install

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install serving + dev dependencies
	pip install -r requirements-serving.txt
	pip install pytest httpx ruff

serve: ## Run API locally (auto-reload)
	python scripts/serve.py

export: ## Train and export model artifacts (requires MIMIC-IV data)
	python scripts/export_models.py

export-smoke: ## Quick smoke export (1 target, 1 level)
	python scripts/export_models.py --smoke

build: ## Build Docker image
	docker build -t ppml-serving .

up: ## Start services with docker compose
	docker compose up -d

down: ## Stop services
	docker compose down

test: ## Run pytest
	pytest tests/ -v

lint: ## Run ruff linter
	ruff check src/serving/ tests/ scripts/

format: ## Auto-format with ruff
	ruff format src/serving/ tests/ scripts/

deploy: ## Deploy to Fly.io
	flyctl deploy
