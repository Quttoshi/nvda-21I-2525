# Run inside the app container:  docker compose exec app make test | make train
.PHONY: test train status evidence

test:
	python -m pytest -q

train:
	python -m nvda.cli train

status:
	python -m nvda.cli status

evidence:
	python /app/scripts/export_evidence.py
