# Workflow-CI - Ahmad-Naufal-Farras

Kriteria 3 MSML: CI re-training model dengan **MLflow Project** + **GitHub Actions**.

## Struktur
```
Workflow-CI/
├── .github/workflows/ci.yml     # workflow CI
└── MLProject/
    ├── MLProject                # definisi MLflow Project
    ├── conda.yaml               # environment
    ├── modelling.py             # entry point training
    └── breast_cancer_preprocessing.csv
```

## Trigger
Workflow berjalan otomatis pada `push` ke branch `main`/`master`, atau manual via
tab **Actions -> Run workflow** (workflow_dispatch). Setiap trigger melatih ulang
model dan mengunggah artefak `mlruns` sebagai artifact GitHub Actions.

## Jalankan lokal
```bash
cd MLProject
mlflow run . --env-manager local -P n_estimators=100
```
