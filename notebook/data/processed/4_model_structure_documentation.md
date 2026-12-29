# Full-Stack ML Application Modular Structure

## Forecasting Unscheduled Equipment Failure in Smart Industrial Plants

Development blueprint for a structured-data binary classification application. Train candidate machine learning models independently in Jupyter notebooks, deploy one selected preprocessing-and-model pipeline (`HistGradientBoostingClassifier`) through FastAPI, and consume 7-day failure risk predictions using an HTML5, CSS3, and vanilla JavaScript frontend.

---

## 1. Root Project Structure

```text
smart-plant-failure-forecasting/
├── machine_learning/
├── backend/
├── frontend/
├── database/
├── deployment/
├── documentation/
│   ├── project_documentation.md
│   ├── architecture.md
│   ├── data_dictionary.md
│   ├── api_documentation.md
│   ├── database_design.md
│   ├── model_card.md
│   ├── deployment_guide.md
│   └── user_manual.md
├── docker-compose.yml
├── .env.example
├── .gitignore
├── README.md
└── .github/
    └── workflows/
        ├── backend_ci.yml
        ├── frontend_ci.yml
        └── deployment.yml
```

**Technology stack:** Python, Pandas, NumPy, scikit-learn (`HistGradientBoostingClassifier`, `RandomForestClassifier`, `LogisticRegression`), SHAP, Joblib, FastAPI, PostgreSQL, SQLAlchemy, Alembic, Pydantic, APScheduler, HTML5, CSS3, vanilla JavaScript, Chart.js, Pytest, Playwright, Docker, and Nginx.

---

## 2. Machine Learning Modular Structure

Training datasets, notebooks, and reusable pipeline modules for forecasting `unscheduled_failure_within_7d`.

```text
machine_learning/
├── datasets/
│   ├── raw/
│   │   └── IoT_Operations.csv
│   ├── processed/
│   │   ├── cleaned_IoT_Operations.csv
│   │   └── engineered_IoT_Operations.csv
│   ├── split/
│   │   ├── X_train.csv
│   │   ├── X_test.csv
│   │   ├── y_train.csv
│   │   └── y_test.csv
│   └── data_dictionary.csv
└── notebooks/
    ├── 01_data_understanding.ipynb
    ├── 02_exploratory_data_analysis.ipynb
    ├── 03_data_cleaning.ipynb
    ├── 04_feature_engineering.ipynb
    ├── 05_data_preprocessing.ipynb
    ├── 06_logistic_regression.ipynb
    ├── 07_random_forest.ipynb
    ├── 08_hist_gradient_boosting.ipynb
    ├── 09_model_comparison.ipynb
    ├── 10_hyperparameter_tuning.ipynb
    ├── 11_threshold_selection.ipynb
    ├── 12_model_explainability.ipynb
    ├── 13_final_model_evaluation.ipynb
    └── 14_final_model_export.ipynb
```

### 2.1 Machine Learning Source Modules

```text
machine_learning/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── data_validation.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── feature_selection.py
│   ├── preprocessing.py
│   ├── data_splitting.py
│   ├── imbalance_handling.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── model_comparison.py
│   ├── hyperparameter_tuning.py
│   ├── threshold_selection.py
│   ├── model_selection.py
│   ├── explainability.py
│   ├── model_export.py
│   └── prediction.py
├── requirements.txt
├── .gitignore
└── README.md
```

### 2.2 Machine Learning Outputs and Tests

Candidate model files remain in the training workspace. The production folder contains only the selected `HistGradientBoostingClassifier` pipeline and its deployment contract.

```text
machine_learning/
├── artifacts/
│   ├── candidates/
│   │   ├── logistic_regression.joblib
│   │   ├── random_forest.joblib
│   │   └── hist_gradient_boosting.joblib
│   └── production/
│       ├── best_model_pipeline.joblib
│       ├── feature_schema.json
│       ├── model_metadata.json
│       ├── model_metrics.json
│       └── risk_thresholds.json
├── evaluation/
│   ├── reports/
│   │   ├── eda_report.html
│   │   ├── data_quality_report.csv
│   │   ├── model_comparison.csv
│   │   └── final_model_report.json
│   ├── classification_reports/
│   │   ├── logistic_regression.json
│   │   ├── random_forest.json
│   │   └── hist_gradient_boosting.json
│   ├── confusion_matrices/
│   ├── roc_curves/
│   ├── precision_recall_curves/
│   ├── calibration_curves/
│   ├── feature_importance/
│   └── shap_explanations/
└── tests/
    ├── test_data_validation.py
    ├── test_data_cleaning.py
    ├── test_preprocessing.py
    ├── test_feature_engineering.py
    ├── test_model_loading.py
    └── test_prediction.py
```

Train the three candidate algorithms using the same chronological 80/20 split (`shuffle=False`) sorted by `observation_date`. Fit preprocessing only on training data. Use `TimeSeriesSplit(n_splits=5)` for comparison, tuning, and threshold selection; reserve the test set for final evaluation. Export the fitted preprocessing pipeline together with the approved classifier.

---

## 3. Backend Modular Structure

The layered FastAPI backend architecture is grouped by layer for readability; together they form one backend application.

```text
backend/
├── .vscode/
│   ├── settings.json
│   └── launch.json
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── api/
│   ├── config/
│   ├── core/
│   ├── db/
│   ├── middleware/
│   ├── models/
│   ├── repositories/
│   ├── scheduler/
│   ├── schemas/
│   ├── services/
│   └── utils/
├── artifacts/
│   └── ml/
│       ├── best_model_pipeline.joblib
│       ├── feature_schema.json
│       ├── model_metadata.json
│       ├── model_metrics.json
│       └── risk_thresholds.json
├── migrations/
│   ├── versions/
│   ├── env.py
│   └── script.py.mako
├── scripts/
│   ├── create_admin.py
│   ├── seed_database.py
│   ├── register_model.py
│   └── verify_model.py
├── logs/
│   └── .gitkeep
├── tests/
├── .env
├── .env.example
├── .gitignore
├── alembic.ini
├── requirements.txt
├── pytest.ini
├── Dockerfile
└── README.md
```

Use `.env` only locally; commit `.env.example` without secrets. The production model artifacts are transferred from `machine_learning/artifacts/production/` during controlled deployment.

### 3.1 Backend API, Configuration, and Core

API endpoints expose HTTP operations; configuration contains settings; core holds shared security, startup, and ML inference.

```text
backend/app/
└── api/
    ├── __init__.py
    ├── dependencies.py
    └── v1/
        ├── __init__.py
        ├── router.py
        └── endpoints/
            ├── __init__.py
            ├── auth.py
            ├── users.py
            ├── roles.py
            ├── facilities.py
            ├── assets.py
            ├── telemetry.py
            ├── predictions.py
            ├── risk_assessment.py
            ├── alerts.py
            ├── work_orders.py
            ├── maintenance_schedules.py
            ├── downtime_logs.py
            ├── notifications.py
            ├── dashboard.py
            ├── analytics.py
            ├── reports.py
            ├── model_monitoring.py
            ├── audit_logs.py
            └── health.py
```

#### 3.1 continued: Configuration and Core

```text
backend/app/
├── config/
│   ├── __init__.py
│   ├── settings.py
│   ├── database_config.py
│   ├── security_config.py
│   ├── ml_config.py
│   ├── email_config.py
│   ├── scheduler_config.py
│   └── logging_config.py
└── core/
    ├── __init__.py
    ├── security.py
    ├── permissions.py
    ├── exceptions.py
    ├── constants.py
    ├── enums.py
    ├── logging.py
    ├── lifespan.py
    └── ml/
        ├── __init__.py
        ├── model_loader.py
        ├── feature_builder.py
        ├── input_validator.py
        ├── predictor.py
        ├── risk_classifier.py
        ├── explainability.py
        ├── model_registry.py
        └── drift_detector.py
```

### 3.2 Backend Database, Middleware, and Models

Database modules manage connections and sessions. Middleware handles shared HTTP concerns. ORM models map to persistent entities.

```text
backend/app/
├── db/
│   ├── __init__.py
│   ├── base.py
│   ├── session.py
│   ├── connection.py
│   ├── init_db.py
│   └── seed.py
├── middleware/
│   ├── __init__.py
│   ├── authentication.py
│   ├── authorization.py
│   ├── cors.py
│   ├── error_handler.py
│   ├── request_logging.py
│   ├── rate_limiter.py
│   ├── request_id.py
│   └── security_headers.py
└── models/
    ├── __init__.py
    ├── base_model.py
    ├── user.py
    ├── role.py
    ├── user_role.py
    ├── facility.py
    ├── asset.py
    ├── telemetry_reading.py
    ├── failure_prediction.py
    ├── prediction_explanation.py
    ├── alert.py
    ├── work_order.py
    ├── maintenance_schedule.py
    ├── downtime_log.py
    ├── notification.py
    ├── model_version.py
    ├── model_monitoring.py
    └── audit_log.py
```

Enforce resource-level authorization in API dependencies and services. Log request metadata rather than sensitive credentials or internal secrets.

### 3.3 Backend Repositories and Scheduler

Repositories perform database operations; the scheduler handles periodic batch scoring and monitoring in a dedicated worker process.

```text
backend/app/
├── repositories/
│   ├── __init__.py
│   ├── base_repository.py
│   ├── user_repository.py
│   ├── role_repository.py
│   ├── facility_repository.py
│   ├── asset_repository.py
│   ├── telemetry_repository.py
│   ├── prediction_repository.py
│   ├── alert_repository.py
│   ├── work_order_repository.py
│   ├── maintenance_repository.py
│   ├── downtime_repository.py
│   ├── notification_repository.py
│   ├── analytics_repository.py
│   ├── model_repository.py
│   └── audit_repository.py
└── scheduler/
    ├── __init__.py
    ├── scheduler.py
    └── jobs/
        ├── __init__.py
        ├── batch_failure_scoring_job.py
        ├── high_risk_alert_job.py
        ├── overdue_pm_job.py
        ├── notification_job.py
        ├── daily_reliability_report_job.py
        └── model_drift_monitoring_job.py
```

Run periodic failure risk reassessments only for active industrial assets with valid telemetry inside the model's supported feature contract. Make scheduled jobs idempotent to avoid duplicate alerts or work orders.

### 3.4 Backend Schemas and Services

Pydantic schemas define API contracts. Services implement asset maintenance workflows, authorization-aware business logic, and prediction orchestration.

```text
backend/app/
├── schemas/
│   ├── __init__.py
│   ├── common_schema.py
│   ├── auth_schema.py
│   ├── user_schema.py
│   ├── role_schema.py
│   ├── facility_schema.py
│   ├── asset_schema.py
│   ├── telemetry_schema.py
│   ├── prediction_schema.py
│   ├── risk_schema.py
│   ├── alert_schema.py
│   ├── work_order_schema.py
│   ├── maintenance_schema.py
│   ├── downtime_schema.py
│   ├── notification_schema.py
│   ├── dashboard_schema.py
│   ├── analytics_schema.py
│   ├── report_schema.py
│   ├── model_monitoring_schema.py
│   └── audit_schema.py
└── services/
    ├── __init__.py
    ├── auth_service.py
    ├── user_service.py
    ├── role_service.py
    ├── facility_service.py
    ├── asset_service.py
    ├── telemetry_service.py
    ├── prediction_service.py
    ├── risk_assessment_service.py
    ├── alert_service.py
    ├── work_order_service.py
    ├── maintenance_service.py
    ├── downtime_service.py
    ├── notification_service.py
    ├── email_service.py
    ├── dashboard_service.py
    ├── analytics_service.py
    ├── report_service.py
    ├── model_monitoring_service.py
    └── audit_service.py
```

### 3.5 Backend Utilities and Tests

Shared helpers remain independent of domain workflows. Unit and integration tests verify behavior at the appropriate layer.

```text
backend/app/
└── utils/
    ├── __init__.py
    ├── validators.py
    ├── date_utils.py
    ├── pagination.py
    ├── response_utils.py
    ├── password_utils.py
    ├── token_utils.py
    ├── file_utils.py
    ├── email_utils.py
    ├── export_utils.py
    └── id_generator.py

backend/tests/
├── conftest.py
├── unit/
│   ├── test_auth_service.py
│   ├── test_asset_service.py
│   ├── test_prediction_service.py
│   ├── test_risk_classifier.py
│   ├── test_feature_builder.py
│   └── test_validators.py
└── integration/
    ├── test_auth_api.py
    ├── test_asset_api.py
    ├── test_prediction_api.py
    ├── test_work_order_api.py
    ├── test_permissions.py
    └── test_database.py
```

**Layering rule:** API → schemas and service → repository → ORM and database. The prediction service also invokes `core/ml/`. Repository modules must not make ML or maintenance scheduling decisions.

---

## 4. Frontend Modular Structure

A modular multi-page frontend using HTML5, CSS3, and vanilla JavaScript. No React, Angular, or Vue.

```text
frontend/
├── index.html
├── pages/
├── components/
│   ├── navbar.html
│   ├── sidebar.html
│   ├── footer.html
│   ├── breadcrumb.html
│   ├── modal.html
│   ├── confirmation-dialog.html
│   ├── loading-spinner.html
│   ├── notification-panel.html
│   ├── pagination.html
│   ├── empty-state.html
│   ├── error-state.html
│   ├── risk-badge.html
│   └── status-badge.html
├── assets/
│   ├── css/
│   ├── js/
│   ├── icons/
│   ├── fonts/
│   ├── images/
│   │   ├── logo.svg
│   │   └── illustrations/
│   └── vendor/
│       └── chart.min.js
├── tests/
│   ├── unit/
│   │   ├── validators.test.js
│   │   ├── formatters.test.js
│   │   └── api-client.test.js
│   └── e2e/
│       ├── login.spec.js
│       ├── asset-registration.spec.js
│       ├── failure-prediction.spec.js
│       ├── work-order.spec.js
│       └── permissions.spec.js
├── package.json
├── playwright.config.js
├── nginx.conf
├── Dockerfile
├── .gitignore
└── README.md
```

The frontend uses a shared API client, JavaScript service modules, page-specific modules, and reusable UI components. Frontend route guards supplement—but do not replace—backend authorization.

### 4.1 Frontend HTML Pages: Operations

Pages for authenticated dashboards, asset telemetry, and the predictive maintenance lifecycle.

```text
frontend/pages/
├── auth/
│   ├── login.html
│   ├── forgot-password.html
│   └── reset-password.html
├── dashboard/
│   ├── admin-dashboard.html
│   ├── plant-manager-dashboard.html
│   ├── reliability-engineer-dashboard.html
│   └── technician-dashboard.html
├── assets/
│   ├── asset-list.html
│   ├── register-asset.html
│   ├── asset-details.html
│   ├── edit-asset.html
│   └── telemetry-history.html
├── risk/
│   ├── risk-dashboard.html
│   ├── failure-prediction.html
│   ├── prediction-details.html
│   ├── high-risk-assets.html
│   ├── critical-assets.html
│   └── prediction-history.html
├── alerts/
│   ├── alert-list.html
│   └── alert-details.html
└── maintenance/
    ├── work-orders.html
    ├── create-work-order.html
    ├── work-order-details.html
    ├── pm-schedule.html
    └── downtime-logs.html
```

### 4.2 Frontend HTML Pages: Analytics and Administration

```text
frontend/pages/
├── analytics/
│   ├── failure-analytics.html
│   ├── sensor-trends.html
│   ├── facility-analytics.html
│   ├── risk-analytics.html
│   └── reliability-kpis.html
├── reports/
│   ├── reports.html
│   ├── failure-risk-report.html
│   ├── work-order-report.html
│   └── downtime-report.html
├── notifications/
│   └── notifications.html
├── administration/
│   ├── user-management.html
│   ├── create-user.html
│   ├── edit-user.html
│   ├── role-management.html
│   ├── facility-management.html
│   ├── model-monitoring.html
│   ├── audit-logs.html
│   └── system-settings.html
├── profile/
│   ├── profile.html
│   └── change-password.html
└── errors/
    ├── 403.html
    ├── 404.html
    └── 500.html
```

**Role-based access:** Super Admin, Plant Manager, Reliability Engineer, Maintenance Technician, Facility Manager, Senior Management, and ML Administrator. Limit each role to authorized records and workflows.

### 4.3 Frontend CSS Structure

Separate design foundations, layouts, reusable component styles, and page-specific styling.

```text
frontend/assets/css/
├── base/
│   ├── reset.css
│   ├── variables.css
│   ├── typography.css
│   └── global.css
├── layout/
│   ├── layout.css
│   ├── navbar.css
│   ├── sidebar.css
│   ├── footer.css
│   └── grid.css
├── components/
│   ├── buttons.css
│   ├── cards.css
│   ├── forms.css
│   ├── tables.css
│   ├── modal.css
│   ├── badges.css
│   ├── alerts.css
│   ├── charts.css
│   ├── pagination.css
│   └── loader.css
├── pages/
│   ├── authentication.css
│   ├── dashboard.css
│   ├── assets.css
│   ├── risk-assessment.css
│   ├── alerts.css
│   ├── maintenance.css
│   ├── analytics.css
│   ├── reports.css
│   ├── administration.css
│   └── notifications.css
└── responsive.css
```

### 4.4 Frontend JavaScript: Configuration and Services

Centralize HTTP communication in the API client; domain services call the corresponding backend endpoints.

```text
frontend/assets/js/
├── config/
│   ├── config.js
│   ├── endpoints.js
│   └── constants.js
├── core/
│   ├── app.js
│   ├── api-client.js
│   ├── auth.js
│   ├── session.js
│   ├── permissions.js
│   ├── route-guard.js
│   └── error-handler.js
└── services/
    ├── auth-service.js
    ├── user-service.js
    ├── role-service.js
    ├── facility-service.js
    ├── asset-service.js
    ├── telemetry-service.js
    ├── prediction-service.js
    ├── risk-service.js
    ├── alert-service.js
    ├── work-order-service.js
    ├── maintenance-service.js
    ├── downtime-service.js
    ├── notification-service.js
    ├── dashboard-service.js
    ├── analytics-service.js
    ├── report-service.js
    ├── model-monitoring-service.js
    └── audit-service.js
```

### 4.5 Frontend JavaScript: Operational Page Modules

```text
frontend/assets/js/modules/
├── auth/
│   ├── login.js
│   ├── forgot-password.js
│   └── reset-password.js
├── dashboard/
│   ├── admin-dashboard.js
│   ├── plant-manager-dashboard.js
│   ├── reliability-engineer-dashboard.js
│   └── technician-dashboard.js
├── assets/
│   ├── asset-list.js
│   ├── asset-form.js
│   ├── asset-details.js
│   └── telemetry-history.js
├── risk/
│   ├── risk-dashboard.js
│   ├── failure-prediction.js
│   ├── prediction-details.js
│   ├── risk-explanation.js
│   └── prediction-history.js
├── alerts/
│   ├── alert-list.js
│   └── alert-details.js
└── maintenance/
    ├── work-order-list.js
    ├── work-order-form.js
    ├── pm-schedule.js
    └── downtime-logs.js
```

### 4.6 Frontend JavaScript: Administration and Analytics

```text
frontend/assets/js/modules/
├── analytics/
│   ├── failure-analytics.js
│   ├── sensor-trends.js
│   ├── facility-analytics.js
│   ├── risk-analytics.js
│   └── reliability-kpis.js
├── reports/
│   ├── report-generator.js
│   └── report-export.js
├── administration/
│   ├── user-management.js
│   ├── role-management.js
│   ├── facility-management.js
│   ├── model-monitoring.js
│   ├── audit-logs.js
│   └── system-settings.js
├── notifications/
│   └── notifications.js
└── profile/
    ├── profile.js
    └── change-password.js
```

### 4.7 Frontend JavaScript: Reusable Components and Charts

```text
frontend/assets/js/
├── components/
│   ├── component-loader.js
│   ├── navbar.js
│   ├── sidebar.js
│   ├── modal.js
│   ├── data-table.js
│   ├── pagination.js
│   ├── toast.js
│   ├── loader.js
│   └── risk-badge.js
├── charts/
│   ├── chart-config.js
│   ├── failure-trend-chart.js
│   ├── risk-distribution-chart.js
│   ├── sensor-trend-chart.js
│   ├── facility-chart.js
│   ├── downtime-chart.js
│   └── model-performance-chart.js
└── utils/
    ├── validators.js
    ├── date-utils.js
    ├── formatters.js
    ├── storage.js
    ├── dom-utils.js
    ├── filter-utils.js
    ├── export-utils.js
    └── security-utils.js
```

Display pending, failed, and successful predictions explicitly. Never fabricate a failure probability when inference is unavailable.

---

## 5. Database and Deployment Structure

```text
database/
├── schema.sql
├── seed_data.sql
├── indexes.sql
├── README.md
├── views/
│   ├── asset_health_view.sql
│   ├── risk_summary_view.sql
│   ├── facility_analytics_view.sql
│   └── downtime_summary_view.sql
└── queries/
    ├── telemetry_queries.sql
    ├── failure_risk_queries.sql
    ├── work_order_queries.sql
    └── reporting_queries.sql

deployment/
├── nginx/
│   ├── nginx.conf
│   └── default.conf
├── docker/
│   ├── docker-compose.dev.yml
│   └── docker-compose.prod.yml
├── scripts/
│   ├── deploy.sh
│   ├── startup.sh
│   ├── shutdown.sh
│   ├── backup_database.sh
│   ├── restore_database.sh
│   ├── deploy_model.sh
│   └── health_check.sh
└── README.md
```

Alembic migrations are the authoritative database schema history. SQL schema files serve as generated references. Deployment separates the frontend, FastAPI backend, scheduler worker, and PostgreSQL, with Nginx serving or proxying requests.

---

## 6. Integration and Implementation

* **Offline ML:** `IoT_Operations.csv` → notebooks → model comparison (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`) → selected pipeline → `machine_learning/artifacts/production/`. Deploy these versioned artifacts to `backend/artifacts/ml/`.
* **Online request:** asset telemetry form → frontend service and API client → backend API and schema → prediction service → `core/ml/` → selected `HistGradientBoostingClassifier` → prediction repository → frontend risk details.

The selected model loads once at application startup. Validate feature types and prediction-time availability against `feature_schema.json`, preserve model version and prediction history, and route high-risk alerts for human review. A critical hardware sensor alarm must never be suppressed by a low model score.