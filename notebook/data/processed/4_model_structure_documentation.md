Forecasting Unscheduled Equipment Failure in Smart Industrial Plants
Complete modular structure
Industrial_Equipment_Failure_Prediction/
├── data/
│   ├── raw/
│   │   ├── equipment_details.csv
│   │   ├── sensor_readings.csv
│   │   ├── failure_history.csv
│   │   └── maintenance_history.csv
│   ├── processed/
│   │   ├── cleaned_sensor_data.csv
│   │   ├── engineered_features.csv
│   │   └── final_dataset.csv
│   └── sample/
│       ├── sample_sensor_data.csv
│       └── sample_prediction_data.json
├── ml/
│   ├── __init__.py
│   ├── notebooks/
│   │   └── Equipment_Failure_EDA_ML.ipynb
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── data_loader.py
│   │   ├── data_cleaning.py
│   │   ├── missing_value_handler.py
│   │   ├── outlier_handler.py
│   │   └── data_validation.py
│   ├── feature_engineering/
│   │   ├── __init__.py
│   │   ├── vibration_features.py
│   │   ├── temperature_features.py
│   │   ├── pressure_features.py
│   │   ├── current_features.py
│   │   ├── rolling_window_features.py
│   │   ├── maintenance_features.py
│   │   ├── target_generation.py
│   │   └── feature_pipeline.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── chronological_split.py
│   │   ├── train_models.py
│   │   ├── hyperparameter_tuning.py
│   │   ├── model_evaluation.py
│   │   ├── model_comparison.py
│   │   ├── model_calibration.py
│   │   └── model_selection.py
│   ├── artifacts/
│   │   ├── best_model.joblib
│   │   ├── preprocessing_pipeline.joblib
│   │   ├── feature_columns.json
│   │   ├── model_metadata.json
│   │   └── risk_thresholds.json
│   └── reports/
│       ├── eda_report.html
│       ├── model_comparison.csv
│       ├── evaluation_metrics.json
│       ├── confusion_matrix.png
│       ├── precision_recall_curve.png
│       ├── roc_curve.png
│       └── feature_importance.png
├── backend/
│   ├── __init__.py
│   ├── main.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── security.py
│   │   ├── constants.py
│   │   ├── exceptions.py
│   │   └── logging_config.py
│   ├── database/
│   │   ├── __init__.py
│   │   ├── connection.py
│   │   ├── session.py
│   │   └── base.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── user.py
│   │   ├── plant.py
│   │   ├── equipment.py
│   │   ├── sensor_reading.py
│   │   ├── prediction.py
│   │   ├── failure_event.py
│   │   ├── maintenance.py
│   │   ├── alert.py
│   │   └── audit_log.py
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── auth_schema.py
│   │   ├── user_schema.py
│   │   ├── plant_schema.py
│   │   ├── equipment_schema.py
│   │   ├── sensor_schema.py
│   │   ├── prediction_schema.py
│   │   ├── failure_schema.py
│   │   ├── maintenance_schema.py
│   │   ├── alert_schema.py
│   │   └── dashboard_schema.py
│   ├── repositories/
│   │   ├── __init__.py
│   │   ├── user_repository.py
│   │   ├── plant_repository.py
│   │   ├── equipment_repository.py
│   │   ├── sensor_repository.py
│   │   ├── prediction_repository.py
│   │   ├── failure_repository.py
│   │   ├── maintenance_repository.py
│   │   └── alert_repository.py
│   ├── services/
│   │   ├── __init__.py
│   │   ├── auth_service.py
│   │   ├── user_service.py
│   │   ├── plant_service.py
│   │   ├── equipment_service.py
│   │   ├── sensor_service.py
│   │   ├── prediction_service.py
│   │   ├── risk_assessment_service.py
│   │   ├── failure_service.py
│   │   ├── maintenance_service.py
│   │   ├── alert_service.py
│   │   ├── notification_service.py
│   │   ├── dashboard_service.py
│   │   └── report_service.py
│   ├── ml_integration/
│   │   ├── __init__.py
│   │   ├── model_loader.py
│   │   ├── feature_extractor.py
│   │   ├── input_validator.py
│   │   ├── preprocessing.py
│   │   ├── predictor.py
│   │   ├── batch_predictor.py
│   │   ├── probability_calculator.py
│   │   ├── risk_classifier.py
│   │   ├── model_explainer.py
│   │   └── model_monitor.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── dependencies.py
│   │   └── v1/
│   │       ├── __init__.py
│   │       ├── router.py
│   │       └── endpoints/
│   │           ├── __init__.py
│   │           ├── auth.py
│   │           ├── users.py
│   │           ├── plants.py
│   │           ├── equipment.py
│   │           ├── sensors.py
│   │           ├── predictions.py
│   │           ├── failures.py
│   │           ├── maintenance.py
│   │           ├── alerts.py
│   │           ├── dashboard.py
│   │           ├── reports.py
│   │           └── health.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── csv_ingestion.py
│   │   ├── sensor_ingestion.py
│   │   ├── mqtt_consumer.py
│   │   └── sensor_simulator.py
│   ├── scheduler/
│   │   ├── __init__.py
│   │   ├── scheduler_config.py
│   │   ├── prediction_job.py
│   │   ├── alert_monitoring_job.py
│   │   └── model_monitoring_job.py
│   ├── middleware/
│   │   ├── __init__.py
│   │   ├── error_handler.py
│   │   └── request_logger.py
│   └── utils/
│       ├── __init__.py
│       ├── date_utils.py
│       ├── file_handler.py
│       ├── response_handler.py
│       └── report_generator.py
├── frontend/
│   ├── index.html
│   ├── login.html
│   ├── dashboard.html
│   ├── pages/
│   │   ├── plants.html
│   │   ├── equipment.html
│   │   ├── equipment_details.html
│   │   ├── sensor_monitoring.html
│   │   ├── failure_prediction.html
│   │   ├── batch_prediction.html
│   │   ├── risk_assessment.html
│   │   ├── prediction_history.html
│   │   ├── failure_history.html
│   │   ├── maintenance.html
│   │   ├── alerts.html
│   │   ├── reports.html
│   │   ├── users.html
│   │   └── settings.html
│   ├── components/
│   │   ├── navbar.html
│   │   ├── sidebar.html
│   │   ├── footer.html
│   │   └── alert_modal.html
│   ├── assets/
│   │   ├── css/
│   │   │   ├── main.css
│   │   │   ├── login.css
│   │   │   ├── dashboard.css
│   │   │   ├── equipment.css
│   │   │   ├── monitoring.css
│   │   │   ├── prediction.css
│   │   │   ├── maintenance.css
│   │   │   ├── alerts.css
│   │   │   └── responsive.css
│   │   ├── js/
│   │   │   ├── config.js
│   │   │   ├── api.js
│   │   │   ├── auth.js
│   │   │   ├── main.js
│   │   │   ├── components.js
│   │   │   ├── dashboard.js
│   │   │   ├── plants.js
│   │   │   ├── equipment.js
│   │   │   ├── equipment_details.js
│   │   │   ├── sensor_monitoring.js
│   │   │   ├── prediction.js
│   │   │   ├── batch_prediction.js
│   │   │   ├── risk_assessment.js
│   │   │   ├── prediction_history.js
│   │   │   ├── failure_history.js
│   │   │   ├── maintenance.js
│   │   │   ├── alerts.js
│   │   │   ├── charts.js
│   │   │   ├── reports.js
│   │   │   ├── users.js
│   │   │   └── utils.js
│   │   ├── images/
│   │   │   ├── logo.png
│   │   │   └── equipment/
│   │   └── vendor/
│   │       └── chart.umd.min.js
│   └── README.md
├── migrations/
│   ├── env.py
│   └── versions/
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_preprocessing.py
│   ├── test_feature_engineering.py
│   ├── test_target_generation.py
│   ├── test_model_prediction.py
│   ├── test_model_integration.py
│   ├── test_authentication.py
│   ├── test_equipment_api.py
│   ├── test_sensor_api.py
│   ├── test_prediction_api.py
│   ├── test_maintenance_api.py
│   └── test_alert_api.py
├── scripts/
│   ├── initialize_database.py
│   ├── seed_database.py
│   ├── simulate_sensor_data.py
│   ├── run_training.py
│   └── run_batch_prediction.py
├── logs/
│   ├── application.log
│   ├── prediction.log
│   ├── ingestion.log
│   └── error.log
├── docs/
│   ├── problem_statement.md
│   ├── system_architecture.md
│   ├── dataset_description.md
│   ├── database_design.md
│   ├── api_documentation.md
│   ├── model_documentation.md
│   └── user_manual.md
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
├── alembic.ini
├── Dockerfile
├── docker-compose.yml
└── README.md
