from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id="contact_risk_pipeline",
    start_date=datetime(2024,1,1),
    schedule="@daily",
    catchup=False
) as dag:

    spark_aggregate = BashOperator(
        task_id="spark_aggregate",
        bash_command="python spark/feature_job.py"
    )

    train_intent = BashOperator(
        task_id="train_intent",
        bash_command="python -m medtriage.scripts.train_intent_model"
    )

    train_risk = BashOperator(
        task_id="train_risk",
        bash_command="python -m medtriage.scripts.train_risk_model"
    )

    spark_aggregate >> [train_intent, train_risk]
