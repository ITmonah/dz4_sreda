from pathlib import Path
OUT = Path(__file__).resolve().parents[1]
RESULTS = OUT / 'citibike'
FEATURES = ['duration_minutes', 'start_hour', 'weekend']
TARGET = 'subscriber'
NAME = 'citibike_subscription'
EXPERIMENT = 'citibike_automl'
DRIFT_P = 0.01
MIN_F1 = 0.7
MIN_AUC = 0.7

def split_current():
    import pandas as pd
    from sklearn.model_selection import train_test_split

    # Одинаковые разбиения в задачах Airflow. Каждая поездка попадает только в одну часть.
    data = pd.read_csv(RESULTS / "current.csv", usecols=FEATURES + [TARGET])
    train, rest = train_test_split(data, test_size=0.4, stratify=data[TARGET], random_state=42)
    other, holdout = train_test_split(rest, test_size=0.5, stratify=rest[TARGET], random_state=42)
    check, valid = train_test_split(other, test_size=0.5, stratify=other[TARGET], random_state=42)
    return check, train, valid, holdout


def monitor():
    import json
    import mlflow
    import pandas as pd
    from scipy.stats import ks_2samp
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split

    RESULTS.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(OUT.parent / "citibike_jc.csv")
    started = pd.to_datetime(data["starttime"], format="mixed")
    data["duration_minutes"] = data["tripduration"] / 60
    data["start_hour"] = started.dt.hour
    data["weekend"] = started.dt.dayofweek.ge(5).astype(int)
    data[TARGET] = data["usertype"].eq("Subscriber").astype(int)

    client = registry()
    production = version_at_stage(client, "Production")
    if production is None:
        history = data.loc[started.dt.year.eq(2019)]
        train, control = train_test_split(history, test_size=0.25, stratify=history[TARGET], random_state=42)
        model = GradientBoostingClassifier(random_state=42).fit(train[FEATURES], train[TARGET])
        with mlflow.start_run(run_name="baseline_2019") as run:
            mlflow.log_params({"algorithm": type(model).__name__, **model.get_params()})
            mlflow.log_metric("f1_control_2019", f1_score(control[TARGET], model.predict(control[FEATURES])))
            mlflow.log_text(train[["duration_minutes"]].to_csv(index=False), "train_duration.csv")
            mlflow.sklearn.log_model(model, "model", pip_requirements=[])
        version = mlflow.register_model(f"runs:/{run.info.run_id}/model", NAME)
        production = client.transition_model_version_stage(NAME, version.version, "Production")

    current_path = RESULTS / "current.csv"
    if not current_path.exists():
        data.loc[started.dt.year.eq(2020), FEATURES + [TARGET]].to_csv(current_path, index=False)
    check, _, _, _ = split_current()
    reference_path = mlflow.artifacts.download_artifacts(
        run_id=production.run_id, artifact_path="train_duration.csv",
    )
    reference = pd.read_csv(reference_path)["duration_minutes"]
    ks = ks_2samp(reference, check["duration_minutes"], method="asymp")
    drift = bool(ks.pvalue < DRIFT_P)
    result = {"a_version": str(production.version), "ks": float(ks.statistic),
              "p": float(ks.pvalue), "drift": drift, "n_check": len(check)}
    (RESULTS / "drift.json").write_text(json.dumps(result), encoding="utf-8")
    return drift


def registry():
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(OUT / 'mlflow.db').as_posix()}")
    mlflow.set_registry_uri(mlflow.get_tracking_uri())
    client = mlflow.MlflowClient()
    if client.get_experiment_by_name(EXPERIMENT) is None:
        client.create_experiment(EXPERIMENT, artifact_location=(RESULTS / "artifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return client


def version_at_stage(client, stage):
    versions = client.search_model_versions(f"name = '{NAME}'")
    return max((version for version in versions if version.current_stage == stage),
               key=lambda version: int(version.version), default=None)


def automl():
    import mlflow
    from pycaret.classification import ClassificationExperiment
    from sklearn.metrics import f1_score, roc_auc_score

    registry()
    _, train, valid, holdout = split_current()
    exp = ClassificationExperiment()
    exp.setup(train, target=TARGET, test_data=valid, fold=3, session_id=42, n_jobs=1,
              log_experiment=True, experiment_name=EXPERIMENT,
              html=False, verbose=False, system_log=False)

    best = exp.compare_models(include=["lr", "rf", "gbc"], sort="F1", errors="raise", verbose=False)
    exp.pull().to_csv(RESULTS / "cv_results.csv", index=False)

    model, _ = exp.save_model(best, str(RESULTS / "candidate"), verbose=False)
    scores = {
        "validation_f1": float(f1_score(valid[TARGET], model.predict(valid[FEATURES]))),
        "validation_roc_auc": float(roc_auc_score(valid[TARGET], model.predict_proba(valid[FEATURES])[:, 1])),
    }
    with mlflow.start_run(run_name="candidate_validation", nested=True) as run:
        mlflow.log_params({"algorithm": type(best).__name__, **best.get_params()})
        mlflow.log_metrics(scores)
        mlflow.log_artifact(str(RESULTS / "cv_results.csv"))
        mlflow.log_text(holdout.to_csv(index=False), "ab_holdout.csv")
        mlflow.log_text(train[["duration_minutes"]].to_csv(index=False), "train_duration.csv")
        mlflow.sklearn.log_model(model, "model", pip_requirements=[])
    return {"run_id": run.info.run_id, **scores}


def register(scores):
    import json
    import mlflow

    client = registry()
    version = mlflow.register_model(f"runs:/{scores['run_id']}/model", NAME)
    if scores["validation_f1"] >= MIN_F1 and scores["validation_roc_auc"] >= MIN_AUC:
        version = client.transition_model_version_stage(NAME, version.version, "Staging",
                                                        archive_existing_versions=True)
    result = {"version": str(version.version), "stage": version.current_stage, **scores}
    (RESULTS / "candidate.json").write_text(json.dumps(result), encoding="utf-8")
    return result


def make_dag():
    import pendulum
    from airflow.decorators import dag, task

    @dag(dag_id="citibike_mlops", schedule="@daily", start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
         catchup=False, max_active_runs=1)
    def workflow():
        scores = task(automl)()
        task.short_circuit(monitor)() >> scores
        task(register)(scores)

    return workflow()


if __name__ == "__main__":
    if monitor():
        print(register(automl()))
else:
    dag = make_dag()