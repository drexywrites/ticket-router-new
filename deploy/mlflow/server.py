import os
import json
import tempfile

from pathlib import Path
from urllib.parse import urlencode

# Render server configuration
host = os.getenv("RENDER_EXTERNAL_HOSTNAME")
port = int(os.getenv("PORT", "10000"))

# Create temporary MLflow database
state = tempfile.TemporaryDirectory()
db = Path(state.name) / "review.db"

uri = "sqlite:///" + db.as_posix()
art = (db.parent / "empty").as_uri()

os.environ.update(
    MLFLOW_TRACKING_URI=uri,
    _MLFLOW_SERVER_FILE_STORE=uri,
    _MLFLOW_SERVER_ARTIFACT_ROOT=art,
    MLFLOW_DISABLE_TELEMETRY="true",
    MLFLOW_SERVER_ALLOWED_HOSTS=(
        host or f"127.0.0.1:{port},localhost:{port}"
    ),
    MLFLOW_SERVER_CORS_ALLOWED_ORIGINS=(
        f"https://{host}" if host
        else f"http://127.0.0.1:{port}"
    )
)

from flask import request, redirect, abort
from graphql import parse, GraphQLError
from mlflow.server import app
from mlflow.tracking import MlflowClient
from mlflow.entities import Param, Metric
from waitress import serve


# Create experiment
client = MlflowClient(tracking_uri=uri)

eid = client.create_experiment(
    "ticket-router-fde",
    artifact_location=art
)

compare_ids = []

# Import exported experiment results
data = Path(__file__).with_name("runs.json")

for row in json.loads(data.read_text(encoding="utf-8")):

    run = client.create_run(
        eid,
        run_name=row["name"],
        start_time=row["start"]
    )

    rid = run.info.run_id

    client.log_batch(
        rid,
        params=[
            Param(k, str(v))
            for k, v in row["params"].items()
        ],
        metrics=[
            Metric(k, float(v), row["end"], 0)
            for k, v in row["metrics"].items()
        ]
    )

    client.set_terminated(
        rid,
        status="FINISHED",
        end_time=row["end"]
    )

    if "template_macro_f1" in row["metrics"]:
        compare_ids.append(rid)


# Direct model comparison page
@app.get("/compare")
def compare_models():

    query = urlencode({
        "runs": json.dumps(
            compare_ids, separators=(",", ":")
        ),
        "experiments": json.dumps([eid]),
        "workflowType": "machine_learning"
    })

    return redirect(
        "/?view=compare#/compare-runs?" + query
    )


# Dashboard navigation
page = (
    Path(app.static_folder) / "index.html"
).read_text(encoding="utf-8")

bar = """<style>
[data-assistant-ui=true]{
    display:none!important
}
#root{
    height:calc(100vh - 40px)!important
}
#tr{
    background:#111e39;
    color:white;
    padding:0 14px;
    font:14px/40px system-ui
}
#tr a{
    color:#addaff;
    margin-left:14px
}
</style>
<nav id="tr">
TicketRouter · Read only
<a href="/">All runs</a>
<a href="/compare">Compare four</a>
</nav>"""

app.view_functions["serve"] = lambda: page.replace(
    "<body>", "<body>" + bar, 1
)


# Restrict access to read-only operations
prefix = "/ajax-api/2.0/mlflow/"

reads = {
    "/",
    "/compare",
    "/health",
    "/version",
    "/static-files/<path:path>",
    "/ajax-api/3.0/mlflow/server-info"
}

reads.update(prefix + p for p in [
    "runs/get",
    "experiments/get",
    "experiments/get-by-name",
    "artifacts/list",
    "metrics/get-history",
    "metrics/get-history-bulk",
    "metrics/get-history-bulk-interval"
])

searches = {
    prefix + p for p in [
        "runs/search",
        "experiments/search",
        "experiments/search-datasets",
        "logged-models/search"
    ]
}


@app.before_request
def read_only():

    path = request.url_rule.rule if request.url_rule else None

    if request.method in ("GET", "HEAD"):

        if path == "/" and "view" not in request.args:
            return redirect(
                f"/?view=runs#/experiments/{eid}/runs?workflowType=machine_learning"
            )

        if path == prefix + "gateway-proxy":
            return {
                "endpoints": [],
                "routes": [],
                "providers": []
            }

        if path in reads:
            return None

    if request.method == "POST" and path in searches:
        return None

    if (
        request.method == "POST"
        and path == "/graphql"
        and not request.args
    ):

        body = request.get_json(silent=True)

        if not isinstance(body, dict) or not isinstance(
            body.get("query"), str
        ):
            abort(400)

        try:
            nodes = parse(
                body["query"],
                max_tokens=3000
            ).definitions
        except (GraphQLError, RecursionError):
            abort(400)

        if all(
            n.kind == "fragment_definition"
            or (
                n.kind == "operation_definition"
                and n.operation.value == "query"
            )
            for n in nodes
        ):
            return None

    abort(403)


# Start server
if __name__ == "__main__":

    serve(
        app,
        host="0.0.0.0" if host else "127.0.0.1",
        port=port,
        threads=3,
        max_request_body_size=262144
    )
