"""Deploy the project to AWS: S3 data lake + Athena SQL + Lambda model endpoint.

    python aws/deploy.py            # needs `aws configure` done and boto3 installed

1. S3: uploads the raw dataset to s3://spotify-popularity-<account>/data/tracks/.
2. Athena: creates a `spotify.tracks` table over that file and runs the SQL in aws/queries.sql,
   saving the results to aws/athena_results.md.
3. Lambda: packages aws/lambda (pure Python, no dependencies) and deploys it behind a public
   function URL.
4. Checks the live endpoint on 25 held-out test songs against the local model (aws/deploy_check.json).
Safe to re-run: existing resources are reused and the function code is updated.
"""
import io
import json
import os
import re
import time
import urllib.request
import zipfile

import boto3
from botocore.exceptions import ClientError

REGION = "us-east-1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FUNC = "spotify-popularity-predictor"
ROLE = "spotify-popularity-lambda-role"

session = boto3.Session(region_name=REGION)
account = session.client("sts").get_caller_identity()["Account"]
BUCKET = f"spotify-popularity-{account}"
s3, athena = session.client("s3"), session.client("athena")
iam, lam = session.client("iam"), session.client("lambda")


def step(msg):
    print(f"\n== {msg}")


# ---------------------------------------------------------------- 1. S3
def setup_s3():
    step(f"S3 bucket {BUCKET}")
    try:
        s3.head_bucket(Bucket=BUCKET)
    except ClientError:
        s3.create_bucket(Bucket=BUCKET)
        s3.put_public_access_block(Bucket=BUCKET, PublicAccessBlockConfiguration={
            "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    s3.upload_file(os.path.join(ROOT, "data", "spotify_tracks.csv"), BUCKET, "data/tracks/spotify_tracks.csv")
    print("uploaded data/tracks/spotify_tracks.csv")


# ---------------------------------------------------------------- 2. Athena
def run_sql(sql):
    qid = athena.start_query_execution(
        QueryString=sql, ResultConfiguration={"OutputLocation": f"s3://{BUCKET}/athena-results/"})["QueryExecutionId"]
    while True:
        st = athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"]
        if st["State"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
            break
        time.sleep(1)
    if st["State"] != "SUCCEEDED":
        raise RuntimeError(f"{st['State']}: {st.get('StateChangeReason')}\n{sql}")
    rows = athena.get_query_results(QueryExecutionId=qid)["ResultSet"]["Rows"]
    return [[c.get("VarCharValue", "") for c in r["Data"]] for r in rows]


TABLE = f"""
CREATE EXTERNAL TABLE IF NOT EXISTS spotify.tracks (
  row_id string, track_id string, artists string, album_name string, track_name string, popularity string,
  duration_ms string, explicit string, danceability string, energy string, key string, loudness string,
  mode string, speechiness string, acousticness string, instrumentalness string, liveness string,
  valence string, tempo string, time_signature string, track_genre string)
ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'
WITH SERDEPROPERTIES ('separatorChar' = ',', 'quoteChar' = '"')
LOCATION 's3://{BUCKET}/data/tracks/'
TBLPROPERTIES ('skip.header.line.count' = '1')
"""


def setup_athena():
    step("Athena")
    run_sql("CREATE DATABASE IF NOT EXISTS spotify")
    run_sql(TABLE)
    queries = [q.strip() for q in re.split(r";\s*(?:\n|$)", open(os.path.join(HERE, "queries.sql")).read()) if q.strip()]
    md = ["# Athena SQL results", "", f"Run against `spotify.tracks` (raw CSV in S3) on {time.strftime('%Y-%m-%d')}.", ""]
    for q in queries:
        title = q.splitlines()[0].lstrip("- ").strip()
        sql = "\n".join(l for l in q.splitlines() if not l.startswith("--"))
        rows = run_sql(sql)
        print(f"{title}: {len(rows) - 1} rows")
        md += [f"## {title}", "", "```sql", sql.strip(), "```", "",
               "| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
        md += ["| " + " | ".join(r) + " |" for r in rows[1:]] + [""]
    open(os.path.join(HERE, "athena_results.md"), "w", encoding="utf-8").write("\n".join(md))


# ---------------------------------------------------------------- 3. Lambda
def role_arn():
    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"},
                                                     "Action": "sts:AssumeRole"}]}
    try:
        return iam.get_role(RoleName=ROLE)["Role"]["Arn"]
    except ClientError:
        arn = iam.create_role(RoleName=ROLE, AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]
        iam.attach_role_policy(RoleName=ROLE,
                               PolicyArn="arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole")
        time.sleep(12)          # new roles take a few seconds before Lambda can use them
        return arn


def package():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("handler.py", "scorer.py", "model.json"):
            z.write(os.path.join(HERE, "lambda", name), name)
    return buf.getvalue()


def setup_lambda():
    step("Lambda")
    code = package()
    try:
        lam.get_function(FunctionName=FUNC)
        lam.update_function_code(FunctionName=FUNC, ZipFile=code)
        print("updated function code")
    except ClientError:
        arn = role_arn()
        for attempt in range(5):
            try:
                lam.create_function(FunctionName=FUNC, Runtime="python3.12", Role=arn, Handler="handler.lambda_handler",
                                    Code={"ZipFile": code}, MemorySize=256, Timeout=10,
                                    Description="Spotify song popularity model (gradient boosting, test AUC 0.850)")
                break
            except ClientError as e:
                if "role" in str(e).lower() and attempt < 4:
                    time.sleep(8)
                else:
                    raise
        print("created function")
    lam.get_waiter("function_updated_v2").wait(FunctionName=FUNC)
    try:
        url = lam.get_function_url_config(FunctionName=FUNC)["FunctionUrl"]
    except ClientError:
        url = lam.create_function_url_config(FunctionName=FUNC, AuthType="NONE")["FunctionUrl"]
        lam.add_permission(FunctionName=FUNC, StatementId="public-url", Action="lambda:InvokeFunctionUrl",
                           Principal="*", FunctionUrlAuthType="NONE")
        lam.add_permission(FunctionName=FUNC, StatementId="public-url-invoke", Action="lambda:InvokeFunction",
                           Principal="*", InvokedViaFunctionUrl=True)
        time.sleep(5)
    print("endpoint:", url)
    return url


# ---------------------------------------------------------------- 4. live check
def check(url):
    step("Checking the live endpoint against the local model")
    cases = json.load(open(os.path.join(HERE, "export_check.json"), encoding="utf-8"))["lambda_cases"]
    out, worst = [], 0.0
    for c in cases:
        req = urllib.request.Request(url, data=json.dumps(c["song"]).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=20) as r:
                    got = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                if e.code == 403 and attempt < 5:      # URL permissions can take a few seconds to apply
                    time.sleep(5)
                else:
                    raise
        diff = abs(got["popular_probability"] - c["expected_prob"])
        worst = max(worst, diff)
        out.append({"track": c["track"], "expected": round(c["expected_prob"], 4), "lambda": got["popular_probability"]})
    res = {"endpoint": url, "cases": len(out), "max_abs_diff": round(worst, 6), "all_match": worst <= 5e-5, "results": out}
    json.dump(res, open(os.path.join(HERE, "deploy_check.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{len(out)} songs, max difference {worst:.6f}, all match: {res['all_match']}")


if __name__ == "__main__":
    setup_s3()
    setup_athena()
    check(setup_lambda())
