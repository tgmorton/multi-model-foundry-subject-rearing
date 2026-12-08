#!/usr/bin/env python3
"""Print the Job YAML for one language's n-gram baseline cells (scripts/ngram_cell.py). Creates nothing.

One CPU-only pod per language estimates the order-1..5 models on the baseline corpus at every checkpoint size,
scores the benchmarks below and publishes the tables to S3 where eval cells publish theirs. Nodes to avoid come
from configs/bad_nodes.txt at render time. The pod checks out --git_ref from GitHub, so that commit has to be
pushed before the Job is created.

    python3 scripts/render_ngram_job.py --lang en --git_ref "$(git rev-parse HEAD)" > job.yaml
    kubectl apply --dry-run=server -f job.yaml

Sizing (measured 2026-12-08 on the laptop, full corpora, one process): about one busy core for 4-5 minutes;
peak memory 9-10 GB as macOS counts it (physical footprint, which includes freed pages not yet handed back,
so Linux should sit lower). Request = limit = 2 CPU / 16Gi: observed CPU plus one core, memory 1.6 times the
measured peak, and expected average use of about half the CPU and a third of the memory, inside NRP's bands.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bad_nodes import load as load_bad_nodes  # noqa: E402 — configs/bad_nodes.txt

REPO_URL = "https://github.com/tgmorton/multi-model-foundry-subject-rearing.git"
IMAGE = "gitlab-registry.nrp-nautilus.io/thmorton/multi-model-foundry-subject-rearing:latest"

# benchmark key (the S3 prefix under eval_results/) -> stimulus root in the repo
BENCHMARKS = {
    "en": [
        ("null_subj_v2_condition_matched_v1", "evaluation/stimuli/null-subj-v2-matched-v1"),
        ("null_subj_test10m_robbi_v1", "evaluation/stimuli/null-subj-test10m-robbi-v1"),
        ("null_subj_test10m_robbi_nat_traj_v1", "evaluation/stimuli/null-subj-test10m-robbi-nat-v1"),
        ("null_subj_test10m_rater_base_s18500_v1", "evaluation/stimuli/null-subj-test10m-rater-base-s18500-v1"),
        ("null_subj_test10m_verbpos_v1", "evaluation/stimuli/null-subj-test10m-verbpos-v1"),
    ],
    # Spanish stimuli are the unaudited staging set: the key says so, and results under it are provisional.
    "es": [
        ("null_subj_v2_es_staging_provisional", "evaluation/stimuli/null-subj-v2/staging"),
    ],
}

TEMPLATE = """\
apiVersion: batch/v1
kind: Job
metadata:
  name: {name}
  labels:
    owner: thomas
    study: subject-drop
    lang: {lang}
    stage: ngram-baseline
spec:
  backoffLimit: 3
  activeDeadlineSeconds: 14400
  ttlSecondsAfterFinished: 604800
  template:
    metadata:
      labels:
        owner: thomas
        study: subject-drop
        lang: {lang}
        stage: ngram-baseline
    spec:
      priorityClassName: armada-default
      restartPolicy: Never
      imagePullSecrets:
      - name: gitlab-registry-cred-thomas
      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
            - matchExpressions:
              - key: kubernetes.io/arch
                operator: In
                values: [amd64]
              - key: kubernetes.io/hostname
                operator: NotIn
                values:
{bad_nodes}
      initContainers:
      - name: clone-repo
        image: alpine/git
        command: ["/bin/sh", "-c"]
        args:
        - |
          set -eu
          cd /opt/repo
          git init .
          git remote add origin {repo_url}
          git fetch --depth 1 origin "$GIT_REF"
          git checkout --detach FETCH_HEAD
        env:
        - {{name: GIT_REF, value: "{git_ref}"}}
        resources:
          requests: {{memory: 1Gi, cpu: "200m"}}
          limits:   {{memory: 1Gi, cpu: "200m"}}
        volumeMounts:
        - {{name: repo, mountPath: /opt/repo}}
      containers:
      - name: ngram
        image: {image}
        imagePullPolicy: Always
        command: ["/bin/bash", "-c"]
        args:
        - |
          set -euo pipefail
          cd /opt/repo
          echo "n-gram baselines: lang={lang} condition={condition} ref=$GIT_REF node=$NODE_NAME"
          # The unit tests take seconds and check the estimator in this image before anything is published.
          if python3 -c "import pytest" 2>/dev/null; then
            python3 -m pytest evaluation/tests/test_ngram_kn.py -q -p no:cacheprovider
          fi
          python3 scripts/ngram_cell.py \\
            --lang {lang} --condition {condition} --data_root /mnt/data \\
            --orders 1 2 3 4 5 --seed 0 --threads 2 --check_trainer_cache auto{extra} \\
{benchmarks}
            --output_root /work/out --publish
        env:
        - {{name: PYTHONPATH, value: "/opt/repo"}}
        - {{name: PYTHONUNBUFFERED, value: "1"}}
        - {{name: PYTHONHASHSEED, value: "0"}}
        - {{name: OMP_NUM_THREADS, value: "2"}}
        - {{name: HF_HOME, value: "/work/hf"}}
        - {{name: GIT_REF, value: "{git_ref}"}}
        - name: NODE_NAME
          valueFrom: {{fieldRef: {{fieldPath: spec.nodeName}}}}
        - name: AWS_ACCESS_KEY_ID
          valueFrom: {{secretKeyRef: {{name: s3-secret-thomas, key: AWS_ACCESS_KEY_ID}}}}
        - name: AWS_SECRET_ACCESS_KEY
          valueFrom: {{secretKeyRef: {{name: s3-secret-thomas, key: AWS_SECRET_ACCESS_KEY}}}}
        - {{name: AWS_ENDPOINT_URL,   value: "http://rook-ceph-rgw-nautiluss3.rook"}}
        - {{name: AWS_DEFAULT_REGION, value: "us-west-1"}}
        - {{name: REGISTRY_BUCKET,    value: "thomas-subject-drop-artifacts"}}
        resources:
          requests: {{memory: {memory}, cpu: "{cpu}", ephemeral-storage: 4Gi}}
          limits:   {{memory: {memory}, cpu: "{cpu}", ephemeral-storage: 4Gi}}
        volumeMounts:
        - {{name: repo, mountPath: /opt/repo}}
        - {{name: work, mountPath: /work}}
        - {{name: data, mountPath: /mnt/data, readOnly: true}}
      volumes:
      - {{name: repo, emptyDir: {{}}}}
      - {{name: work, emptyDir: {{}}}}
      - name: data
        persistentVolumeClaim:
          claimName: subject-drop-archive
          readOnly: true
"""


def render(lang: str, git_ref: str, condition: str = "baseline", memory: str = "16Gi", cpu: str = "2",
           allow_raw_baseline: bool = False, overwrite_published: bool = False, version: str = "v1") -> str:
    extra = ""
    if allow_raw_baseline:
        extra += " --allow_raw_baseline"
    if overwrite_published:
        extra += " --overwrite_published"
    bench = "\n".join(f"            --benchmark {key}={root} \\" for key, root in BENCHMARKS[lang])
    bad = "\n".join(f"                - {h}" for h in load_bad_nodes())
    return TEMPLATE.format(name=f"thomas-ngram-{lang}-{condition.replace('_', '-')}-{version}", lang=lang, condition=condition,
                           git_ref=git_ref, repo_url=REPO_URL, image=IMAGE, memory=memory, cpu=cpu, extra=extra,
                           benchmarks=bench, bad_nodes=bad)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", required=True, choices=sorted(BENCHMARKS))
    ap.add_argument("--git_ref", required=True, help="commit the pod checks out (must be on GitHub)")
    ap.add_argument("--condition", default="baseline")
    ap.add_argument("--memory", default="16Gi")
    ap.add_argument("--cpu", default="2")
    ap.add_argument("--version", default="v1", help="suffix of the Job name")
    ap.add_argument("--allow_raw_baseline", action="store_true",
                    help="let the pod fall back to raw train_90M when manipulations/<lang>/baseline is not composed")
    ap.add_argument("--overwrite_published", action="store_true", help="replace tables already on S3 under the same keys")
    a = ap.parse_args()
    sys.stdout.write(render(a.lang, a.git_ref, a.condition, a.memory, a.cpu, a.allow_raw_baseline,
                            a.overwrite_published, a.version))


if __name__ == "__main__":
    main()
