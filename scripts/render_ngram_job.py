#!/usr/bin/env python3
"""Print the Job YAML for n-gram cells (scripts/ngram_cell.py). Creates nothing.

Two shapes, both CPU-only, limit = request, nodes to avoid read from configs/bad_nodes.txt at render time:

  --lang en|es          one pod: the baseline corpus of that language, nine checkpoints, tokenized from the text
                        and compared with the trainer's chunk cache (the jobs run on 2026-12-08).
  --wave NAME           one Indexed Job over the corpora of a wave in scripts/ngram_benchmarks.py:
                        pdrop2-base (55 Study 2 removal corpora, end state only) or study1 (the four Study 1
                        interventions, nine checkpoints). One pod per corpus; chunks come from the trainer's cache.

Each pod checks out --git_ref from GitHub, so that commit has to be pushed before the Job is created. Benchmarks
and the stimulus rendering are chosen in the pod from the condition (scripts/ngram_benchmarks.py).

    python3 scripts/render_ngram_job.py --wave pdrop2-base --git_ref "$(git rev-parse HEAD)" > job.yaml
    kubectl apply --dry-run=server -f job.yaml

Sizing, from the two baseline pods (2026-12-08, lemn-lab): peak resident memory 7.7 GiB (English) and 8.2 GiB
(Spanish) at the whole-corpus 5-gram; about one busy core in the model phases (0.86-0.98 mean, 1.0 max), 1.6-1.8
while tokenizing with two threads. The 16Gi those pods asked for read as 10% used while they tokenized.
  - wave pods: 1 CPU / 10Gi. They skip tokenizing (chunks from the trainer's cache), so they run on one core,
    and 10Gi leaves 1.8 GiB over the largest peak seen. Expected use: about 0.9 core; memory under 2 GiB for the
    first two minutes (start-up, loading), then 2-7.7 GiB, about a third of the request over the pod's life.
  - baseline pods (--lang): 2 CPU / 10Gi.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bad_nodes import load as load_bad_nodes  # noqa: E402 — configs/bad_nodes.txt
from ngram_benchmarks import WAVES, benchmarks_for  # noqa: E402

REPO_URL = "https://github.com/tgmorton/multi-model-foundry-subject-rearing.git"
IMAGE = "gitlab-registry.nrp-nautilus.io/thmorton/multi-model-foundry-subject-rearing:latest"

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


def render(lang: str, git_ref: str, condition: str = "baseline", memory: str = "10Gi", cpu: str = "2",
           allow_raw_baseline: bool = False, overwrite_published: bool = False, version: str = "v1") -> str:
    extra = ""
    if allow_raw_baseline:
        extra += " --allow_raw_baseline"
    if overwrite_published:
        extra += " --overwrite_published"
    bench = "\n".join(f"            --benchmark {key}={root} \\" for key, root in benchmarks_for(lang, condition))
    bad = "\n".join(f"                - {h}" for h in load_bad_nodes())
    return TEMPLATE.format(name=f"thomas-ngram-{lang}-{condition.replace('_', '-')}-{version}", lang=lang, condition=condition,
                           git_ref=git_ref, repo_url=REPO_URL, image=IMAGE, memory=memory, cpu=cpu, extra=extra,
                           benchmarks=bench, bad_nodes=bad)


WAVE_TEMPLATE = """\
apiVersion: batch/v1
kind: Job
metadata:
  name: {name}
  labels:
    owner: thomas
    study: subject-drop
    lang: {lang}
    stage: ngram
    wave: {wave}
spec:
  completionMode: Indexed
  completions: {completions}
  parallelism: {parallelism}
  backoffLimit: {backoff}
  activeDeadlineSeconds: 21600
  ttlSecondsAfterFinished: 604800
  template:
    metadata:
      labels:
        owner: thomas
        study: subject-drop
        lang: {lang}
        stage: ngram
        wave: {wave}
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
          CONDITION=$(python3 -c "import json, os; print(json.loads(os.environ['CONDITIONS_JSON'])[int(os.environ['JOB_COMPLETION_INDEX'])])")
          echo "n-gram cells: lang={lang} condition=$CONDITION idx=$JOB_COMPLETION_INDEX ref=$GIT_REF node=$NODE_NAME"
          # Chunks come from the trainer's cache for this corpus (the text is tokenized only if there is none).
          # Cells whose tables are all on S3 already are left alone unless --overwrite_published is given.
          python3 scripts/ngram_cell.py \\
            --lang {lang} --condition "$CONDITION" --data_root /mnt/data \\
            --orders 1 2 3 4 5 --seed 0 --threads 1 --source cache_or_text{extra} \\
            --output_root /work/out --publish
        env:
        - {{name: PYTHONPATH, value: "/opt/repo"}}
        - {{name: PYTHONUNBUFFERED, value: "1"}}
        - {{name: PYTHONHASHSEED, value: "0"}}
        - {{name: OMP_NUM_THREADS, value: "1"}}
        - {{name: HF_HOME, value: "/work/hf"}}
        - {{name: GIT_REF, value: "{git_ref}"}}
        - {{name: CONDITIONS_JSON, value: '{conditions_json}'}}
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
          requests: {{memory: {memory}, cpu: "{cpu}", ephemeral-storage: 2Gi}}
          limits:   {{memory: {memory}, cpu: "{cpu}", ephemeral-storage: 2Gi}}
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


def render_wave(wave: str, git_ref: str, parallelism: int = 4, memory: str = "10Gi", cpu: str = "1",
                overwrite_published: bool = False, version: str = "v1", lang: str = "en") -> str:
    conditions, end_state_only = WAVES[wave]
    for c in conditions:
        benchmarks_for(lang, c)                      # fails here, not in a pod, if a condition has no benchmarks
    extra = (" --end_state_only" if end_state_only else "") + (" --overwrite_published" if overwrite_published else "")
    bad = "\n".join(f"                - {h}" for h in load_bad_nodes())
    return WAVE_TEMPLATE.format(
        name=f"thomas-ngram-{lang}-{wave}-{version}", lang=lang, wave=wave, completions=len(conditions),
        parallelism=min(parallelism, len(conditions)), backoff=max(4, len(conditions) // 5), git_ref=git_ref,
        repo_url=REPO_URL, image=IMAGE, memory=memory, cpu=cpu, extra=extra, bad_nodes=bad,
        conditions_json=json.dumps(conditions, separators=(",", ":")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--lang", choices=["en", "es"], help="the single-pod baseline job of a language")
    what.add_argument("--wave", choices=sorted(WAVES), help="an Indexed Job over the corpora of a wave (English)")
    ap.add_argument("--git_ref", required=True, help="commit the pod checks out (must be on GitHub)")
    ap.add_argument("--condition", default="baseline", help="--lang only")
    ap.add_argument("--parallelism", type=int, default=4, help="--wave only: pods at a time")
    ap.add_argument("--memory", default="10Gi")
    ap.add_argument("--cpu", help="default 2 for --lang (two tokenizer threads), 1 for --wave")
    ap.add_argument("--version", default="v1", help="suffix of the Job name")
    ap.add_argument("--allow_raw_baseline", action="store_true",
                    help="--lang only: fall back to raw train_90M when manipulations/<lang>/baseline is not composed")
    ap.add_argument("--overwrite_published", action="store_true", help="replace tables already on S3 under the same keys")
    a = ap.parse_args()
    if a.wave:
        sys.stdout.write(render_wave(a.wave, a.git_ref, a.parallelism, a.memory, a.cpu or "1", a.overwrite_published,
                                     a.version))
    else:
        sys.stdout.write(render(a.lang, a.git_ref, a.condition, a.memory, a.cpu or "2", a.allow_raw_baseline,
                                a.overwrite_published, a.version))


if __name__ == "__main__":
    main()
