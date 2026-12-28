# Measure input reuse across Runs

Run the same small training job on fresh leases. The example adds a deterministic file to the [Guard workload](GUARD.md) to measure transfer time. It defaults to 64 MiB. To run the [larger test](https://dorbit-ai.github.io/dorbit-run-examples/#staging-512), use `--size-mib 512` on the preview and all three submissions. The 512 and 1,024 MiB options generate one block at a time on temporary disk and require S3 input support. Setup checks its SHA-256 on every lease. The optimizer uses the original Guard inputs. No private data, model download or local GPU is needed.

Complete [setup and dev access](README.md#setup) first. Ask your Dorbit contact to enable provider staging for your account. Dorbit allocates each volume to a single account and dataset. On servers supporting encrypted staging, the volume holds authenticated ciphertext. Verified inputs are decrypted on the selected host. The service, provider and selected host must still be trusted. If GPU Python lacks `cryptography` or verification fails, Dorbit falls back to a normal transfer. Credentials in `secrets` or `registry_auth` are excluded from staged inputs. Debug sessions skip this cache. The original Guard benchmark keeps its original image. This comparison uses the storage-aware `guard-sm120-cu128-r2` image pinned by digest in [staging.py](staging.py).

Dorbit can avoid two independent transfers. Check both when comparing [measured times](https://dorbit-ai.github.io/dorbit-run-examples/#provider-staging).

| Transfer | What must match | Evidence after the Run |
| --- | --- | --- |
| Computer to S3 | Full project, including code and generated inputs, on the same account | `reused_input_bytes` counts bytes skipped during submission. |
| Storage to GPU | Large files on the same Vast machine or in an eligible RunPod data center | `cache_outcome="hit"` and `verified_cache_bytes` confirm a verified restore. |

A repeat can reuse S3 even if the GPU volume misses. A small code change can require uploading the project again while leaving the GPU copy usable. A new submission still reads and hashes local files. Keep a local backup.

When launching multiple hosts, Dorbit can favor a stable Vast machine with a matching copy. Device, price, location and quality constraints still apply. Dorbit estimates time to prepare the inputs using past transfers or restores where available. It can choose a different ready host if that host is expected to start sooner. Preview does not reserve a host or promise a hit.

## Preview for free

Choose one provider for the comparison. Run its preview block and keep using the same Bash session for the three submissions. The total cap stays at USD 0.80 per Run.

| Provider | Hourly cap | Option for `preview` and `submit` |
| --- | ---: | --- |
| Vast (default) | USD 1.50 | `--provider vast` or omit the option |
| RunPod | USD 1.80 | `--provider runpod` |

**Vast**

```bash
PROVIDER=vast
python staging.py preview --size-mib 512 --provider "$PROVIDER"
```

**RunPod**

```bash
PROVIDER=runpod
python staging.py preview --size-mib 512 --provider "$PROVIDER"
```

Each `submit` below reads `$PROVIDER` from your shell. You can omit `--max-hourly-usd`. Preview does not save your options or reserve a GPU. Check `compatible` and `admission_blocker` before submitting.

Check `staging.eligible_bytes`, `staging.available_copies` and the cost estimate. Zero eligible bytes means the deployment, account or workload cannot use a GPU volume. A project too large for the 10 GB volume can still reuse an eligible S3 upload. `available_copies` counts idle GPU volumes only. Check `s3_max_retention_seconds` in the staging preview for server support, then use `python staging.py list` for actual copies and deadlines. Preview does not create a volume.

## Run a control and two repeats

Each `submit` requests a new paid Run capped at USD 0.80. The three Runs together have a USD 2.40 compute limit. The per-copy storage estimate shows what one retention interval could cost at the maximum rate. Storage is free during the dev trial, so only compute counts toward the cap. A volume can stay attached past expiry until the Run finishes. Run each block separately and wait for completion before requesting the next lease.

**1. Start with a control.** Replace `1`, `2` and `3` with unused trial numbers if you have used them before, even for a different size. Choose a dataset with no retained copy. If you already ran this example, inspect your inventory first. `--no-staging` skips provider volumes and creates no new retained S3 copy. It can still reuse an existing S3 upload.

```bash
CONTROL=$(python staging.py init 1) &&
python staging.py submit "$CONTROL" --provider "$PROVIDER" --size-mib 512 --no-staging &&
python staging.py wait "$CONTROL"
```

**2. Request a one-hour copy.** Expect `seeded` when the GPU can attach a new volume. An existing copy may already yield a hit.

```bash
FIRST=$(python staging.py init 2) &&
python staging.py submit "$FIRST" --provider "$PROVIDER" --size-mib 512 --retention 3600 &&
python staging.py wait "$FIRST"
```

Before you repeat, run `python staging.py list`. Check the `s3` entry and its `expires_at` time. The requested hour starts at submission. A subsequent use cannot extend it.

**3. Reuse the same large files on a new lease.** Look for `cache_outcome: hit` and `verified_cache_bytes`. A different location may seed another copy.

```bash
REPEAT=$(python staging.py init 3) &&
python staging.py submit "$REPEAT" --provider "$PROVIDER" --size-mib 512 --retention 3600 &&
python staging.py wait "$REPEAT"
```

Compare `submit_to_accept_s`, `stage_seconds` and `submit_to_training_upper_s`. The first includes reading and hashing the inputs, any S3 upload and API acceptance. The second measures preparation on the GPU. The third measures from submission through setup to an upper bound on training start. File generation and preview happen before the clock starts. Also compare `submit_to_first_update_upper_s` and `verified`. Keep all outcomes, including misses.

To isolate the GPU transfer, repeat step 1 with a **new trial number** while the S3 copy is live. This additional Run is billable under the same limits. Confirm the same `reused_input_bytes` as the staged repeat. To measure another full upload, first remove only this test dataset as described below.

Use fresh trial numbers when switching providers. Availability varies. A missing or busy volume can trigger an ordinary transfer. A hit skips the large-file download but still requires verification and a local copy. GPU acquisition and image startup can still dominate.

## Adjust the hourly cap

`--max-hourly-usd` overrides the provider default. For example, to keep the previous RunPod cap, preview with a lower limit.

```bash
python staging.py preview --size-mib 512 --provider runpod --max-hourly-usd 1.50
```

Use the same options for `submit`. If `wait_reason` is `hourly_cap`, check `lowest_observed_hourly_usd` and preview again with a price you accept. Supply changes and the example never raises your cap automatically. If the required reservation exceeds USD 0.80, the preview reports `no_affordable_plan`. Lower the hourly cap to reduce the reservation.

## Resume or retry

For a retry after updating the example, use the original Run ID, provider, limits and other options. If you previously used the RunPod default of USD 1.50, pass `--max-hourly-usd 1.50` explicitly. Use a fresh trial number when changing the limit.

Retiring the original Run prevents new reuse of its S3 upload. GPU volumes keep their own deadlines.

Each trial number saves a UUID under `results/ids`. To recover, repeat `init` with the same number and use `wait`. On a submission transport error, retry with the original ID and identical arguments. For a new paid run, choose a new number. By default `wait` polls for up to one hour and retries temporary connection failures. Change the local limit with `--timeout 600`. Stopping `wait` leaves the Run active. Resume with the same ID. `submit_to_verified_fetch_s` measures time through local verification and includes time spent away before resuming. Use `python pilot.py status "$REPEAT"` for details or `python pilot.py cancel "$REPEAT"` to request cancellation, then check cleanup and billing.

## Inspect and remove a dataset

```bash
python staging.py list
```

Find `staging_id` in the training result or inventory. The ID covers the matching large files across locations and projects in your account. Remove only that dataset by replacing the placeholder below with its UUID. A Run ID is a different identifier.

```bash
python staging.py delete STAGING_UUID
python staging.py list
```

Deletion covers every retained S3 project and provider copy sharing that ID, even if you changed a small source file. New use stops immediately. Previously admitted Runs may still read their inputs. Physical deletion waits for references, GPU detachment and transfer cleanup. Poll the list until the ID disappears. Results and checkpoints expire independently.

## Adapt your own job

```python
import os
from dorbit import Client

runs = Client("https://dev.dorbit.ai/api/compute/v1", os.environ["DORBIT_API_KEY"]).runs
job = dict(
    project="./my-project",
    image="dorbitai/run-base:pytorch-2.8.0-cu128-r2",
    command=["python", "train.py"],
    expected_seconds=300,
    clouds=["runpod"],
    max_hourly_usd="1.80",
    max_total_usd="0.80",
    staging=True,
    staging_retention_seconds=3600,
)
print(runs.preview(**job)["staging"])
```

Check the [Managed Runs terms](https://dev.dorbit.ai/api/terms/managed-runs#dev) and [provider terms and access information](https://dev.dorbit.ai/api/terms/cloud-providers#providers) before retaining files. Restricting GPU placement does not restrict all storage to that provider. Files of at least 1 MiB must total 32 MiB or more. An S3 project may contain up to 64 GiB, 4,096 files and a 768 KiB compact manifest. On supported deployments, `staging=True` can retain **the entire uploaded project**, including source code, even if there is no GPU volume. Choose the retention in seconds (60–604800, default 86400). The S3 deadline is fixed at submission and capped at 72 hours after upload creation. Reuse cannot extend it. Each verified use of a GPU volume resets that volume's clock at input preparation. Choose a duration longer than the expected training and idle gap for sequential jobs. A copy may be evicted earlier under storage pressure.

[Measured hit timings](https://dorbit-ai.github.io/dorbit-run-examples/#provider-staging) · [API reference](https://github.com/dorbit-ai/dorbit-sdk/blob/main/MANAGED_RUNS_REFERENCE.md#provider-staging) · [Custom images](image/README.md)
