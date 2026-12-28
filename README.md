# Dorbit GPU job examples

Train a small PyTorch model on a remote GPU, disconnect and retrieve the result by Run ID. You need Python 3.11 or 3.12 and Bash. You can run the client without a local GPU, PyTorch or Docker.

| Example | What to try |
| --- | --- |
| [Quickstart](quickstart.py) | Run [linear regression](train.py) on synthetic data. Only `train.py` is sent as input. |
| [Compare clouds](#compare-clouds) | Compare startup time and settled charges by Run ID for a CUDA check or a [65-second PyTorch training loop](#compare-training-runs). |
| [Collect scores as commands finish](outputs.py) | Compare five learning rates on two GPUs and [follow early results](#collect-scores-as-commands-finish). |
| [Guard benchmark](GUARD.md) | Upload a multi-file MuJoCo Warp project, compare learning rates, reuse setup or request parallel jobs. Guard uses Vast RTX 5090 GPUs. |
| [Input staging](STAGING.md#preview-for-free) | Compare repeated uploads on Vast or RunPod. Try `python staging.py preview --provider runpod` for a free preview. |
| [Debug a failed job](GUARD.md#debug-an-intentional-failure-over-ssh) | Read logs and open a temporary SSH session. This example deliberately fails and incurs charges. |
| [Recover on another GPU host](recovery.py) | [Resume a counter from a checkpoint](#recover-on-another-gpu-host) after a confirmed host loss. |
| [Render a MuJoCo frame](image/README.md#render-without-a-display) | Check EGL or OSMesa and preview a Vast host with minimum CPU and RAM. |
| [Customize an image](image/README.md) | Extend the Dorbit PyTorch, MuJoCo or Guard base with dependencies. |

[Guard performance report](https://dorbit-ai.github.io/dorbit-run-examples/) · [512 MiB staging results](https://dorbit-ai.github.io/dorbit-run-examples/#staging-512)

## Setup

Already cloned this repository? [Update your checkout and SDK](#update-an-existing-checkout) before trying a new example.

You can install these examples and run the local tests without any account or API key. The [Python SDK](https://github.com/dorbit-ai/dorbit-sdk) is pinned to a public commit in [requirements.txt](requirements.txt). Python package installation requires Git and internet access.

```bash
git clone https://github.com/dorbit-ai/dorbit-run-examples.git
cd dorbit-run-examples
```

Run `bash` first, change to the directory containing this README and run the following block. Use a fresh virtual environment. Keep the checkout on a local filesystem that supports hard links. The examples use them to save complete IDs and results without overwriting existing files.

```bash
python3 -c 'import sys; sys.exit(0 if sys.version_info[:2] in ((3,11),(3,12)) else "Use Python 3.11 or 3.12")' &&
python3 -m venv .venv &&
source .venv/bin/activate &&
python -m pip install -r requirements.txt &&
python -c 'from dorbit import Client; from importlib.metadata import version; print(version("dorbit"), hasattr(Client, "runs"))'
```

Expect `0.2.0a11 True`. If you are updating an existing checkout, pull the latest changes and run `python -m pip install --upgrade -r requirements.txt` in your environment. To try a local operation, run `python quickstart.py init`. It prints a UUID and saves it under `results/ids/`. Running the same command again returns the same ID. No GPU is rented. You can also run the [offline tests](#offline-tests).

### Configure dev access

Live previews and submissions use `https://dev.dorbit.ai/api/compute/v1`. Ask your Dorbit contact for your own dev account, credits and a **GPU leases** key. Anyone with a key for the same account may see results or stop jobs. Keep accounts, working directories and keys separate.

Submit a Run only if you agree to the [Dorbit terms for Managed Runs](https://dev.dorbit.ai/api/terms/managed-runs#dev) and any provider terms that apply to you. Review [provider terms and access information](https://dev.dorbit.ai/api/terms/cloud-providers#providers) for all services involved. You decide whether dev meets your confidentiality requirements for private code, weights and other data.

Any launch candidate can read your container image, even if another host runs the job. Dorbit and the selected GPU host can read your inputs. The examples use synthetic data.

Run this line **by itself** in Bash and enter your dev key at the hidden prompt. Skip the rest of the live instructions if you do not have a key.

```bash
IFS= read -rs -p 'Dorbit dev API key > ' DORBIT_API_KEY
```

After entering the key, export it for this shell.

```bash
echo
export DORBIT_API_KEY
```

## Preview for free

```bash
python quickstart.py preview
```

Preview sends job settings, input names, sizes and digests. It skips file contents and reserves no GPU. Review `compatible`, `admission_blocker`, `estimated_total_usd`, `initial_hold_usd` and `resolved_image`. If supply or balance blocks the job, stop here. Availability, prices and image tags can change before submission.

## Save an ID and submit

Save a UUID offline. The same directory and trial number reproduce the saved ID. Keep the `results/ids` directory private.

```bash
RID=$(python quickstart.py init)
echo "$RID"
```

**Only the following step starts paid work. The total limit for this Run is USD 0.80.** The hourly limit is USD 1.50. The 300-second estimate helps placement. Training stops after 30 updates.

```bash
python quickstart.py submit "$RID"
```

After acceptance you can disconnect. If the response is lost, check the same ID first. To retry the submission use the same ID, files and options. For an intentionally new paid job, use `python quickstart.py init --trial 2` and keep the new ID separately.

## Reconnect and retrieve results

In a new terminal, run `bash`, return to this directory, activate the environment, set the same account’s dev key and restore the original ID. For trial 1 use `RID=$(cat results/ids/linear-regression-1.id)`. On another computer, supply the saved UUID directly.

```bash
python quickstart.py status "$RID"
```

After `state` becomes `completed`, read the verified result. Expect a GPU name and a smaller `final_loss` than `initial_loss`. Ordinary outputs expire 24 hours after settlement starts.

```bash
python quickstart.py result "$RID"
```

To request a stop use `python quickstart.py cancel "$RID"`. Check status until cleanup is `confirmed` and billing is `settled`. Read `charged_usd` for the final cost. For a failed job, inspect `reason` and `items`. If the outcome is unknown, check for side effects before starting new work. Run `unset DORBIT_API_KEY` when finished.

## Compare clouds

With [dev access](#configure-dev-access), use [compare.py](compare.py) to test one provider at a time. Each provider sees the same command, one GPU, one launch candidate at a time, and the same pinned public PyTorch 2.8.0 CUDA 12.8 image. The command initializes CUDA, queries the GPU name and returns a small JSON file. It measures startup and result delivery. For training speed, use a representative training job.

Pass `clouds=["vast"]` or `clouds=["runpod"]` to both `runs.preview` and `runs.submit` to restrict a Run to one provider. Omitting the option keeps the dev defaults, Vast and RunPod. Review every eligible GPU provider. This filter does not restrict storage providers. Provider-local [input staging](STAGING.md) applies to eligible Vast and RunPod hosts.

These previews are free. The script also accepts `lambda` on deployments that enable it.

```bash
python compare.py preview vast
python compare.py preview runpod
```

Review the offers and credit holds. If either preview fails or shows no compatible offers, skip that provider. To constrain hardware, pass the same `--model` identifier to preview and submit on each provider. Otherwise the GPU models can differ. You can also pass a fully qualified public `--image` pinned by SHA-256 digest. It must support Dorbit, `python3`, CUDA and `nvidia-smi`.

**Each submit below authorizes one paid Run with a USD 1.00 total cap and USD 1.50 hourly cap.** The script previews the request again before submitting. The caps apply per Run. Use the same options for preview and submit if you change `--max-hourly-usd` or `--max-total-usd`.

```bash
VAST_ID=$(python compare.py init vast)
python compare.py submit vast "$VAST_ID"
```

```bash
RUNPOD_ID=$(python compare.py init runpod)
python compare.py submit runpod "$RUNPOD_ID"
```

Recover the same IDs by repeating `init` in the same directory. Use `--trial 2` on `init` only for a new comparison. After a lost reply, check `python quickstart.py status "$VAST_ID"` or `python quickstart.py status "$RUNPOD_ID"` before retrying with identical settings.

```bash
python compare.py report "$VAST_ID" "$RUNPOD_ID"
```

Pass only IDs you submitted. The report waits up to 2,000 seconds per ID. A local timeout leaves the job running. Repeat the report or request a stop with `python quickstart.py cancel "$VAST_ID"` using the relevant ID. Keep a record of the requested cloud for each ID. A failure before selection can leave `provider` and `model` empty. Each line includes the actual selection when available, the state and the final Dorbit dev charge in USD once settled. A missing charge is unknown. The underlying provider invoice is separate.

- `submission_queue_seconds` measures acceptance until the worker starts handling the Run. `queue_wait_seconds` is the separate scheduling wait when reported for the job.
- `ready_seconds` and `command_seconds` measure job start to GPU readiness and command dispatch, respectively.
- `failure_stage`, `failure_reason` and `retries` show where work stopped and how many retries the job recorded. `restart_count` counts restarts from a checkpoint.
- `lease_charges` lists each lease’s charge, including failed attempts when billed. Use `dev_charged_usd` for the settled total. Missing values mean the measurement is unavailable.
- `submitted_to_settled_seconds` measures server acceptance through cleanup and settlement. It excludes local requests before acceptance and the final download to your machine.
- `verified` requires a successful Run and a checksum-verified result reporting one CUDA device. Keep failed trials when comparing reliability.

### Compare training runs

Use `--train` for a fixed-duration synthetic workload. The client uploads [compare_train.py](compare_train.py) as `train.py` and runs it with the pinned PyTorch image. Each Run requests one GPU and at least 24 GiB of disk, with a 75-second work estimate and a 135-second execution limit. The example uses the same hourly and total caps as the CUDA check above. It keeps a separate local ID for each provider, trial number and workload.

Start with a free preview. Replace `vast` with `runpod` for a second trial. Review the selected model, credit hold and limits before continuing.

```bash
CLOUD=vast
python compare.py preview "$CLOUD" --train
T=$(python compare.py init "$CLOUD" --train)
```

**The following submit starts a paid training Run.** The report accepts multiple IDs, for example `python compare.py report "$T" "$OTHER_ID" --train`. Passing `--train` to the report requires valid training metrics for each ID.

```bash
python compare.py submit "$CLOUD" "$T" --train
python compare.py report "$T" --train
```

The model trains on synthetic data until at least 65 seconds have elapsed, checking time every 100 optimizer updates. The report shows the GPU name, `updates`, final measured `loss` and training-loop `duration` in seconds. Compare `updates / duration` only for this small model. Python, CPU speed and kernel launch overhead can dominate the measurement. The loop excludes interpreter and model startup, which count toward `command_duration_seconds`.

**Check the GPU models before comparing providers.** Different GPUs and CPUs can change throughput even with the same image and program. Restrict both previews and submissions with the same `--model` where possible, or group results by GPU model and report them separately. A fixed time budget allows different numbers of updates, so the final loss can differ.

## Collect scores as commands finish

[outputs.py](outputs.py) trains five small linear models on synthetic data. Two commands can run at once on a shared two-GPU host. Each writes `score.json` under its own `DORBIT_OUTPUT_DIR`. Dorbit collects those files as commands finish. The script checks for new scores every three seconds, then downloads all available outputs, including model weights, into `final/`.

Start with the free preview. Check that `output_backend` is `s3`, review the budget and confirm the deployment has compatible GPUs.

```bash
python outputs.py
RID=$(python outputs.py --init)
echo "$RID"
```

**Only `--submit` authorizes paid work.** The hourly cap for both GPUs together is USD 2.80 and the total Run cap is USD 1.50.

```bash
python outputs.py --submit "$RID"
```

To reconnect, use `python outputs.py --follow "$RID"`. Recover the saved ID with `RID=$(python outputs.py --init)` in the original directory. Each invocation that follows a Run creates a fresh `results/<RUN_ID>/sweep-*/` folder. Scores appear under `task-0/` through `task-4/` as they become available. Fast jobs can finish before the first download. Keep any saved scores if the host fails. Uncollected files can be lost. Final outputs expire 24 hours after settlement starts.

## Recover on another GPU host

[recovery.py](recovery.py) saves a counter to `progress.json` after each step. If Vast loses the host, Dorbit can restart the command once on another host from the latest verified checkpoint. A short Run may finish before a snapshot is available. The example does not force a failure.

Preview for free and check the initial hold and available credit. Save the Run ID offline with `--init`. Repeating it in the same directory returns the saved ID.

```bash
python recovery.py
RID=$(python recovery.py --init)
echo "$RID"
```

**The next command authorizes up to USD 1.00 total, including any restart.** The hourly cap is USD 1.50 per lease. Setup, execution and restart downtime share a 600-second deadline. A restart requires enough remaining time and credit.

```bash
python recovery.py --submit "$RID"
```

Reconnect with `python recovery.py --follow "$RID"` to wait without submitting again. Both commands print the receipt and exit with a nonzero status if the Run failed or was cancelled. Check `restart_count`, `restart_blocked` and `charged_usd`. Retry an interrupted submission only with the original ID and unchanged options.

## Update an existing checkout

The [latest examples](https://github.com/dorbit-ai/dorbit-run-examples) and [live API reference](https://github.com/dorbit-ai/dorbit-sdk/blob/main/MANAGED_RUNS_REFERENCE.md) track `main`. For this checkout, use the [reference links below](#reference). They match the pinned SDK commit, even when `main` has newer features.

If you may need to retry an interrupted submission, keep the current checkout unchanged and use a separate clone for new work. Check the original Run ID before retrying. Preserve `results/ids/` when updating so you can reconnect to previous Runs.

In Bash, from a clean checkout on `main`, use the dedicated virtual environment created during setup. The SDK commit can change while the package version stays the same. Reinstalling the requirements picks up that exact commit.

```bash
git pull --ff-only &&
source .venv/bin/activate &&
python -m pip install --force-reinstall -r requirements.txt &&
python -m pip check
```

To check the installed revision, compare the commit IDs at the ends of these two lines.

```bash
grep '^dorbit @' requirements.txt
python -m pip freeze | grep '^dorbit @'
```

These steps do not submit jobs. With your [dev key configured](#configure-dev-access), run `python quickstart.py preview` to check current availability. Use a new trial number for a new experiment.

## Reference

[SDK guide](https://github.com/dorbit-ai/dorbit-sdk/blob/adb30dfbd748aba300ad39c9cfd04913d50ff3a2/MANAGED_RUNS.md) · [Python API reference](https://github.com/dorbit-ai/dorbit-sdk/blob/adb30dfbd748aba300ad39c9cfd04913d50ff3a2/MANAGED_RUNS_REFERENCE.md) · [OpenAPI](https://github.com/dorbit-ai/dorbit-sdk/blob/adb30dfbd748aba300ad39c9cfd04913d50ff3a2/openapi/gpu-lease.openapi.yaml)

## Offline tests

```bash
python -m pip install pytest
python -m pytest -q
```

The tests use local fixtures and do not submit GPU jobs.

## Contributing

See [development instructions](CONTRIBUTING.md) and [private security reporting](SECURITY.md).

## License

The example code is available under the [Apache License 2.0](LICENSE). Dependencies and external container images retain their respective licenses.
