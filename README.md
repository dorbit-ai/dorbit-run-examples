# Dorbit GPU job examples

Train a small PyTorch model on a remote GPU, disconnect and retrieve the result by Run ID. You need Python 3.11 or 3.12 and Bash. You can run the client without a local GPU, PyTorch or Docker.

| Example | What to try |
| --- | --- |
| [Quickstart](quickstart.py) | Run [linear regression](train.py) on synthetic data. Only `train.py` is sent as input. |
| [Collect scores as commands finish](outputs.py) | Compare five learning rates on two GPUs and [follow early results](#collect-scores-as-commands-finish). |
| [Guard benchmark](GUARD.md) | Upload a multi-file MuJoCo Warp project, compare learning rates, reuse setup or request parallel jobs. Guard uses Vast RTX 5090 GPUs. |
| [Debug a failed job](GUARD.md#debug-an-intentional-failure-over-ssh) | Read logs and open a temporary SSH session. This example deliberately fails and incurs charges. |
| [Recover on another GPU host](recovery.py) | Run `python recovery.py` for a free preview. On a server that supports automatic recovery, `python recovery.py --submit RUN_ID` authorizes a paid attempt and up to one checkpoint restart. Use a UUID and keep it for status checks. |
| [Customize an image](image/README.md) | Extend the Dorbit PyTorch, MuJoCo or Guard base with dependencies. |

[Compare GPU input staging and remove a saved dataset](STAGING.md) · [Guard performance report](https://dorbit-ai.github.io/dorbit-run-examples/)

## Setup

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

Expect `0.2.0a8 True`. To try a local operation, run `python quickstart.py init`. It prints a UUID and saves it under `results/ids/`. Running the same command again returns the same ID. No GPU is rented. You can also run the [offline tests](#offline-tests).

### Configure dev access

Live previews and submissions use `https://dev.dorbit.ai/api/compute/v1`. Ask your Dorbit contact for your own dev account, credits and a **GPU leases** key. Anyone with a key for the same account may see results or stop jobs. Keep accounts, working directories and keys separate. Use synthetic code and data. Dorbit and the selected GPU host can read your inputs.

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

## Reference

[SDK guide](https://github.com/dorbit-ai/dorbit-sdk/blob/45fbe48f8c570e81bb1041a57b45f3a94dfbf2bf/MANAGED_RUNS.md) · [Python API reference](https://github.com/dorbit-ai/dorbit-sdk/blob/45fbe48f8c570e81bb1041a57b45f3a94dfbf2bf/MANAGED_RUNS_REFERENCE.md) · [OpenAPI](https://github.com/dorbit-ai/dorbit-sdk/blob/45fbe48f8c570e81bb1041a57b45f3a94dfbf2bf/openapi/gpu-lease.openapi.yaml)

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
