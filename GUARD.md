# Run Guard on Dorbit dev

Guard is a small reinforcement learning benchmark. A simulated defender moves its arms to protect its head from an incoming boxing glove. Training uses MuJoCo Warp and PyTorch on Vast RTX 5090 GPUs. The sample generates its own weights and simulation data.

**Use your own dev account.** Dorbit and the selected GPU host can read your project. Keep credentials out of files, arguments and logs.

**Any launch candidate can pull the image and read its contents**, even if it loses. Keep credentials out of image layers. Before including private code or weights, check the [Managed Runs terms](https://dev.dorbit.ai/api/terms/managed-runs#dev) and decide whether you can share them with every candidate. When you pass `registry_auth`, the server restricts simultaneous launches to one per lease. A width of one still permits sequential replacements. Use a temporary, repository-scoped pull-only token. Dorbit and any host selected to stage a project can read its files.

The demo uses its own image with precompiled kernels. No local Docker installation is needed. For your own project, start with a [general PyTorch or MuJoCo base](image/README.md). You can keep training code in your local project.

## Preview for free

Complete the [setup and key steps](README.md#setup) first. Run all commands from the repository root. Use the same working directory for retries.

```bash
python pilot.py preview
```

Preview sends job settings, filenames, sizes and hashes. It skips the file contents. Check `admission_blocker`, compatible supply, `initial_hold_usd`, `launch_width` and `lease_ttl_seconds`. If blocked, check supply, constraints and available credit. Prices and hosts can change before submission.

## Save an ID before paying

This step works offline. It prints and saves one UUID for the default smoke test, 30 iterations, trial 1. Repeating the block in this directory reuses the saved ID.

```bash
RID=$(python pilot.py init)
echo "$RID"
```

Keep the UUID and the `results/ids/` directory. **The next line authorizes a paid run capped at USD 0.80.** If the connection drops, check status with the original UUID. Retry only the submission line with the same ID, files and options. A new ID can start a second paid run.

```bash
python pilot.py submit "$RID"
```

After `Accepted` you can disconnect. No process on your computer needs to stay alive. The server may still be provisioning, running, saving outputs or settling the charge. To stop the run, use `python pilot.py cancel "$RID"` and check its status again.

## Reconnect and fetch

On the original computer reuse `RID`. On another computer install the examples, set a key for the **same account** and use `python pilot.py list` to recover the original ID. Names such as `guard-shared-30` identify the configuration. Multiple trials can have the same name. Match the timestamp and UUID before continuing.

```bash
RID='replace-with-the-original-UUID'
```

Check status any time. Run fetch as soon as an item lists saved outputs, including during settlement or after failure or cancellation.

```bash
python pilot.py status "$RID"
python pilot.py fetch "$RID"
```

- Fetch checks each job independently. To recover just the second job use `python pilot.py fetch "$RID" --index 1`. For a dual-GPU run both tasks belong to job 0.
- The SDK checks file sizes and hashes. The pilot saves recognized artifacts under `results/<UUID>/<job>/` before checking the GPU, input hashes, learning rate, iterations, optimizer updates, contacts and policy checksum. It prints **Verified** per task. A missing or conflicting condition, incomplete set or failed check yields a nonzero exit code. Keep any saved files for inspection. Retrying fetch preserves identical files and refuses conflicting local copies.
- Verification describes the files. Inspect the job state and `missing_outputs` separately. A successful task can have a failed sibling. Results expire **24 hours from the start of settlement**. Check `outputs_expire_at` in Unix seconds. Copy the results before that time even if billing is pending.
- Confirm `cleanup="confirmed"` and `billing="settled"` before treating `charged_usd` as final. For `outcome_unknown`, check for side effects before authorizing more spending. Only `undispatched_indices` are known to have never started after a partial interruption.

## Compare two learning rates

The shared example schedules two single-GPU jobs sequentially. Preview and reserve a local ID for this comparison.

```bash
python pilot.py preview --case shared
RID=$(python pilot.py init --case shared)
echo "$RID"
```

**The next line authorizes a separate paid run capped at USD 0.80.** Retry only this line with the original ID.

```bash
python pilot.py submit "$RID" --case shared
```

Use the same status and fetch commands as above. Job 0 uses learning rate 0.0003 and job 1 uses 0.00015. Each invocation of `setup_guard.py` verifies the inputs and writes a fresh UUID to `results/setup-id.txt`. Compare the downloaded IDs or read the fetch summary. Matching IDs show both jobs inherited the same setup. Setup can be shared only within a single Run on the same retained lease, after a successful predecessor. Each sequential job gets a clean copy of the prepared project. A replacement lease needs fresh setup. A different ID records that outcome. With `max_parallel=1` jobs run in sequence, but the first lease may have too little time left for the second.

| Case | Work | Total cap |
| --- | --- | ---: |
| smoke | One short job, favor fast startup | $0.80 |
| stable | One job requiring consecutive full quality checks | $0.80 |
| shared | Two rates, one job at a time, reuse when possible | $0.80 |
| parallel | Two rates, up to two concurrent jobs when affordable | $1.50 |
| dual | Two rates on two GPUs of one host, one setup and one working directory | $1.00 |
| pool | Five rates on two GPUs of one host. Each free GPU takes the next rate | $1.50 |
| split | The same five rates on up to two concurrent single-GPU leases | $1.50 |
| timed | Train for at least 300 seconds, finishing the current iteration | $0.80 |
| budget | 30 iterations by default, plan for three hours and favor fast startup at up to USD 0.85 per hour | $2.80 |
| economy | 30 iterations by default, plan for three hours and allow no premium over the lowest eligible estimate | $2.80 |

For three-hour **pricing**, try `--case budget` first. Neither preset runs for a fixed wall-clock duration. The `budget` and `economy` cases have the same price ceilings. Compare `launch_width` in their previews. Setting `startup_premium_pct=0` can leave the service waiting on a single host. Using `"fastest"` within a hard hourly ceiling lets other eligible hosts compete. Either case runs the usual 30 iterations unless you change the count.

For iteration-based cases, pass the same `--case` and `--iterations` (1–500) to preview, init and submit. For an intentional new trial of an identical condition, add `--trial 2` to **init only**, then save its new UUID. Each new submission ID authorizes separate spending. Running init in another directory or after deleting the saved IDs can also create a new UUID.

### Compare one two-GPU host with two single-GPU leases

Run both free previews from the same checkout.

```bash
python pilot.py preview --case pool
python pilot.py preview --case split
```

Both cases run the same five learning rates for 30 iterations each. The hourly limit is USD 2.80 for one two-GPU lease or USD 1.40 per single-GPU lease. Each Run has a USD 1.50 total limit. For this comparison, proceed only when both previews show `command_parallelism=2` and `estimated_waves=3`. Check matching supply. The preview does not reserve capacity.

Use the same case for `init` and `submit` in the workflow above. Run one case at a time with a different Run ID for each. Use `fetch` without a job index to verify all five results. For `pool`, read tasks 0–4 under job 0. For `split`, read task 0 under jobs 0–4. Use the same polling interval for both Runs. Call `fetch` immediately after `completed` and then run `python pilot.py timings "$RID"`. The local `submit_to_verified_fetch_s` includes any delay before calling `fetch`. Compare this time and the settled `charged_usd`. Repeat with `--trial 2` on `init`, reversing the order to reduce launch-order bias.

A successful fetch checks the artifacts. To compare placements, look for two distinct GPU IDs, one setup ID and one lease charge for `pool`. For `split`, look for two GPU IDs, two setup IDs, two lease charges and two simultaneously running jobs in status samples. Flag any other placement separately. Replacements or missed reuse may raise the total number of leases. Two concurrent leases do not guarantee two distinct physical machines.

### Run a timed five-minute test

The default `smoke` preset is a quick functionality check. Use `timed` for five minutes of training. Check `lease_ttl_seconds` in the preview. The lease includes extra time for startup and output transfer. A slow setup or a long final iteration can still exhaust the remaining time. It checks the clock after each full iteration. Warm-up, upload and result return add time. Leave out `--iterations` for this case.

```bash
python pilot.py preview --case timed
RID=$(python pilot.py init --case timed)
```

The next command authorizes spending up to USD 0.80.

```bash
python pilot.py submit "$RID" --case timed
```

Check status with the same ID. Once complete, run `python pilot.py fetch "$RID"` and then `python pilot.py timings "$RID"`. The saved metrics contain the actual `train_s`, iterations, updates and steps. To test a full three-hour workload, use your own time-controlled command with the SDK and a matching budget. **Neither `budget` nor `economy` requests three hours of training.**

## What runs on the host

In [pilot.py](pilot.py), `project=ROOT / "sample"` sends the four files allowed by [sample/.dorbitignore](sample/.dorbitignore). The SDK adds generated `initial.f32` and `manifest.json` supplied through `inputs`. The six files total about 2.12 MiB. Review included and excluded paths with the local `runs.preview_files()` example in the [SDK guide](https://github.com/dorbit-ai/dorbit-sdk/blob/adb30dfbd748aba300ad39c9cfd04913d50ff3a2/MANAGED_RUNS.md#preview-a-local-project). For a project this small, the local storage fallback can reuse matching project files on the same account for up to 24 hours from the start of settlement. Calling `retire()` removes that Run's copy early. A different Run that already linked the same file keeps its own copy until its own cleanup. Reuse saves the upload to Dorbit. Transfer to a new GPU may still be needed. Keep a local source copy. The `outputs=["results/"]` request collects the output directory. Guard uses ordinary outputs for its metrics, policy and setup ID. The separate checkpoint options below are for your own training code.

For a separate comparison with 64, 512 or 1,024 MiB of extra data and a storage-aware image, see [provider staging](STAGING.md).

The benchmark uses the public Guard example image pinned by SHA-256 in `pilot.IMAGE`. Check `resolved_image` against this value or the digest you supplied via `--image`. Guard assumes the example's Linux/amd64 image, `/opt/conda/bin/python3`, the GPU libraries in `/opt/guard` and the SM 120 kernel seed in `/opt/guard-seed/cubin`. Local installation needs only the pinned SDK and NumPy. Setup uses the staged project files and writes a marker. It does not install GPU dependencies. For your own project, see the [SDK project example](https://github.com/dorbit-ai/dorbit-sdk/blob/adb30dfbd748aba300ad39c9cfd04913d50ff3a2/MANAGED_RUNS.md). All Dorbit bases include the SSH service. Docker Hub and GHCR tags can move. Choose a digest for reproducibility.

For retries, keep the original working directory, Run ID and image reference. If you change the image or code, use a fresh ID.

Each of the default 30 iterations performs 32,768 simulation steps and 64 optimizer updates. Guard sets `expected_seconds` to 300 per command (10,800 for budget and economy). Dorbit uses that estimate for placement and cost planning. The training loop controls when to stop.

**A stalled command can spend the full Run budget.** When the budget allows, Dorbit automatically reserves extra time up front on a new lease. Check `initial_hold_usd`, `lease_ttl_seconds`, `lease_extension_seconds` and `funded_runtime_seconds` in preview. A reused lease has only its remaining lifetime. Staging delays and the time reserved for saving outputs can shorten execution.

Guard sets a total spending cap and omits `timeout_seconds`. For your own job, set `timeout_seconds` to limit setup and execution per independent job or for the entire shared pool. Initial provisioning and staging come before this timer. Output transfer and cleanup follow it. Use `max_total_usd` to cap compute charges across all attempts.

### Read the timings

To inspect a Run from the same working directory, call the read-only command after a full fetch.

```bash
python pilot.py timings "$RID"
```

| Field | What it measures |
| --- | --- |
| `submit_to_accept_s` | First local submit call to first successful SDK return. Includes upload. A retry can include time offline. |
| `server_queue_s` | Server's `started_at - submitted_at`. |
| `submit_to_worker_s` | First local submit to the server worker's `started_at`. |
| `submit_to_ready_s` | Time to worker plus the first job's `ready_seconds`. Includes a usable connection and GPU checks. |
| `submit_to_training_upper_s` | Time to worker plus `first_step_upper_seconds`. Guard emits this marker as its training loop begins after setup. |
| `submit_to_first_update_upper_s` | Time to worker plus `first_step_done_upper_seconds`, after the first optimizer update. |
| `submit_to_verified_fetch_s` | First local submit to first complete, verified fetch after completion. Includes any delay before you request the results. |
| `first_job_launch_width` | Actual simultaneous candidate width for the first job. Replacements can increase the total number of contracts. |

Use a synchronized clock. Worker and job times are estimates from different clocks and polling boundaries. A missing event is null. The first-job fields cover job zero in a batch. For the other jobs use the per-job markers in status. Setup completion alone and the exact output-save time are not timed separately. Compare a box-ready reference with GPU readiness, and compare training starts only if both sides include upload and setup. For a consistent result-return measurement, fetch promptly when the Run completes.

Compare the same work and final charges. `first_step_done_upper_seconds` bounds the first completed update on the runner clock, including setup. For submission-to-update latency, also account for client upload and queueing. GPU availability alone measures an earlier milestone.

Guard's `metrics-<task>.json` reports `first_rollout_s` and `first_update_s` from the start of the training loop. The latter includes the rollout. `first_update_host_s` splits this interval into rollout, minibatch selection, forward pass, backpropagation, gradient clipping, optimizer step and final synchronization. `first_update_cuda_s` measures intervals on the CUDA stream. They can include idle gaps and overlap the host times, so keep the two breakdowns separate. `cuda_environment.driver_release` and the process read counters can help compare slow starts. Unavailable values may be null.

## Advanced SDK options

Use these fields with `runs.preview` and `runs.submit` in your own Python job. The Guard commands above use their preset values.

### Limit startup candidates and concurrent work

- `max_launch_width` (1–3) caps simultaneous Vast startup candidates **per new lease**. The server can set a lower limit. Price, supply and compatibility can further reduce the actual width. Preview reports `launch_width`. Later replacements or startup retries can increase the total number of contracts over time. A retained lease can start another job with no new candidates.
- `max_parallel` (1–4) caps concurrent **independent jobs** in one Run. For example, `max_parallel=1` and `max_launch_width=3` run jobs sequentially while allowing up to three candidates for a new lease. Check `budget_parallelism` and `reuse_estimate` in preview.
- `gpu_count=2` with two commands runs both tasks on the selected machine in one job, with one setup. The selected host receives the project and inputs for that attempt.
- The `pool` example requires a server with shared queues. Check for `command_parallelism` in a regular preview, then try `python pilot.py preview --case pool`. Five commands on two GPUs give `command_parallelism=2` and `estimated_waves=3`. Dorbit budgets 900 seconds of work on the shared lease. It starts another command as soon as one GPU is free. Use `--case pool` for both `init` and `submit` to run this paid example. The default total limit is USD 1.50. One job holds all five commands, so fetch job 0. The task index in `metrics-4.json` refers to the fifth rate even if it finished early.

### Inputs, outputs and checkpoints

Keep large inputs on disk under `project`. The SDK streams the files and retries interrupted transfers with the original Run ID and unchanged inputs. With S3, a Run can include **64 GiB** across `project` and `inputs`, up to 4,096 files with a 768 KiB compact manifest. The local fallback accepts 320 MiB per project. Check `max_input_bytes` and `max_input_files` in preview. Dorbit queues ordinary S3 uploads for deletion at settlement. With [staging](STAGING.md), an identical project can reuse a retained upload on a different lease. Keep a local copy.

Use `outputs=["results/", "models/", "checkpoints/"]` for final results, including final checkpoints. For periodic recovery, use a separate `checkpoint` file. Check `output_backend`, `max_output_bytes_per_job` and `max_checkpoint_bytes` in preview. A shared pool counts as one job.

| Data | S3 limit per job | Inline fallback | Download |
| --- | --- | --- | --- |
| Final `outputs` | Up to 512 files, limited to the smaller of 64 GiB and 128 GiB divided by job count | 16 MiB combined | `run.download_outputs(target, index=index)` |
| Periodic `checkpoint` | One snapshot, limited to the smaller of 8 GiB and 32 GiB divided by job count | 4 MiB | `run.download_snapshot(target, index=index)` |

**GPU time remains billable during transfer.** For large S3 results set `expected_output_bytes` per job so Dorbit can allow extra transfer time. Guard collects `results/` at job end. For earlier collection on a shared host, see [the per-command example](README.md#collect-scores-as-commands-finish). Check `items[index].missing_outputs` even after a failure. Download available files into a new directory under a trusted parent. Retry an interrupted S3 transfer with the same target to resume it.

For a periodic checkpoint, atomically replace one file while training. A saved snapshot can lag or be absent. To opt into automatic recovery after confirmed host loss, set `max_restarts=1` or `2` on a single replay-safe Vast command without SSH debugging. Dorbit restores a verified snapshot on a replacement host when time and credit allow. Your command must reload it and tolerate repeating work. See [the recovery example](README.md#recover-on-another-gpu-host). Guard leaves recovery off.

Retention starts at settlement. Outputs default to 24 hours. S3 accepts `output_retention_seconds` from 3,600 to 604,800. Check `outputs_expire_at` and back up your results. Periodic snapshots expire after 24 hours. Existing jobs using `checkpoint_output` can still call `run.download_checkpoint(target, index=index)`. For new jobs move that path into `outputs` and omit both legacy checkpoint output and retention settings. See the [SDK guide](https://github.com/dorbit-ai/dorbit-sdk/blob/adb30dfbd748aba300ad39c9cfd04913d50ff3a2/MANAGED_RUNS.md) for storage limits and the [HTTP contract](https://github.com/dorbit-ai/dorbit-sdk/blob/adb30dfbd748aba300ad39c9cfd04913d50ff3a2/openapi/gpu-lease.openapi.yaml) for request fields.

## Debug an intentional failure over SSH

This optional example uses a single GPU and the same project as Guard. It tries to open a missing configuration file. Preview includes a two-minute inspection window in the lease budget. Enable SSH before submission with `debug_seconds` (1–600) for work on one host, including shared GPU groups. An authorized SSH user has unrestricted shell access as the job user. The extra inspection time can incur GPU charges.

Use `env` only for non-sensitive settings. Supplying `secrets` or `registry_auth` disables SSH and suppresses logs by default. On supporting servers, `redacted_logs=True` allows literal credential filtering for trusted jobs. Transformed values can still leak. Use short-lived, least-privilege credentials and never include them in project files, commands or collected outputs. A private image does not hide your code from the service or GPU host.

```bash
python debug.py preview
DEBUG_ID=$(python debug.py init)
echo "$DEBUG_ID"
```

**The next line starts a paid demonstration capped at USD 0.80.** Reuse the original ID on any retry.

```bash
python debug.py submit "$DEBUG_ID"
```

Watch for `FileNotFoundError` in stderr. As soon as it appears, inspect the folder and GPU. The status shows `workdir` and, during the failure hold, `debug_until` in Unix seconds.

```bash
python debug.py logs "$DEBUG_ID"
```

If following the stream continues after the error appears, press Ctrl-C. This stops only the local log reader. Run the next block before the debug window expires.

```bash
python debug.py status "$DEBUG_ID"
python debug.py inspect "$DEBUG_ID"
```

To open an interactive shell from a Mac or Linux terminal during that window, run the following command. Use the printed `cd` command, check the contents with `ls -la`, then type `exit`.

```bash
python debug.py ssh "$DEBUG_ID"
```

To inspect two commands sharing a two-GPU host, use the latest SDK and a server supporting shared-host debugging. Preview and initialize a separate ID.

```bash
python debug.py preview --shared
SHARED_ID=$(python debug.py init --shared)
```

**The next submission starts a paid example capped at USD 1.00.** The second command deliberately fails. Check each task's index, slot, GPU assignment and exit code in status. Both commands share a filesystem and job-user access.

```bash
python debug.py submit "$SHARED_ID" --shared
python debug.py logs "$SHARED_ID" --task 1
python debug.py status "$SHARED_ID"
python debug.py inspect "$SHARED_ID"
```

Each connection creates a temporary Ed25519 key in memory. Dorbit verifies the account and active allocation and signs the public key. The SDK verifies the gateway host key. You never need to register a personal SSH key. Anyone with a suitably scoped key for this account can modify the live environment.

Leaving the shell does not stop billing. To end the inspection early, run `python debug.py cancel "$DEBUG_ID"`. Cancellation changes the final state to cancelled. Check for available outputs. Training failures allow partial output capture before inspection. A setup failure can leave no outputs. Otherwise expect a failed job once the inspection window ends. Run `python debug.py status "$DEBUG_ID"` again and check for confirmed cleanup and settled billing. The saved logs remain readable after the GPU is gone. See the [Python examples](https://github.com/dorbit-ai/dorbit-sdk/blob/adb30dfbd748aba300ad39c9cfd04913d50ff3a2/MANAGED_RUNS.md#inspect-progress-and-failures) for setup logs, individual commands and an interactive terminal.

For an expired ID or a confirmed `retry_new_id` outcome, review the previous work before authorizing another run. Use an unused trial number with `python debug.py init --trial 2` or `python pilot.py init --case shared --trial 2`. Always check unknown outcomes for external side effects first.

When finished, run `unset DORBIT_API_KEY` in the shell used for these examples.

## What happens when a host stalls

Use `max_launch_width` to cap simultaneous Vast startup candidates **per lease**. Use `max_parallel` to cap independent jobs in the same Run. Setting both to 1 permits one active host at a time in a single-job Run. A replacement can bring the total number of contacted hosts above one. This matters if you provide an image pull token.

The quote is an estimate. `startup_premium_pct=0` selects the cheapest eligible estimate. If a single Vast host remains stuck before readiness, Dorbit can check a backup and release the stalled machine. Once deletion is confirmed, the next eligible host may cost more than the original estimate. The hourly and total limits still apply. Read `recovery_pricing` in the preview and `charged_usd` in the settled receipt. A replacement is not guaranteed.
