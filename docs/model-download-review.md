# Model download review

The CLI now protects local weights when repository names collide, launches a ready checkpoint when a companion is unavailable, and uses the public model bundles. The implementation is in commits `a772b09` and `d9b40f8` on `t3/fix-metis-model-downloads`. Commit `cc46e13` added the first regression cases. The edited-checkpoint test failed on the merged baseline `c9d548b` because `serve` reported “not downloaded yet.”

## Findings and regression coverage

| Finding | Change | Regression evidence |
| --- | --- | --- |
| 1. Repository and revision collisions | New uncataloged pulls use `owner--repo[@revision]`. Older short directories require a matching manifest for uncataloged repos. Catalog names retain their existing naming rules. Preflight and the locked writer both refuse a foreign manifest, including with `--force`. | `two_owners_can_pull_same_name_including_through_explicit_run_lora`, `force_refuses_a_foreign_repo_or_revision_even_in_its_flat_destination` |
| 2. Missing companions block launch | The picker uses the checkpoint alone for its badge and space gate. It labels companions optional. The launcher prepares the checkpoint, offers the missing companions, reports each skipped part, and serves the prepared path. An explicit `pull` still preflights the requested bundle. | `picker_accepts_ready_checkpoint_even_if_companion_wont_fit`, `run_continues_with_ready_checkpoint_when_companions_are_offline_or_too_large`, `full_bundle_must_fit_before_the_first_transfer`, terminal checks below |
| 3. Invalid home creates roots in the current directory | Home-derived roots require an absolute, nonempty `HOME`. An explicit `M3TIS_MODELS_DIR` still works independently. | `missing_empty_and_relative_home_do_not_make_cwd_a_models_root` |
| 4. Active download bytes missing | Progress reads the etag after the first dot in both Hub filename formats. It counts the largest allocated partial for each filename hash and caps the count at the expected file size. | `manifest_verifies_every_file_and_counts_largest_active_incomplete_file`, live bar below |
| 5. Orphaned partials and byte-resume claim | The locked writer removes stale Hub `*.incomplete` files before transfer and after verification. The README describes restart at file granularity. | `cleanup_removes_stale_incomplete_files_before_and_after_hf`, interrupted live pull below |
| 6. Model directory symlinks | Downloads resolve an in-root target and lock the opened directory. A target outside the root is refused. Model removal refuses a symlink and prints both paths. | `download_follows_only_in_root_model_link_and_rm_names_both_paths` |
| 7. Configured root or parent is a symlink | Removal canonicalizes the configured root and uses descriptor-relative, no-follow operations below it. | `rm_through_a_linked_parent_deletes_only_the_selected_directory`, `removal_refuses_outside_paths_root_and_symlink_escapes` |
| 8. Hidden Hub diagnostics | A reader drains stderr during transfer. Failure reports the last 20 lines and redacts Hub tokens, Bearer credentials, and the resolved token value. | `hf_failure_shows_bounded_redacted_diagnostics` |
| 9. Hub settings | API requests honor `HF_ENDPOINT`. Credential lookup checks `HF_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME/token`, then the default Hugging Face token file. The transfer receives the resolved credential. Offline mode skips API requests. | `token_precedence_endpoint_offline_and_reserved_manifest_exclusion` |
| Edited tracked files | `serve` names the changed file. `run` and `pull` require an explicit force refresh before replacement. New manifests record modification times. Suspicious same-size files with a Hub digest can be checked against their content. | `edited_checkpoint_is_named_and_preserved_by_serve_run_and_pull`, `same_size_local_edit_requires_force_and_force_restores_the_file` |
| Unattended removal | A nonterminal removal with a local target requires `--yes` and exits with an error before prompting. | `failed_bundle_resumes_and_removal_respects_confirmation_and_companion_scope` |
| Manifest included as payload | The CLI filters the bookkeeping file from Hub trees and older file lists. The publication command excludes local bookkeeping files, and the Python verifier ignores them on both sides. | `token_precedence_endpoint_offline_and_reserved_manifest_exclusion`, `test_local_and_published_download_manifests_are_excluded` |
| Force preflight charges retained files | Refreshes retain unchanged tracked objects or match unmanaged files against their SHA-256 or Git blob ID. The writer rechecks retained inode stamps under lock and requests only the remaining files. | `force_keeps_verified_bytes_even_when_the_whole_model_exceeds_free_space`, `force_reuses_unmanaged_hub_objects_by_content` |
| Failed size lookup cached forever | Only successful trees enter the process cache. A later lookup can retry a failed background request. | `failed_background_tree_lookup_retries_and_only_caches_success` |
| Hub process can outlive the lock | Metis starts the actual `hf` executable directly, including when resolved through `uvx`. The child inherits the lock and receives a Linux parent-death signal. | `hf_child_exits_with_parent_and_releases_the_directory` |
| Removing a shared companion | Before deleting anything, removal checks the other catalog entries for the same repo and revision or the same resolved directory. | `shared_repo_reference_protects_an_uninstalled_catalog_entry`, `rm_companions_preserves_every_directory_when_another_model_uses_the_drafter` |
| Catalog switch and legacy directories | The five requested entries resolve to the CanadaApollo6 bundles on main. Flash-Next retains the turboderp revision, and companion repo IDs are unchanged. The listing prints recognized legacy directories with allocated size. Their printed paths go through the same locked removal checks. | `catalog_lookup_matches_aliases_and_hf_repo`, `legacy_dir_is_listed_and_removable_by_its_printed_path` |

## Verification

- `cargo test -p m3tis-cli` passed 30 unit and 19 integration tests. The existing Flash-Next tokenizer test is marked ignored.
- `cargo clippy -p m3tis-cli --all-targets --no-deps` completed. The CLI had the same warning messages and counts per file as the merged baseline, with 32 binary warnings and 39 on the test target, including 32 duplicates.
- `python -m unittest discover -s tools -p test_m3tis_verify_hub.py` passed.
- In three PTY runs, selecting a ready GLM checkpoint reached the chat client after declining the drafter, running offline, or finding insufficient space. These runs used temporary weights, a loopback health stub, and a stand-in for the chat client. Each exited zero.
- The live Inkling bundle at `f0b60ed81ae4ad9458818cebeb81677256c922eb` reports `model_type=inkling2_loop`. Its tree contains the 19,526,019,168-byte model shard and the 635,801,416-byte `mtp.safetensors`. The CLI accepts the native architecture without a pack and supplies the checkpoint directory to the DSpark loader when an external drafter is absent. GPU inference was outside this check.

## Live companion transfer

The worktree's debug binary ran `pull inkling --no-drafter`. A checkpoint marker in the temporary root selected the catalog's LoRA-only transfer path. The download used the real Hub and `hf` 2.5.0. A terminal process-group SIGINT interrupted the first pull.

```text
Temporary root /tmp/metis-weights-3ehhup82
interrupted return -2 SIGINT True sample sets 2
Completed before SIGINT 1 pending incomplete files 5
resumed return 0 SIGINT False sample sets 12
Completed files kept with same mtime 1
Verified manifest files 18 bytes 116906019 orphan incompletes 0
Temporary root removed True
```

During the retry, filesystem sampling saw an active randomized `.incomplete` file with 47,816,704 allocated bytes of payload. The following terminal frames omit color and cursor controls.

```text
Downloading harness-hub/Inkling-2-Mini-pi-adapted@main to /tmp/metis-weights-3ehhup82/models/Inkling-2-Mini-pi-adapted
 ∞ ───────────────────────  2.0 kB / 116.9 MB  0 B/s  ETA …  README.md
 ∞ ───────────────────────  2.0 kB / 116.9 MB  0 B/s  ETA …  efficiency.gif
 ∞ ───────────────────────  219.9 kB / 116.9 MB  0 B/s  ETA …  race_tight.gif
 ∞ ───────────────────────  219.9 kB / 116.9 MB  483.0 kB/s  ETA 4m02s  race_tight.gif
 ∞ ───────────────────────  1.4 MB / 116.9 MB  483.0 kB/s  ETA 4m00s  trajectory.gif
 ∞ ━──────────────────────  8.6 MB / 116.9 MB  7.8 MB/s  ETA 14s  vllm/adapter_model.safetensors
 ∞ ━━━━━━━━━━━━───────────  62.1 MB / 116.9 MB  7.8 MB/s  ETA 8s  vllm/adapter_model.safetensors
 ∞ ━━━━━━━━━━━━───────────  63.0 MB / 116.9 MB  7.8 MB/s  ETA 7s  vllm/adapter_model.safetensors
 ∞ ━━━━━━━━━━━━───────────  63.0 MB / 116.9 MB  52.8 MB/s  ETA 2s  vllm/adapter_model.safetensors
 ∞ ━━━━━━━━━━━━───────────  63.4 MB / 116.9 MB  52.8 MB/s  ETA 2s  vllm/adapter_model.safetensors
 ∞ ━━━━━━━━━━━━━━━━━━━━━━━  116.9 MB / 116.9 MB  103.4 MB/s  ETA 0s  verifying
Verified harness-hub/Inkling-2-Mini-pi-adapted (116.9 MB)
[m3tis pull] ready: /tmp/metis-weights-3ehhup82/models/Inkling-2-Mini-M3TiS-v2
[m3tis pull] LoRA: /tmp/metis-weights-3ehhup82/models/Inkling-2-Mini-pi-adapted
[m3tis pull] next: m3tis serve inkling-2-mini
```

## Ornith pull preflight

`pull ornith-1.5-35b` resolved the public bundle in an empty temporary root on a 6.6 GB filesystem. The preflight stopped before launching a transfer.

```text
m3tis error: not enough space on /run/user/1000/metis-size-rd2b2vk8/Ornith-1.5-35B-A3B-M3TiS-v2 (14.4 GB needed, 6.6 GB free)
No model files created. Temporary root removed: True
```

## Real model roots

The worktree binary ran `ls` against the real roots read-only. All removals and transfer tests used temporary roots.

```text
glm-5.3-flash  [on disk]  108.2 GB
  CanadaApollo6/GLM-5.3-Flash-Uncensored-M3TiS-v2@main  [on disk]  105.8 GB
  incoai/GLM-5.3-Flash-DFlash2@main  [on disk]  2.3 GB
ornith-1.5-35b  [partial 5%]  773.5 MB / 15.2 GB
  CanadaApollo6/Ornith-1.5-35B-A3B-M3TiS-v2@main  [download]  14.4 GB
  ornith-ai/Ornith-1.5-35B-A3B-DFlash@main  [on disk]  773.5 MB
ornith-1.5-122b  [partial 3%]  1.9 GB / 52.2 GB
  CanadaApollo6/Ornith-1.5-122B-M3TiS-v2@main  [download]  50.4 GB
  incoai/Ornith-1.5-122B-DFlash2@main  [on disk]  1.9 GB
ornith-1.5-397b  [download]  181.1 GB
  emwesoft/Ornith-1.5-397B-EXL3-HQ-35bpw@main  [download]  178.5 GB
  ornith-ai/Ornith-1.5-397B-DFlash@main  [download]  2.6 GB
inkling-2-mini  [partial 5%]  1.1 GB / 21.3 GB
  CanadaApollo6/Inkling-2-Mini-M3TiS-v2@main  [download]  20.2 GB
  incoai/Inkling-2-Mini-DFlash2@main  [on disk]  990.3 MB
  harness-hub/Inkling-2-Mini-pi-adapted@main  [on disk]  107.0 MB
qwen3.8-flash-next  [on disk]  137.4 GB
  turboderp/Qwen3.8-Flash-Next-exl3@2.68bpw_h6_ng8  [on disk]  137.4 GB
qwen3.8-27b  [partial 21%]  4.5 GB / 21.4 GB
  CanadaApollo6/Qwen3.8-27B-M3TiS-v2@main  [download]  16.9 GB
  incoai/Qwen3.8-27B-DFlash2@main  [on disk]  3.8 GB
  harness-hub/Qwen3.8-27B-pi-adapted@main  [on disk]  659.8 MB
/home/riels/models/Inkling-2-Mini  [legacy, not in catalog]  20.2 GB
/home/riels/models/Ornith-1.5-122B-EXL3-3bpw-mixed  [legacy, not in catalog]  95.2 GB
/home/riels/models/Ornith-1.5-35B-A3B-EXL3-3.00bpw-24GB  [legacy, not in catalog]  27.0 GB
/home/riels/models/Qwen3.8-27B-exl3@4.00bpw  [legacy, not in catalog]  16.9 GB
Total disk usage: 413.1 GB
```

## Second review round

Regression commit `db173c0` reproduces 11 failures through the CLI and one in catalog resolution on base `52aab40`. Commit `7070cbd` fixes them.

| Finding | Change | Regression test |
| --- | --- | --- |
| 1. Snapshot weights use symlinks | Discovery follows weight-file links in an unmanaged checkpoint. An ordinary pull reuses the snapshot. Removal still requires independent evidence from regular files. | `snapshot_weight_links_are_ready_without_becoming_removal_evidence` |
| 2. Failed force refresh hides a ready model | Metis resolves the transfer executable before staging. It keeps the previous complete marker and restores the pending state if spawning fails or the transfer fails before touching a payload in a ready install. A partial write leaves a pinned retry, and serving the path checks for that marker. | `failed_force_setup_preserves_the_ready_checkpoint` |
| 3. Checkpoint repair overwrites companions | Force applies only to the named repo. The suggested repair excludes both companions. The test executes the suggested command and checks that subsequent bundle refreshes preserve each edited companion. | `checkpoint_force_preserves_edited_companions_and_repair_names_only_checkpoint` |
| 4. Metadata changes trigger repeated hashing | Status compares size and file stamps. A changed runtime stamp requires an explicit refresh. Force compares uncertain files with their Hub digest, rechecks the retained inode under lock and seals the new stamps after a match. Existing markers still support the older timestamp format. | `changed_stamps_require_explicit_hash_and_force_reseals_without_hf` watches the weights inode with inotify. Status and launch validation produce zero open events, force opens the file, and the next status check again produces zero. |
| 5. Documentation edits block launch | Changes to runtime weights, packs, configuration, tokenizer files or chat templates block launch. Other changed or missing files produce one combined warning per directory per invocation. The test covers catalog and path launches. | `advisory_edits_warn_once_and_runtime_edits_block_path_and_catalog_launch` |
| 6. One companion failure skips the next one | At launch each companion has its own space check, prompt, transfer and diagnostic. Declining either continues launch. Explicit bundle pulls still check aggregate space and report failure if a requested transfer fails, while attempting the remaining companions after a drafter failure. Each failed transfer retains its own redacted stderr tail. | `optional_companions_report_their_own_tail_and_lora_can_finish_after_drafter_failure`, `full_bundle_must_fit_before_the_first_transfer` |
| 7. Intermittent busy directory in the removal test | The linked-root assertion locks a separate directory. Both removal descriptors and both transfer descriptors open with `CLOEXEC`. The duplicate passed to `hf` clears the flag only in that child before exec. The child test counts one inherited model-directory descriptor and zero root descriptors. No unintended post-exec lock was found. The suspected pre-exec overlap with `chattr` was not directly observed. | `removal_refuses_outside_paths_root_and_symlink_escapes`, `hf_child_exits_with_parent_and_releases_the_directory` |
| Overbroad credential redaction | The filter masks Bearer values, the token supplied to the transfer and Hub tokens with at least 20 alphanumeric characters after `hf_`. Diagnostics preserve `hf_xet`, `hf_quant_config.json` and `hf_hub_download`. | `hf_failure_shows_bounded_redacted_diagnostics` |
| Hub environment settings | Both offline flags accept 1, ON, YES and TRUE case-insensitively. The default token location honors `XDG_CACHE_HOME`, and disabling implicit auth suppresses the token on API and download requests. | `offline_spellings_xdg_cache_and_disabled_implicit_auth_reach_both_hub_clients`, `token_precedence_endpoint_offline_and_reserved_manifest_exclusion` |
| Old repo spec causes a duplicate download | For an unmanaged matching short directory, `serve` and `run` name the path the user can launch. The README gives the current Qwen and Inkling bundle specs alongside the sources of the historical measurements. | `legacy_matches_name_the_existing_path_without_an_automatic_download` |
| Three old directories lose catalog defaults | Path lookup maps the two Ornith directories and the pinned Qwen directory to their catalog settings and companions. The listing identifies each alias separately from the downloadable bundle. | `catalog_lookup_matches_aliases_and_hf_repo`, `legacy_matches_name_the_existing_path_without_an_automatic_download` |
| Unlisted orphan, unsafe legacy classification and misleading label | An empty pending marker identifies an interrupted removal. Unmanaged legacy directories need a regular config and regular weights. The CLI excludes Git checkouts from legacy discovery and refuses catalog removal of a Git checkout. A managed uncataloged pull gets the label `not in catalog`. | `lone_pending_and_uncataloged_dirs_are_distinguished_from_projects_and_loose_weights`, `two_owners_can_pull_same_name_including_through_explicit_run_lora`, `legacy_dir_is_listed_and_removable_by_its_printed_path` |
| Dangling model link | Pull reports the link path and its missing target before requesting a Hub tree. | `dangling_download_symlink_reports_the_link_and_missing_target` |
| Missing negative revision cases | The pinned Flash-Next entry rejects an explicit `@5.00bpw`, a directory with that revision and the dash-suffixed directory spelling. | `catalog_lookup_matches_aliases_and_hf_repo` |

### Verification on the engine worktree

- All 200 sequential invocations of `cargo test -p m3tis-cli -q` exited zero with the default parallel test runner. All 400 suite summaries passed, including the removal test on every run. The pack test spawned `chattr`; the temporary filesystem reported that it does not support the requested file flag.

- `cargo test -p m3tis-cli` passed 30 unit tests and 29 integration tests. The existing Flash-Next tokenizer test remains ignored.
- `cargo clippy -p m3tis-cli --all-targets --no-deps` passed. Comparing diagnostics by target, file, lint and message found zero new CLI warnings. The count across targets, including duplicates, fell from 71 to 69.
- A terminal run selected Inkling, answered `n` to the drafter prompt and `y` to the LoRA prompt. The drafter stayed pending, the LoRA completed and the chat-client fixture exited zero. This used a loopback health stub and four-byte model fixtures.
- Six path-based `serve` invocations exercised companion lookup for the old aliases. Qwen found its drafter and LoRA. Each Ornith found its drafter. With both companion flags disabled, none of the three inspected a companion. An invalid preset stopped each invocation before engine loading.
- All transfer and removal tests used temporary roots. Live Hub downloads and GPU inference were outside this run.

### Read-only model listing

The worktree binary ran `HF_HUB_OFFLINE=1 metis ls` against the real roots. Offline mode leaves remote sizes unknown.


```text
glm-5.3-flash  [on disk]  108.2 GB
  CanadaApollo6/GLM-5.3-Flash-Uncensored-M3TiS-v2@main  [on disk]  105.8 GB
  incoai/GLM-5.3-Flash-DFlash2@main  [on disk]  2.3 GB
ornith-1.5-35b  [partial]  773.5 MB / size unknown
  CanadaApollo6/Ornith-1.5-35B-A3B-M3TiS-v2@main  [download]  size unknown
  ornith-ai/Ornith-1.5-35B-A3B-DFlash@main  [on disk]  773.5 MB
ornith-1.5-122b  [partial]  1.9 GB / size unknown
  CanadaApollo6/Ornith-1.5-122B-M3TiS-v2@main  [download]  size unknown
  incoai/Ornith-1.5-122B-DFlash2@main  [on disk]  1.9 GB
ornith-1.5-397b  [download]  size unknown
  emwesoft/Ornith-1.5-397B-EXL3-HQ-35bpw@main  [download]  size unknown
  ornith-ai/Ornith-1.5-397B-DFlash@main  [download]  size unknown
inkling-2-mini  [partial]  1.1 GB / size unknown
  CanadaApollo6/Inkling-2-Mini-M3TiS-v2@main  [download]  size unknown
  incoai/Inkling-2-Mini-DFlash2@main  [on disk]  990.3 MB
  harness-hub/Inkling-2-Mini-pi-adapted@main  [on disk]  107.0 MB
qwen3.8-flash-next  [on disk]  137.4 GB
  turboderp/Qwen3.8-Flash-Next-exl3@2.68bpw_h6_ng8  [on disk]  137.4 GB
qwen3.8-27b  [partial]  4.5 GB / size unknown
  CanadaApollo6/Qwen3.8-27B-M3TiS-v2@main  [download]  size unknown
  incoai/Qwen3.8-27B-DFlash2@main  [on disk]  3.8 GB
  harness-hub/Qwen3.8-27B-pi-adapted@main  [on disk]  659.8 MB
/home/riels/models/Inkling-2-Mini  [legacy, not in catalog]  20.2 GB
/home/riels/models/Ornith-1.5-122B-EXL3-3bpw-mixed  [directory alias for ornith-1.5-122b]  95.2 GB
/home/riels/models/Ornith-1.5-35B-A3B-EXL3-3.00bpw-24GB  [directory alias for ornith-1.5-35b]  27.0 GB
/home/riels/models/Qwen3.8-27B-exl3@4.00bpw  [directory alias for qwen3.8-27b]  16.9 GB
Total disk usage: 413.1 GB
```
