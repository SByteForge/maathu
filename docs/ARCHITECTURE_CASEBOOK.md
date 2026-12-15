# Maathu Architecture Casebook

Real problems hit while building Maathu (local speech translation for Kannada, Hindi and English), written the way a principal architect would walk through them in a design review or interview.

Each case follows the same shape:

- **Situation:** what we were trying to do
- **Symptom:** what we saw
- **Diagnosis:** how we narrowed it down
- **Root cause:** the real reason
- **Resolution:** what we changed
- **Trade-offs:** what the fix costs
- **Principle:** the reusable lesson
- **In an interview:** a two-sentence version

Environment for all cases: MacBook Pro M3 Pro, 18 GB unified memory, macOS; Python 3.12 via uv; Hugging Face Transformers; Gemma 4 E2B, AI4Bharat IndicConformer and IndicTrans2.

---

## Case 1. The silent performance cliff: model offloaded to disk

**Situation.** Run Gemma 4 E2B (~10 GB of weights in bf16) locally to translate Kannada speech.

**Symptom.** An earlier attempt was "painfully slow." On this run the log printed one quiet line: `Some parameters are on the meta device because they were offloaded to the disk.` No error, no crash.

**Diagnosis.** Measured the machine first: memory pressure ~56% free and ~12 GB of swap already in use. The loader was configured with `device_map="auto"`, which inspects free memory and places layers wherever they fit.

**Root cause.** The loader decided GPU memory was insufficient and kept part of the model on disk. Every forward pass then read weights from disk, roughly two orders of magnitude slower than memory.

**Resolution.**
1. Freed memory (closed browser tabs, stopped a forgotten VM, see Case 2).
2. Pinned placement explicitly: `device_map="mps"` (whole model on the Apple GPU) and `dtype=torch.bfloat16` (16-bit weights, half the size of fp32).

**Trade-offs.** `"auto"` is defensive: it avoids out-of-memory crashes by degrading silently. Explicit placement is fast but fails loudly if memory is short. We chose loud failure over silent slowness.

**Principle.** *Prefer explicit resource placement over "auto" in production paths. A silent fallback is a hidden performance incident.* Treat warnings like "offloaded", "falling back to CPU" or "swap in use" as errors in latency-sensitive systems.

**In an interview.** "The model was technically running but partly from disk because the loader auto-placed layers under memory pressure. I made placement explicit and halved the weight size with bf16, so the system either runs fast or fails visibly."

---

## Case 2. Hidden resource consumers on a "clean" machine

**Situation.** Before loading a 10 GB model, confirm the machine has capacity.

**Symptom.** 18 GB of RAM, yet swap usage was 12 GB and memory was tight with "nothing open."

**Diagnosis.** Ranked processes by memory (`top -o mem`). Top consumers: `qemu-system-aarch64` at 5.7 GB, Apple Virtualization VMs at 4.5 GB, browser web views at ~5 GB, an antivirus daemon and a MySQL server. Traced the qemu process to its parent: a **Multipass** Ubuntu VM started for an old project and never stopped.

**Root cause.** Long-lived background workloads (VMs, databases, security agents) accumulate and are invisible from the desktop.

**Resolution.** `multipass stop --all`, closed browsers and Acrobat; restart recommended to clear residual swap. Free memory went from ~56% to 82%.

**Trade-offs.** Stopping is reversible; deleting VMs would also free disk but is not. Security agents (antivirus) stay on; instead, exclude model and cache directories from scanning where policy allows.

**Principle.** *Measure, don't assume. Every real environment has tenants you did not put there.* Capacity checks come first: disk (`df -h`), memory and swap (`free -h` on Linux), consumers (`top`), accelerator (`nvidia-smi`).

**In an interview.** "On a customer box I never assume it's clean. I check capacity, then who is consuming it, then whether my process is actually on the accelerator. Here a forgotten VM was holding a third of the RAM."

---

## Case 3. Matching the fix to the failure class

**Situation.** Gemma failed to load with `Could not load any image processor class ... Missing optional dependencies: torchvision, Pillow.`

**Symptom.** After a machine restart, the identical error returned.

**Diagnosis.** The restart addressed a memory concern, but the error message names a missing package. Inspecting `pyproject.toml` showed `pillow` and `torchvision` were never added.

**Root cause.** Gemma 4 is multimodal; its processor loads the image component even for audio-only use, which requires image libraries.

**Resolution.** `uv add pillow torchvision`.

**Trade-offs.** Two extra dependencies (~hundreds of MB) for a capability we do not use. Acceptable for a lab; in a slim production image we would evaluate loading only the audio processor.

**Principle.** *Classify the failure before acting: resource (memory, disk), dependency, configuration, access, network or code. Each class has a different fix.* Read stack traces bottom-up; the last line is usually the cause.

**In an interview.** "A restart fixed nothing because it was a dependency failure, not a resource failure. I classify the error first, then pick the fix."

---

## Case 4. Dependency conflict between two models

**Situation.** Add AI4Bharat's specialist pipeline (IndicConformer + IndicTrans2) next to Gemma.

**Symptom.** `ImportError: cannot import name 'PreTrainedTokenizerBase' from 'transformers.tokenization_utils'`.

**Diagnosis.** The import lived inside `IndicTransToolkit`, written against Transformers 4.x. Our environment had Transformers 5.x, which Gemma 4 requires. The symbol had moved.

**Root cause.** Two components with incompatible version ranges for the same library:
`Gemma 4 → transformers >= 5`, `IndicTransToolkit → transformers < 5`. No single version satisfies both.

**Resolution.** Two isolated environments in the same repo: `voice-lab` (Transformers 5, Gemma) and `indic-lab` (Transformers < 5, AI4Bharat). Shared test data via a symlink.

**Trade-offs.** Two environments to maintain and two processes at runtime. In production these become two services (or two containers) behind one interface, which also lets each scale and upgrade independently.

**Principle.** *When dependency ranges cannot intersect, isolate rather than patch.* Monkey-patching a library to satisfy both sides creates fragile, untestable glue. Isolation boundaries often become service boundaries.

**In an interview.** "The two models needed mutually exclusive versions of the same framework, so I split them into separate environments. That boundary later maps naturally to separate inference services behind our SpeechProvider interface."

---

## Case 5. Legacy model code on a modern runtime (KV cache)

**Situation.** Run IndicTrans2 translation with `generate()`.

**Symptom.** `AttributeError: 'NoneType' object has no attribute 'shape'` at `past_key_values[0][0].shape`, inside `modeling_indictrans.py`.

**Diagnosis.** The failing file was the model publisher's own code (loaded via `trust_remote_code`), not ours. The variable is the **KV cache**: stored attention keys and values from earlier generated tokens, so each new token does not recompute the whole sequence.

**Root cause.** The model code expects the legacy tuple cache format; newer Transformers passes a different cache structure, so the old code reads `None`.

**Resolution.** `generate(..., use_cache=False)`.

**Trade-offs.** Without the cache, each new token recomputes attention over the full prefix: cost grows roughly quadratically with output length. Negligible for short sentences; significant for long outputs. The durable fix is to update the model code or pin a compatible Transformers version, and track it as tech debt.

**Principle.** *Know which code you are actually running. With `trust_remote_code`, the model ships its own implementation, and it ages independently of the framework.* Prefer a scoped, documented workaround over silently editing third-party code.

**In an interview.** "The crash was in the publisher's modeling code, which assumed an older KV-cache format. Disabling the cache unblocked us at a known latency cost, and I logged the proper fix as tech debt."

---

## Case 6. Gated models and supply-chain trust

**Situation.** Download AI4Bharat models from Hugging Face.

**Symptom.** `403 ... You are trying to access a gated repo ... not in the authorized list.` An unofficial, ungated quantized copy by another user was available.

**Diagnosis.** Authentication worked; authorization did not. The publisher requires accepting terms and may approve manually.

**Root cause.** Gating is an access-control and licensing mechanism, not a paywall.

**Resolution.** Requested access through the official model pages; waited for approval. Rejected the unofficial copy.

**Trade-offs.** Waiting costs time. The alternative costs trust: these models load with `trust_remote_code=True`, which executes the uploader's Python on our machine.

**Principle.** *Models are software supply chain. Verify publisher, licence and code before running them.* Only enable remote code for trusted publishers; pin to a specific revision so the code cannot change under you.

**In an interview.** "An ungated copy existed, but loading it would have executed an unknown person's code on my machine. I treat model downloads like any third-party dependency: trusted source, known licence, pinned revision."

---

## Case 7. A confounded evaluation

**Situation.** Gemma translated my own Kannada recordings poorly, including flipping a negation: "don't use soap" became "use soap."

**Symptom.** Was the model weak, or was my non-native accent the problem?

**Diagnosis.** Two variables changed at once (model quality and speaker accent), so the result could not be attributed to either.

**Root cause.** Uncontrolled test input: a **confounding variable**.

**Resolution.** Re-ran on Google FLEURS (CC-BY-4.0): native Kannada speakers with aligned English reference translations. Gemma still scored ~2/5, so the model, not the accent, was the main bottleneck. We also found a reference that contained words absent from the Kannada source, so both models were right to omit them.

**Trade-offs.** FLEURS is formal read speech, not conversational code-mixed speech, so it validates the model's Kannada but not Maathu's real use case. Both test sets are needed.

**Principle.** *Change one variable at a time, and question your ground truth.* An evaluation is only as good as its controls and its references.

**In an interview.** "My first test mixed model quality with my accent, so I switched to a native-speaker benchmark to isolate the model. I also found errors in the reference translations, which is why I review references, not just outputs."

---

## Case 8. Generalist vs specialist models

**Situation.** Choose the Kannada speech-translation approach.

**Symptom.** Gemma 4 E2B: 2/5 correct on FLEURS Kannada, but good on Hindi.

**Diagnosis.** Ran a two-stage specialist pipeline on the same clips: IndicConformer (speech → Kannada text) then IndicTrans2 (Kannada → English). Printing the intermediate transcript showed recognition was nearly word-perfect.

**Root cause.** A small general model spreads capacity across many languages and tasks; low-resource languages get little of it.

**Resolution.** Specialist pipeline for Kannada (5/5), Gemma kept for Hindi and as a fallback. Latency comparable: ~0.3–0.6 s to recognise plus ~0.3–0.6 s to translate after warm-up.

**Trade-offs.**

| | One general model | Specialist pipeline |
| --- | --- | --- |
| Quality on Kannada | Weak | Strong |
| Moving parts | One | Two models, two environments |
| Debuggability | Black box | Inspect each stage |
| Breadth | Many tasks and languages | Narrow |

**Principle.** *Route by capability. Use specialists where quality matters and generalists for breadth, behind one interface.* Staged pipelines buy observability: you can see which stage failed.

**In an interview.** "The general model was a black box that scored 2 of 5 on Kannada. The specialist pipeline scored 5 of 5 and let me inspect recognition separately from translation, so we route Kannada to it through a provider interface."

---

## Case 9. Long-running jobs and resumability

**Situation.** Download ~10 GB of model weights at ~4 MB/s (~40 minutes).

**Symptom.** The laptop slept mid-download; the job stalled.

**Diagnosis.** Sleep suspends network and processes. The Hugging Face client stores downloaded chunks in its cache.

**Root cause.** A long job running on a machine with an idle-sleep policy.

**Resolution.** Re-ran the same command; it resumed from the cached chunks. Wrapped it as `caffeinate -i <command>` so the machine stays awake only for the job's lifetime.

**Trade-offs.** `caffeinate` scoped to one command is safer than disabling sleep globally.

**Principle.** *Design long operations to be resumable and idempotent: re-running them should be safe and continue where they stopped.* Scope environment overrides to the job, not the machine.

**In an interview.** "Large artifact downloads must resume, not restart. I re-ran an idempotent command after an interruption and scoped the 'stay awake' setting to that one job."

---

## Case 10. Safe destructive operations

**Situation.** Free disk space (82% full) without losing personal data.

**Symptom.** Hundreds of "duplicate" files (`IMG_5249 2.MOV`), 13 GB of apparently copied folders, and a recording overwritten by `mv`.

**Diagnosis.** Name similarity is not proof of duplication. A file named `X 2.mov` is only a duplicate if `X.mov` exists beside it with the same size. `mv` silently overwrites files of the same name.

**Root cause.** Destructive commands that act on assumptions rather than verified facts.

**Resolution.**
- Deleted only verified duplicates (same name and byte size), via Finder's Trash so each item supports *Put Back*.
- Used `mv -n` (no clobber) after one overwrite.
- Read git's refusal ("local modifications") before using `git rm -f`.
- Excluded sensitive identity documents from syncing into Photos/iCloud.

Result: 47 GB freed, nothing lost.

**Trade-offs.** Verification and reversibility are slower than `rm -rf`, which is irreversible.

**Principle.** *Every destructive action should be verified, reversible, and reviewable.* Dry-run first (list), act second (move to trash), and finalize last (empty trash).

**In an interview.** "I never delete on a pattern match. I verify, make the operation reversible, and keep a log of what moved, the same way I'd run a production data cleanup."

---

## Case 11. Shipping to an air-gapped customer server

**Situation (design exercise).** A customer server runs Python 3.9 and has no internet access. Deploy the Kannada pipeline there.

**Risks identified.**
1. **Runtime mismatch:** Python 3.9 on the host.
2. **No registry access:** cannot `docker pull`.
3. **Lazy model download:** our code fetches weights on first run, which fails offline.
4. **CPU architecture:** built on Apple Silicon (arm64); servers are usually x86-64 (amd64).
5. **Accelerator:** without CUDA base image and NVIDIA Container Toolkit, inference silently falls back to CPU.
6. **Model drift:** "latest" model revisions can change after testing.

**Resolution.**
- Package as a Docker image; the container carries its own Python and locked dependencies (`uv.lock`).
- Build for the target: `docker build --platform linux/amd64`.
- Ship offline: `docker save` → transfer → `docker load`.
- Bake in or mount model weights; set `HF_HUB_OFFLINE=1`.
- Pin model revisions (commit hashes), not "latest".
- Verify GPU placement on arrival with `nvidia-smi`.

**Trade-offs.** Baking weights into the image makes it self-contained but large (GBs); mounting them keeps images small but adds a deployment step.

**Principle.** *Reproducibility means pinning everything that can change: runtime, dependencies, model weights, and hardware target.* Lock files cover code; model revisions and platform flags cover the rest.

**In an interview.** "For an air-gapped site I ship a platform-specific image with locked dependencies and pinned model revisions, transfer it as a file, run with offline mode on, and verify the process is actually on the GPU."

---

## Case 12. Stateful dev servers and network drift

**Situation.** Test the Expo mobile app on an iPhone against the Metro bundler on the Mac.

**Symptom.** iPhone: "Could not connect to server" while the Mac terminal showed Metro still running. Later, two stale entries appeared in Expo Go.

**Diagnosis.** Narrowed suspects: Mac healthy, phone healthy, so the link between them. The failure started after the laptop slept.

**Root cause.** Sleep dropped the network session and the LAN address could change; the phone kept connecting to a stale endpoint. Expo Go's history stores one entry per address, not per project.

**Resolution.** Restart Metro and rescan the new QR code; `--tunnel` as a fallback across networks.

**Principle.** *When two healthy components can't talk, suspect the path between them: addresses, sessions, VPNs, firewalls.* Isolate by halves before changing code.

**In an interview.** "Both ends were healthy, so I focused on the network path. The laptop's sleep had invalidated the session and address, and restarting the bundler fixed it."

---

## Cross-cutting principles

1. **Measure before acting:** capacity, consumers, placement.
2. **Classify failures:** resource, dependency, configuration, access, network, code.
3. **Prefer loud failures to silent fallbacks** in latency-critical paths.
4. **Isolate what cannot coexist:** environments today, services tomorrow.
5. **Treat models as supply chain:** trusted publisher, licence, pinned revision.
6. **Control evaluations:** one variable at a time; verify the references.
7. **Route by capability:** specialists for quality, generalists for breadth, one interface.
8. **Make operations resumable, reversible and reviewable.**
9. **Pin everything that can drift:** runtime, dependencies, weights, hardware target.
