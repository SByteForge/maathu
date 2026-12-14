# Documentation backlog

We build fast first, then bring docs up to frontier-lab standard.
Each item is something you should be able to explain in an interview.

| Doc | What it holds | Status |
| --- | --- | --- |
| README.md | Problem, demo, architecture diagram, how to run | To do |
| docs/ARCHITECTURE.md | App → server → model flow, with the local Gemma path | To do |
| docs/adr/ | Decision records (Expo, providers, monolith, AudioRoute, local-first). Drafts exist in `maathu-draft/docs/adr` | Port and update |
| docs/MENTAL_MODEL.md | "What happens when the user speaks?" step by step | To do |
| docs/INTERVIEW_NOTES.md | Q&A for every decision (why Gemma, why local, why FLEURS...) | To do |
| docs/COST.md | Every component, free option, potential cost | To do |
| docs/DATA.md | Test data: FLEURS (CC-BY-4.0) + own recordings, limits | To do |
| docs/MODEL_CARD.md | Models used, versions, sizes, known weaknesses | To do |
| docs/evals/ | Benchmark reports, one per run | Started |

## Known issues to correct later

- Gemma 4 E2B flips Kannada negation ("soap use maadbedi" → "use soap"). Must re-test and fix before users.
- `voice-lab` loads the full bf16 model (~10 GB); try quantized version and measure the trade-off.
- Mobile app still has everything in `App.tsx`; split into components/hooks.
- Recordings are named "New Recording N"; rename test samples by sentence.
