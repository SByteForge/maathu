# Eval: Gemma 4 E2B, Kannada speech → English (2026-12-14)

**Setup:** `google/gemma-4-E2B-it`, bf16, Apple M3 Pro (18 GB), MPS, local via Hugging Face Transformers.
Prompt: "Translate this Kannada speech into English. Output only the English translation."

## Test 1: own recordings (non-native speaker)

| Said | Gemma | Grade |
| --- | --- | --- |
| Kal subah aath baje aana (Hindi) | Come tomorrow morning at eight. | Good |
| Naanu naale maarukattege hoguttene | Tomorrow I will go to Marukadge. | Partial (market not translated) |
| Neevu hegiddeera? | Neevu hīgi girra. | Fail (transliterated, not translated) |
| Dayavittu table clean maadi, soap use maadbedi | I will clean the table with soap... | **Fail: negation flipped** |

Open question: non-native accent may be a confounding factor, so Test 2 uses native speakers.

## Test 2: Google FLEURS `kn_in` dev split, 5 shortest clips (native speakers)

| Reference | Gemma | Grade |
| --- | --- | --- |
| U.S. President George W. Bush welcomed the announcement. | US President George W. Bush welcomed. | Good |
| Most of the life of the Hebrew family happened in the open air. | The Hebrew family's life was spent in a free environment. | Good |
| The first cases of the disease this season were reported in late July. | The disease model of this season arrived in July. | Partial |
| That didn't seem to make sense to me; it certainly wasn't fair. | I don't know any meaning of this. This is also strange. | Partial |
| Then, Lakkha Singh took the lead in singing the bhajans. | I mean, Laka Singh is running behind. | Fail |

**Score:** 2 good, 2 partial, 1 fail. Latency: ~0.6–0.8 s per clip after an ~8–11 s warm-up.

## Findings

1. Accent is not the main cause; the model's Kannada is the bottleneck.
2. It keeps the topic but misreads key verbs and nouns, which is unsafe for instructions.
3. Hindi works well.

## Next

Compare against a specialist pipeline (AI4Bharat IndicConformer + IndicTrans2) on the same clips.

Data: FLEURS, Google, CC-BY-4.0.

## Test 3: specialist pipeline on the same 5 FLEURS clips

Pipeline: `ai4bharat/indic-conformer-600m-multilingual` (CTC) → `ai4bharat/indictrans2-indic-en-dist-200M`, separate env `indic-lab` (transformers < 5), `use_cache=False`.

| Reference | Specialist | Gemma 4 E2B |
| --- | --- | --- |
| U.S. President George W. Bush welcomed the announcement. | U.S. President George W. Bush welcomed | welcomed. (same) |
| The first cases ... reported in late July. | The first case of the disease this season was reported in late July. | "disease model ... arrived in July" |
| Most of the life of the Hebrew family happened in the open air. | Much of the life of the Hebrew family was spent in the open environment | "free environment" |
| That didn't seem to make sense to me; it certainly wasn't fair. | It doesn't seem to make any sense, it really isn't. | "this is also strange" |
| Then, Lakkha Singh took the lead in singing the bhajans. | Laka Singh then went on to sing bhajans | "running behind" (fail) |

**Score:** specialist 5/5 meaning correct (minor wording gaps) vs Gemma 2/5.
**Hearing:** IndicConformer transcripts match the Kannada nearly word for word (punctuation dropped, one name spelling).
**Latency:** hear 0.3–0.6 s + translate 0.3–0.6 s after a ~8 s first-call warm-up.
**Note:** "the announcement" is not in the Kannada source sentence, so both models were right to omit it; references can be imperfect.

**Decision (provisional):** specialist pipeline is the Kannada path; Gemma stays useful for Hindi and as a general fallback. Re-test with conversational, code-mixed speech before deciding for good.
