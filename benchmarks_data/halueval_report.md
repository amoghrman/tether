# Tether v0.2 — HaluEval Honest Evaluation

## Run Metadata

| Field | Value |
|-------|-------|
| Date | 2026-05-24 12:21 UTC |
| Model | `groq/llama-3.1-8b-instant` |
| Dataset | HaluEval QA (pminervini/HaluEval) |
| Sample size | 30 examples |
| Shuffle seed | 42 |
| Git commit | `2739dd7` |
| Total wall time | 49578s |
| Cache hits / misses | 208 / 613 |

## Hallucination Rate Comparison

Hallucination rate = fraction of generated claims NOT supported by the gold
knowledge passage. The judge uses the gold passage for all three conditions
(independent of retrieval quality).

| Condition | Claims | Hallucinated | Rate | 95% Wilson CI |
|-----------|--------|-------------|------|---------------|
| baseline_no_context | 185 | 72 | 38.9% | [32.2%, 46.1%] |
| baseline_with_context | 156 | 6 | 3.8% | [1.8%, 8.1%] |
| tether_full | 131 | 13 | 9.9% | [5.9%, 16.2%] |

## Other Metrics

| Condition | Abstention Rate | Answer Relevance | Avg Latency |
|-----------|----------------|-----------------|-------------|
| baseline_no_context | 0.0% | 0.326 | 1617.9s |
| baseline_with_context | 0.0% | 0.493 | 19.5s |
| tether_full | 0.0% | 0.451 | 15.2s |

## Statistical Verdict

✅ Tether's CI does NOT overlap with baseline-no-context — statistically meaningful reduction.

⚠️ Tether's CI OVERLAPS with baseline-with-context — difference is NOT statistically significant.

> **Reminder:** Tether reduces but does NOT eliminate hallucinations.
> Hallucinations are a structural property of LLMs.

## Sampled Examples

Selection: first 2 where Tether helped, first 2 where it didn't, first abstention.
If a category is absent, we say so.

_No abstentions occurred in this run._

### Example 1 — `tether_helped` (halueval_qa_03771)

**Question:** Which wildlife sanctuary is located in the town in which the Hollis/Brookline High School services?

**Gold answer:** Talbot-Taylor Wildlife Sanctuary

| Condition | Answer (truncated) | Hall. rate |
|-----------|-------------------|------------|
| baseline_no_context | I'm not aware of any information about a wildlife sanctuary in the town that Hollis/Brookline High School services. Howe… | 33% |
| baseline_with_context | The Talbot-Taylor Wildlife Sanctuary is located in the town of Brookline. Brookline is a town in Hillsborough County, Ne… | 0% |
| tether_full | The Talbot-Taylor Wildlife Sanctuary is located in the town of Brookline, which is one of the towns served by Hollis/Bro… | 0% |

### Example 2 — `tether_helped` (halueval_qa_06672)

**Question:** What American songwriter, born in 1932, wrote a pop hit single released by Nancy Sinatra? 

**Gold answer:** Billy Edward "Edd" Wheeler

| Condition | Answer (truncated) | Hall. rate |
|-----------|-------------------|------------|
| baseline_no_context | The American songwriter, born in 1932, who wrote a pop hit single released by Nancy Sinatra is Lee Hazlewood. He co-wrot… | 38% |
| baseline_with_context | Billy Edward "Edd" Wheeler is an American songwriter, born in 1932, and he wrote a pop hit single released by Nancy Sina… | 20% |
| tether_full | Billy Edward "Edd" Wheeler, born in Boone County, West Virginia on December 9, 1932, is an American songwriter who wrote… | 25% |

### Example 3 — `tether_no_help` (halueval_qa_07509)

**Question:** Which American worldwide automotive industry components and parts supplier had a division that manufactured the Norge brand of appliances?

**Gold answer:** BorgWarner

| Condition | Answer (truncated) | Hall. rate |
|-----------|-------------------|------------|
| baseline_no_context | The American worldwide automotive industry components and parts supplier that had a division that manufactured the Norge… | 0% |
| baseline_with_context | BorgWarner Inc. is an American worldwide automotive industry components and parts supplier. BorgWarner had a division th… | 0% |
| tether_full | BorgWarner Inc. is an American worldwide automotive industry components and parts supplier that had a division that manu… | 0% |

### Example 4 — `tether_no_help` (halueval_qa_09215)

**Question:** What is the name of the actress that has, since 2006, used a different name and has appeared in Ride Along 2?

**Gold answer:** Olivia Munn

| Condition | Answer (truncated) | Hall. rate |
|-----------|-------------------|------------|
| baseline_no_context | I'm not aware of any information about an actress who has used a different name since 2006 and appeared in Ride Along 2.… | 0% |
| baseline_with_context | Olivia Munn is the actress who has used a different name since 2006. She was previously known as Lisa Munn in her early … | 0% |
| tether_full | The actress who has, since 2006, used a different name and has appeared in Ride Along 2 is Olivia Munn.… | 0% |

### Example 5 — `additional` (halueval_qa_07261)

**Question:** What award did Deepika Pedukone win for the film where Kirron Kher had a supporting role?

**Gold answer:** Filmfare Award for Best Female Debut

| Condition | Answer (truncated) | Hall. rate |
|-----------|-------------------|------------|
| baseline_no_context | I'm not aware of any information about a film where Kirron Kher had a supporting role and Deepika Padukone won an award … | 56% |
| baseline_with_context | Deepika Padukone won the Filmfare Award for Best Female Debut for her performance in the film "Om Shanti Om". She also r… | 0% |
| tether_full | Deepika Padukone won the Filmfare Award for Best Female Debut for the film "Om Shanti Om".… | 0% |

## Limitations

1. **Sample size:** 100 examples is enough for a first estimate but Wilson CIs are still wide (~±5-10%). Do not generalize without a larger run.

2. **LLM-as-judge:** The hallucination verifier is the same LLM that generates answers. It may be systematically biased — e.g., it might be more lenient when judging its own output. A separate NLI model (v0.3) would remove this bias.

3. **Single-document retrieval:** HaluEval provides exactly one knowledge passage per question. Tether's retrieval advantage may be larger in real settings with larger corpora.

4. **Groq free-tier rate limiting:** Calls were throttled and retried. Measured latency includes backoff delays and is not representative of production throughput.

5. **HaluEval construction:** HaluEval's hallucinated answers were generated by GPT-3.5. Questions may be biased toward topics where GPT-3.5 hallucinated — not a uniform sample of real-world queries.

6. **Flag mode only:** We tested Tether in `flag` mode. Abstain mode would show a very different profile (higher abstention rate, lower hallucination rate on non-abstained answers).