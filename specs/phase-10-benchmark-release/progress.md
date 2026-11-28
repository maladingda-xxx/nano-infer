# Phase 10 Progress

The native, reference and service commands are documented in the bilingual README and linked runbooks. The comparison runner records the checkpoint checksum, prompt token IDs, generated IDs, interval scope and raw timing samples.

The local CPU FP32 comparison ran one warm-up and three trials using eight generated tokens. Both engines matched the same eight greedy IDs. Reference TTFT median was 55.24 ms and Transformers Eager TTFT median was 63.29 ms for this sample. Raw output is in `build-phase03/acceptance/codex-cpu-benchmark.jsonl`. These measurements cover the CPU reference workload.

A clean SM 89 configuration and build in `build-native-clean` passed all seven host CTests. The strict SM 86 build passed the same suite. Python passed 11 host regression tests and the separate real-checkpoint Transformers oracle. Full CTest passed seven host cases and reported eight CUDA initialization failures in the restricted session.

Target native single-request and scheduler timings are recorded above and in the Phase 5 and 7 records. External backend comparisons, Nsight profiles, license selection and release publication remain open. The workspace has no project license file. Distribution and license selection await an owner decision. No release has been published.

The target GPU now provides native single-request and scheduler measurements: the 256-token cached runs decoded at 108-135 tokens/s, and the eight-request batch reached 86.4 tokens/s with static batching. External-engine comparisons, Nsight profiles, license selection and release publication remain open.
