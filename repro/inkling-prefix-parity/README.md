# Inkling-2-Mini: prefix-hit vs cold greedy parity (stock v0.8.2, c7f7f5d)

Server (one lane, greedy, DWarp; for the bundled MTP omit the two `--spec-source`/`--draft-dir` flags):

    gb10_inference --server --host 127.0.0.1 --port 18391 \
      --model-dir <inkling-2-mini> --model-name inkling-prefix-test \
      --max-batch 1 --max-seq-len 8192 --mtp on --prefix-cache on \
      --inkling2-expert-act native --inkling2-stage-cache off --chunked-prefill auto \
      --inkling2-mr-tc auto \
      --spec-source dwarp --draft-dir <Inkling-2-Mini-DotH-DWarp-v1>

Then `bash requests.sh`: cold continuation twice (identical), the 4,097-token seed, then the same 4,136-token
continuation as a RAM prefix hit (4,097 cached tokens). The cached run's reasoning starts "The user asks:", cold
starts "The user wants" (token 5: 171960 vs 159306). The seed is a separate request with a one-token budget.
Restart the server with `--inkling2-mr-tc off`: the RAM-hit continuation emits the same greedy tokens as both cold
continuations, with either drafter. Use a fresh server per backend.
