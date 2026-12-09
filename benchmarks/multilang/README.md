# Cross-language finite-set FLIS benchmark

Run from the repository root after installing the relevant runtimes:

    python benchmarks/multilang/flis_bench.py --max-n 12 --iterations 11 --warmups 3 --output /tmp/python.json
    cargo run --release -p rid-core --example flis_bench -- --max-n 12 --iterations 11 --warmups 3 > /tmp/rust.json
    node packages/rid-ts/bench/flis-bench.js --max-n 12 --iterations 11 --warmups 3 > /tmp/typescript.json
    python benchmarks/multilang/compare.py /tmp/python.json /tmp/rust.json /tmp/typescript.json --markdown /tmp/comparison.md

All harnesses construct the same deterministic integer-valued loss table for each intervention count. The timed region begins after table construction and covers the full public kernel call, including validation and result construction. Compilation, package installation, coalition measurement and fixture parsing are excluded. Report runtime, operating system, architecture, warm-up count, repeated sample count, median, p95 and subset count with every result.

For a fair comparison, run all three harnesses sequentially on the same otherwise-idle machine and repeat the whole run. The GitHub workflow uses one runner for all languages and uploads raw JSON. Hosted-runner timings are indicative only: they are not a benchmark of end-to-end RID, model training, graph operations or five-module parity. Do not claim language superiority from one noisy run. The Python API returns mapping structures while Rust and TypeScript build ordered rows and Shapley values, so measured public calls include language-specific result-shaping overhead.
