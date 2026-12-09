use rid_core::{compute_flis, CoalitionLoss};
use std::env;
use std::process::Command;
use std::time::Instant;

fn parse_option(name: &str, fallback: usize) -> usize {
    let args: Vec<String> = env::args().collect();
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .and_then(|value| value.parse().ok())
        .unwrap_or(fallback)
}

fn build_case(n: usize) -> (Vec<String>, Vec<CoalitionLoss>) {
    let interventions: Vec<String> = (0..n).map(|index| format!("v{index:03}")).collect();
    let mut coalition_losses = Vec::with_capacity(1usize << n);
    for mask in 0..(1usize << n) {
        let selected: Vec<usize> = (0..n)
            .filter(|index| (mask & (1usize << index)) != 0)
            .collect();
        let coalition: Vec<String> = selected
            .iter()
            .map(|index| interventions[*index].clone())
            .collect();
        let singleton_gain: usize = selected.iter().map(|index| 3 * index + 1).sum();
        let mut pair_cost = 0usize;
        for left in 0..selected.len() {
            for right in (left + 1)..selected.len() {
                pair_cost += (selected[left] + selected[right]) % 5;
            }
        }
        coalition_losses.push(CoalitionLoss {
            coalition,
            loss: 1_000_000.0 - singleton_gain as f64 + pair_cost as f64,
        });
    }
    (interventions, coalition_losses)
}

fn percentile95(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[((95 * sorted.len() + 99) / 100).saturating_sub(1)]
}

fn main() {
    let max_n = parse_option("--max-n", 12);
    let iterations = parse_option("--iterations", 11);
    let warmups = parse_option("--warmups", 3);
    assert!((1..=20).contains(&max_n), "require 1 <= max-n <= 20");
    assert!(iterations >= 3, "require iterations >= 3");

    let mut cases = Vec::new();
    for n in [2usize, 4, 6, 8, 10, 12, 14, 16, 18, 20]
        .into_iter()
        .filter(|n| *n <= max_n)
    {
        let (interventions, coalition_losses) = build_case(n);
        for _ in 0..warmups {
            compute_flis(&interventions, &coalition_losses).expect("benchmark input is valid");
        }
        let mut samples = Vec::with_capacity(iterations);
        for _ in 0..iterations {
            let start = Instant::now();
            compute_flis(&interventions, &coalition_losses).expect("benchmark input is valid");
            samples.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        }
        let mut sorted = samples.clone();
        sorted.sort_by(f64::total_cmp);
        let median = sorted[sorted.len() / 2];
        cases.push(format!(
            "{{\"interventions\":{n},\"coalitions\":{},\"median_us\":{median:.6},\"p95_us\":{:.6},\"iterations\":{iterations}}}",
            1usize << n,
            percentile95(&samples)
        ));
    }

    let rustc_version = Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
        .replace('"', "'");
    println!(
        "{{\"benchmark\":\"rid-finite-set-flis-v2\",\"language\":\"rust\",\"runtime\":\"{}\",\"implementation\":\"rid-core {}\",\"os\":\"{}\",\"machine\":\"{}\",\"warmups\":{},\"cases\":[{}],\"timed_region\":\"compute_flis on prebuilt complete coalition-loss vector\"}}",
        rustc_version,
        env!("CARGO_PKG_VERSION"),
        env::consts::OS,
        env::consts::ARCH,
        warmups,
        cases.join(",")
    );
}
