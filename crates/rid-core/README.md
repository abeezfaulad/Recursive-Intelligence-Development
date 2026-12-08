# rid-core

Initial Rust implementation of RID's deterministic finite-set FLIS kernel.

```rust
use rid_core::{compute_flis, CoalitionLoss};

fn main() -> Result<(), Box<dyn std::error::Error>> {
let interventions = vec!["a".to_string(), "b".to_string()];
let losses = vec![
    CoalitionLoss { coalition: vec![], loss: 10.0 },
    CoalitionLoss { coalition: vec!["a".into()], loss: 8.0 },
    CoalitionLoss { coalition: vec!["b".into()], loss: 7.0 },
    CoalitionLoss { coalition: vec!["a".into(), "b".into()], loss: 4.0 },
];
let result = compute_flis(&interventions, &losses)?;
assert_eq!(result.shapley_values[0].1, 2.5);
Ok(())
}
```

This crate requires a complete coalition-loss table. It computes deterministic
Möbius dividends and Shapley allocations; it does not train models, sample
outcomes, estimate uncertainty, or prove transfer. The crate is an initial
prototype and is not yet declared cross-language conformant.
