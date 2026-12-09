//! Deterministic finite-set FLIS primitives for RID.
//!
//! This crate computes exact Möbius interaction dividends from caller-supplied
//! coalition losses. It does not sample, train models, or certify transfer.

use std::collections::{HashMap, HashSet};
use std::fmt;

const MAX_INTERVENTIONS: usize = 20;

#[derive(Clone, Debug, PartialEq)]
pub struct CoalitionLoss {
    pub coalition: Vec<String>,
    pub loss: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CoalitionValue {
    pub coalition: Vec<String>,
    pub value: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FlisResult {
    pub interventions: Vec<String>,
    pub baseline_loss: f64,
    /// Baseline loss minus coalition loss, including the empty coalition.
    pub improvements: Vec<CoalitionValue>,
    /// Möbius dividends for every non-empty coalition.
    pub interactions: Vec<CoalitionValue>,
    /// Shapley allocation of the total improvement.
    pub shapley_values: Vec<(String, f64)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlisError {
    TooManyInterventions { count: usize, maximum: usize },
    EmptyIdentifier,
    DuplicateIntervention(String),
    UnknownIntervention(String),
    DuplicateCoalition(Vec<String>),
    MissingCoalitions(usize),
    NonFiniteLoss,
    NonFiniteResult,
}

impl fmt::Display for FlisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyInterventions { count, maximum } =>
                write!(f, "{count} interventions exceeds the exact FLIS limit of {maximum}"),
            Self::EmptyIdentifier => write!(f, "intervention identifiers must not be empty"),
            Self::DuplicateIntervention(id) => write!(f, "duplicate intervention: {id}"),
            Self::UnknownIntervention(id) => write!(f, "unknown intervention: {id}"),
            Self::DuplicateCoalition(items) => write!(f, "duplicate coalition: {items:?}"),
            Self::MissingCoalitions(count) => write!(f, "{count} coalition loss(es) are missing"),
            Self::NonFiniteLoss => write!(f, "coalition losses must be finite"),
            Self::NonFiniteResult => write!(f, "FLIS arithmetic produced a non-finite result"),
        }
    }
}

impl std::error::Error for FlisError {}

fn is_unicode_white_space(character: char) -> bool {
    matches!(character,
        '\u{0009}'..='\u{000D}' | '\u{0020}' | '\u{0085}' | '\u{00A0}' |
        '\u{1680}' | '\u{2000}'..='\u{200A}' | '\u{2028}' | '\u{2029}' |
        '\u{202F}' | '\u{205F}' | '\u{3000}'
    )
}

fn canonical(mut coalition: Vec<String>) -> Vec<String> {
    coalition.sort();
    coalition
}

/// Compute exact finite-set FLIS from a complete table of coalition losses.
///
/// Every subset, including the empty coalition, must have exactly one loss.
/// Runtime and memory are exponential in the intervention count; this API
/// rejects more than 20 interventions by default to avoid accidental blowups.
pub fn compute_flis(
    interventions: &[String],
    coalition_losses: &[CoalitionLoss],
) -> Result<FlisResult, FlisError> {
    let n = interventions.len();
    if n > MAX_INTERVENTIONS {
        return Err(FlisError::TooManyInterventions { count: n, maximum: MAX_INTERVENTIONS });
    }

    let mut known = HashSet::with_capacity(n);
    for id in interventions {
        if id.is_empty() || id.chars().all(is_unicode_white_space) {
            return Err(FlisError::EmptyIdentifier);
        }
        if !known.insert(id.clone()) {
            return Err(FlisError::DuplicateIntervention(id.clone()));
        }
    }

    let mut losses: HashMap<Vec<String>, f64> = HashMap::with_capacity(coalition_losses.len());
    for row in coalition_losses {
        if !row.loss.is_finite() {
            return Err(FlisError::NonFiniteLoss);
        }
        let mut seen = HashSet::new();
        for id in &row.coalition {
            if !known.contains(id) {
                return Err(FlisError::UnknownIntervention(id.clone()));
            }
            if !seen.insert(id.clone()) {
                return Err(FlisError::DuplicateCoalition(canonical(row.coalition.clone())));
            }
        }
        let key = canonical(row.coalition.clone());
        if losses.insert(key.clone(), row.loss).is_some() {
            return Err(FlisError::DuplicateCoalition(key));
        }
    }

    let total = 1usize << n;
    if losses.len() != total {
        return Err(FlisError::MissingCoalitions(total.saturating_sub(losses.len())));
    }

    let empty: Vec<String> = Vec::new();
    let baseline_loss = *losses.get(&empty).ok_or(FlisError::MissingCoalitions(1))?;
    let mut values = vec![0.0_f64; total];
    let mut coalitions = Vec::with_capacity(total);

    for mask in 0..total {
        let coalition: Vec<String> = (0..n)
            .filter(|bit| (mask & (1usize << bit)) != 0)
            .map(|bit| interventions[bit].clone())
            .collect();
        let key = canonical(coalition.clone());
        let loss = *losses.get(&key).ok_or(FlisError::MissingCoalitions(1))?;
        values[mask] = baseline_loss - loss;
        coalitions.push(coalition);
    }

    // In-place subset Möbius transform: O(n * 2^n).
    for bit in 0..n {
        let bit_mask = 1usize << bit;
        for mask in 0..total {
            if (mask & bit_mask) != 0 {
                values[mask] -= values[mask ^ bit_mask];
            }
        }
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(FlisError::NonFiniteResult);
    }

    let improvements = (0..total)
        .map(|mask| CoalitionValue {
            coalition: canonical(coalitions[mask].clone()),
            value: baseline_loss - losses[&canonical(coalitions[mask].clone())],
        })
        .collect();

    let interactions: Vec<CoalitionValue> = (1..total)
        .map(|mask| CoalitionValue {
            coalition: canonical(coalitions[mask].clone()),
            value: values[mask],
        })
        .collect();

    let mut shapley = vec![0.0_f64; n];
    for row in &interactions {
        let share = row.value / row.coalition.len() as f64;
        for id in &row.coalition {
            let index = interventions.iter().position(|candidate| candidate == id)
                .expect("validated coalition member");
            shapley[index] += share;
        }
    }

    if shapley.iter().any(|value| !value.is_finite()) {
        return Err(FlisError::NonFiniteResult);
    }

    Ok(FlisResult {
        interventions: interventions.to_vec(),
        baseline_loss,
        improvements,
        interactions,
        shapley_values: interventions.iter().cloned().zip(shapley).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(coalition: &[&str], loss: f64) -> CoalitionLoss {
        CoalitionLoss { coalition: coalition.iter().map(|s| s.to_string()).collect(), loss }
    }

    #[test]
    fn computes_pair_dividend_and_shapley_allocation() {
        let items = vec!["a".into(), "b".into()];
        let losses = vec![row(&[], 10.0), row(&["a"], 8.0), row(&["b"], 7.0), row(&["a", "b"], 4.0)];
        let result = compute_flis(&items, &losses).unwrap();
        assert_eq!(result.interactions.len(), 3);
        let pair = result.interactions.iter().find(|v| v.coalition.len() == 2).unwrap();
        assert!((pair.value - 1.0).abs() < 1e-12);
        assert!((result.shapley_values[0].1 - 2.5).abs() < 1e-12);
        assert!((result.shapley_values[1].1 - 3.5).abs() < 1e-12);
    }

    #[test]
    fn rejects_incomplete_and_non_finite_inputs() {
        let items = vec!["a".into()];
        assert_eq!(compute_flis(&items, &[row(&[], 1.0)]), Err(FlisError::MissingCoalitions(1)));
        assert_eq!(compute_flis(&items, &[row(&[], f64::NAN), row(&["a"], 0.0)]), Err(FlisError::NonFiniteLoss));
    }

    #[test]
    fn rejects_shapley_overflow_from_finite_coalition_losses() {
        let items = vec!["a".into(), "b".into()];
        let losses = vec![
            row(&[], 0.0),
            row(&["a"], -1.7e308),
            row(&["b"], 1.7e308),
            row(&["a", "b"], -1.7e308),
        ];
        assert_eq!(compute_flis(&items, &losses), Err(FlisError::NonFiniteResult));
    }

    #[test]
    fn uses_the_normative_unicode_white_space_set() {
        let whitespace_only = vec!["\u{0085}".into()];
        assert_eq!(compute_flis(&whitespace_only, &[]), Err(FlisError::EmptyIdentifier));
        // U+001C is not in Unicode White_Space, despite some runtime predicates.
        let control = vec!["\u{001C}".into()];
        let losses = vec![row(&[], 1.0), row(&["\u{001C}"], 0.5)];
        assert!(compute_flis(&control, &losses).is_ok());
    }

    #[test]
    fn rejects_duplicate_and_unknown_interventions() {
        assert_eq!(compute_flis(&vec!["a".into(), "a".into()], &[]), Err(FlisError::DuplicateIntervention("a".into())));
        let items = vec!["a".into()];
        assert_eq!(compute_flis(&items, &[row(&[], 1.0), row(&["x"], 0.0)]), Err(FlisError::UnknownIntervention("x".into())));
    }
}
