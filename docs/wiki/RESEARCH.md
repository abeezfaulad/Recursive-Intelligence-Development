# Research question and architecture

## Central question
Can a system propose a structural change to its knowledge representation that improves performance on future, previously unseen tasks without causing unacceptable degradation on tasks it already handles?

RID assesses candidate changes using estimated future-task benefit, estimated retention damage, resource cost, and uncertainty under a declared acceptance rule.

## Five research modules

| Module | Name | Current interpretation |
|---|---|---|
| ASSE | Autonomous Structural Self-Evolution | Proposes/ranks candidate structural changes |
| SDPE | Scientific Discovery Possibility Engine | Registers evidence-linked hypotheses for researcher review |
| SFS | Structural Future Simulator | Estimates future gain, retention damage, and cost from supplied samples |
| LKR | Lifelong Knowledge Reorganization | Stores versioned state and supports guarded updates/rollback |
| CKEE | Counterfactual Knowledge Evolution Engine | Compares labelled scenarios descriptively |

These are research components, not autonomous agents. CKEE comparisons are descriptive unless a causal identification design is separately established.

## FLIS
FLIS (Future Learning Interaction Signature) measures finite-set interactions in a value function over candidate elements. Möbius inversion separates higher-order interaction dividends from lower-order effects. Shapley allocation can distribute total value across elements.

For a finite set function F and coalition A:
Delta(A) = sum over B subset A of (-1)^(|A|-|B|) F(B).

The general exact computation is exponential in candidate count. Practical use requires explicit size limits, approximation policies, or restricted interaction order. FLIS is an analysis primitive; its algebra does not alone establish that an interaction is causal or useful for future learning.

## Intended workflow
1. Register a hypothesis with evidence and a falsifiable prediction.
2. Generate a finite, predeclared candidate family.
3. Estimate future gain, retention damage, and cost on discovery data.
4. Select a candidate without consulting query/test outcomes.
5. Validate it on independent validation data using declared bounds.
6. Commit only if acceptance conditions pass.
7. Evaluate once on untouched test data and report uncertainty.

The query/test set must not be used for selection, threshold tuning, early stopping, or repeated release decisions.
