# Adaptive FLIS and neural proposal scorer

## Status

This change introduces a research selector and an optional PyTorch neural
proposal scorer. It is not a validated improvement over existing policies.
The original synthetic-v2 run remains the historical baseline.

## Information boundary

Policy code receives only independent discovery and validation samples for
target gain, old-task damage, and intervention cost. Simulator truth is used
for synthetic neural supervision only on disjoint training episodes: their
query means and latent damage/cost values form supervised utility targets.
Separate validation episodes supply early-stopping labels. For the baseline
policy simulator, latent damage and costs are not policy inputs. Untouched test
query outcomes and latent test scoring values never enter fitting or selection.

The adaptive selector freezes one action using discovery samples and evaluates
only that action on independent validation samples. Its confidence calculation
uses Hoeffding radii for gain in [-1,1], damage in [0,1], and cost in [0,1],
with a three-way Bonferroni split. These bounds require independent observations
and valid deterministic ranges. Repeated adaptive rounds need an additional
time-uniform or alpha-spending design.

## FLIS candidate set

The selector considers abstention, every singleton, and every observed pair.
It computes both reward dividends and net-utility dividends:

    Delta_G(i,j) = G({i,j}) - G({i}) - G({j}) + G(empty)
    Delta_U(i,j) = U({i,j}) - U({i}) - U({j}) + U(empty)

where U(S) = G(S) - lambda D(S) - C(S). Singleton actions remain eligible.
Positive net-utility interaction is used as an interaction bonus; admission
still requires independent validation.

## Neural scorer

rid.nn.interaction_net.RIDInteractionNet is an optional PyTorch DeepSets-style
model. It encodes per-action observable statistics, pools an episode context
permutation-invariantly, and predicts a utility mean and log variance for each
candidate action. It is trained with heteroscedastic Gaussian negative
log-likelihood and gradient clipping.

The neural model is a proposal-ranking component, not a safety certificate.
It must be trained only on separate training episodes, calibrated on separate
validation episodes, and evaluated on untouched query episodes. Its predicted
uncertainty is not automatically a calibrated confidence interval. The
independent statistical admission gate remains authoritative.

## Known limits

- The generic selector accepts caller-supplied sample maps. The corrected
  synthetic-v2 simulator wires in observed cost samples and the adaptive policy;
  the neural benchmark is a separate train/validation/test experiment.
- Neural uncertainty is a learned variance estimate, not a distribution-free
  guarantee.
- This does not establish transfer to real tasks or superiority over existing
  AI frameworks.
