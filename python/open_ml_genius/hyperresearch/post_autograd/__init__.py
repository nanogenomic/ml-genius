# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
from .exact_transport_no_sinkhorn import ExactAuctionAssignment, ExactDualSubgradientTransport, ObstructionCertificate, ZeroBlurWassersteinMetric
from .nonsmooth_activations_losses import ExactMoreauBarrierStep, ZeroExpHardSigmoidGate, PiecewiseRationalExactGate, EpsFreeExactNorm, SubtractiveChiselProjection
from .resonance_echo_learner import ResonanceEchoLearner, TapeFreeEchoLayer, StandingWaveEquilibriumSolver
from .jump_calculus import DiscreteJumpDerivative
from .zero_tape_tripwire import ZeroTapeTripwire
