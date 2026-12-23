<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# Parametric model support

End-to-end support for HyperWaveNet and other parametric model formats is outside
the scope of this project while the NAM community discusses the relevant
interfaces and formats. This library does not provide a HyperWaveNet loader or
hypernetwork evaluator.

The upstream discussion has already started: see the [NAM Trainer discussion](https://github.com/sdatkinson/neural-amp-modeler/issues/694)
and [NAM Plugin discussion](https://github.com/sdatkinson/NeuralAmpModelerPlugin/issues/693).
These discussions do not establish a canonical parametric format or a release
schedule. The [Rust engine discussion](https://github.com/fabiohl/NeuralAmpModeler-rs/issues/8)
distinguishes reusable primitives from complete format support.

The existing [runtime A2 weight updates](a2-runtime-weight-updates.md) and
[precomputed FiLM modulation](precomputed-film.md) APIs remain supported. They
are general-purpose primitives and do not by themselves load or run a complete
parametric model format.
