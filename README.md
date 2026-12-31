# Reliability of quantum decoupling, convex splitting and recovery

Yitzchak Shmalo

[Paper (PDF)](main.pdf) · [LaTeX source](main.tex)

The paper determines the error exponent of random partial-trace decoupling, in relative entropy and in squared purified
distance, at every discard rate, shows that below the critical rate of Berta, Cheng and Yao no unitary does better on
this scale than a random one (their question of a converse independent of the Haar ensemble;
for the relative entropy the proof of their one-shot converse, stated for the Haar mean, already bounds each unitary), shows that a random
unitary from any exact two-design attains on the exponential scale the largest fidelity with a prescribed product target, gives the reliability function of weighted convex splitting, and
finds the leading recovery error in the Haar Hayden-Preskill model, with an application to the pressure of interacting
spin systems.

## Reproduction

`python check.py` (needs NumPy) runs the finite calculations of the last section. The proofs do not use it. The PDF is
built with Tectonic from `main.tex`.

The proofs have not been checked by a mathematician or a proof assistant.

Repository: https://github.com/yspennstate/quantum-decoupling-reliability
