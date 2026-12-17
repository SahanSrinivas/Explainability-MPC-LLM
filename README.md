# Explainable MPC for the Skogestad barn

Why did my MPC move the fan? A worked example, built step by step in one notebook (`barn_mpc_explainability.ipynb`). It covers:
- a PyTorch model of Skogestad's cow-barn ventilation process
- a reproduction of the advanced regulatory control (PID + selectors) baseline from arXiv:2605.18463 and arXiv:2606.30877
- three DMC variants (fixed model with bias correction, Kalman filter, re-identified model with EKF), compared over 20 noise seeds
- an explanation layer built from solver facts (active constraints, Lagrange multipliers, slacks, the move plan, disturbance estimates) and what-if re-solves of the QP

Next: a LoRA-fine-tuned LLM that writes these explanations, scored for faithfulness.

See `CLAUDE.md` for setup, layout and results, and `PROMPT.md` for the next step.
